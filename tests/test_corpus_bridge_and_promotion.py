"""Tests for swarmlab.rlvr.corpus_bridge and swarmlab.rsi.promotion_gate."""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import subprocess
from collections.abc import Callable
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


def _episode(command: str, task: str = "Optimize this benchmark") -> list[dict[str, object]]:
    steps: list[dict[str, object]] = [
        {
            "source": "trajectory",
            "step_index": 0,
            "tool": "prompt",
            "input_summary": "Use tools.\n\n" + task,
        }
    ]
    for name, args, result in (
        ("bash", {"cmd": command}, "12 passed"),
        ("finish", {"summary": "done"}, "finished"),
    ):
        steps.append(
            {
                "source": "trajectory",
                "step_index": len(steps),
                "tool": "llm.turn",
                "input_summary": "model=test finish_reason=tool_calls",
                "output_summary": json.dumps(
                    {"content": "Checking", "tool_calls": [{"name": name, "arguments": args}]}
                ),
            }
        )
        steps.append(
            {
                "source": "trajectory",
                "step_index": len(steps),
                "tool": name,
                "input_summary": json.dumps(args),
                "output_summary": result,
                "observation_complete": True,
            }
        )
    return steps


def _messages(steps: list[dict[str, object]]) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Optimize this benchmark"},
    ]
    for i in (2, 4):
        fn = {"name": steps[i]["tool"], "arguments": steps[i]["input_summary"]}
        messages.append(
            {
                "role": "assistant",
                "content": "Checking",
                "tool_calls": [{"id": str(i), "function": fn}],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": str(i), "content": steps[i]["output_summary"]}
        )
    return messages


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
        list(tool_trace) if tool_trace is not None else _episode(f"pytest -q {attempt_id}")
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

    cfg = BridgeConfig(val_ratio=0.0, include_dpo=True)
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
        assert msgs[-2]["role"] == "assistant"
        assert msgs[-1]["name"] == "finish"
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
        tool_trace=_episode(
            f"echo {_FAKE_CUSTOM_SECRET}", f"Authorization: Bearer {_FAKE_GH_TOKEN}"
        ),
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
    assert not (out_dir / "sft_train.jsonl").read_bytes()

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

    cfg = BridgeConfig(include_dpo=True, val_ratio=0.25, max_pairs_per_problem=12)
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

    # Check direct split key formula matches global sha256(attempt_id).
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
        tool_trace=tuple(_episode("pytest")),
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
        "policies": [{"name": pack} for pack in pack_scores],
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
                store.append(
                    job.run_id,
                    kind="run.lifecycle",
                    tick=9,
                    ts_ms=9000,
                    payload={"phase": "finished"},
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


def _valid_router_backend(
    port: int,
    *,
    upstream_model: str = "qwen3-coder",
    inflight: int = 16,
) -> dict[str, object]:
    return {
        "base_url": f"http://127.0.0.1:{port}/v1",
        "upstream_model": upstream_model,
        "inflight": inflight,
        "timeout_s": 120.0,
        "cooldown_s": 30.0,
        "rates": {"in": 0.1, "out": 0.4, "cache_read": 0.02},
    }


def test_apply_router_promotion_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    router_cfg_path = tmp_path / "oss_backends.json"
    original_cfg = {
        "backends": {
            "qwen-base": _valid_router_backend(8001, upstream_model="qwen3-base"),
            "qwen-ft-v2": _valid_router_backend(8002, upstream_model="qwen3-ft-v2"),
            "direct-id": _valid_router_backend(8003, upstream_model="direct-model"),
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
            arm_to_backend={"cand": "oss:qwen-ft-v2"},
        )

    # Refuse unknown backend.
    with pytest.raises(ValueError, match="not found in router config"):
        apply_router_promotion(
            router_cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:nonexistent",
            decision=promote_decision,
            arm_to_backend={"cand": "oss:nonexistent"},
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
            arm_to_backend={"cand": "oss:qwen-ft-v2"},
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
            arm_to_backend={"cand": "oss:qwen-ft-v2"},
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
            "--arm-backend",
            "cand=oss:qwen-ft-v2",
            "--backup-dir",
            str(backup_dir),
            "--apply-on-promote",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["verdict"] == "PROMOTE"
    assert cli_out["router_promotion"]["candidate_arm"] == "cand"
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
            "--arm-backend",
            "cand=oss:direct-id",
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

    cfg = BridgeConfig(val_ratio=0.0, max_file_bytes=65_536, max_line_bytes=2048)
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
        "policies": [{"name": "p1"}],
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


# ---------------------------------------------------------------------------
# Part 3: Round 2 regression tests (B1-B10 + real harvest_to_jsonl -> bridge)
# ---------------------------------------------------------------------------


def test_r2_b1_exact_pack_membership_and_paired_seed_grids() -> None:
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand")

    # Missing expected pack declared in policies -> REJECT.
    missing_pack = _synthetic_bakeoff_report(pack_scores={"pack_a": ([0.1] * 8, [0.3] * 8)})
    missing_pack["policies"] = [{"name": "pack_a"}, {"name": "pack_b"}]
    res_missing = evaluate_promotion(missing_pack, policy=policy)
    assert res_missing.verdict == "REJECT"
    assert any("incomplete pack membership" in r for r in res_missing.reasons)

    # Missing or empty policies -> REJECT.
    empty_pol = _synthetic_bakeoff_report(pack_scores={"pack_a": ([0.1] * 8, [0.3] * 8)})
    empty_pol["policies"] = []
    assert evaluate_promotion(empty_pol, policy=policy).verdict == "REJECT"

    # Unexpected extra pack not declared in policies -> REJECT.
    extra_pack = _synthetic_bakeoff_report(
        pack_scores={"pack_a": ([0.1] * 8, [0.3] * 8), "pack_extra": ([0.1] * 8, [0.3] * 8)}
    )
    extra_pack["policies"] = [{"name": "pack_a"}]
    res_extra = evaluate_promotion(extra_pack, policy=policy)
    assert res_extra.verdict == "REJECT"
    assert any("unexpected pack" in r for r in res_extra.reasons)

    # Mismatched baseline vs candidate seed grid on a pack -> REJECT.
    mismatched_arm = _synthetic_bakeoff_report(pack_scores={"pack_a": ([0.1] * 8, [0.3] * 8)})
    pools = cast(list[dict[str, object]], mismatched_arm["pools"])
    mismatched_arm["pools"] = [
        row for row in pools if not (row["arm"] == "cand" and row["seed"] == 7)
    ]
    res_mismatch = evaluate_promotion(mismatched_arm, policy=policy)
    assert res_mismatch.verdict == "REJECT"
    assert any("mismatched paired seed grid" in r for r in res_mismatch.reasons)

    # Uneven seed grids across packs (cannot be flattened into 12 pseudo-observations!) -> REJECT.
    uneven = _synthetic_bakeoff_report(
        pack_scores={
            "pack_a": ([0.1] * 8, [0.3] * 8),
            "pack_b": ([0.1] * 4, [0.3] * 4),
        }
    )
    res_uneven = evaluate_promotion(uneven, policy=policy)
    assert res_uneven.verdict == "REJECT"
    assert any("uneven seed grid" in r for r in res_uneven.reasons)

    # Inconsistent failed_pools vs pool rows -> REJECT.
    bad_failed = _synthetic_bakeoff_report(pack_scores={"pack_a": ([0.1] * 8, [0.3] * 8)})
    cast(dict[str, dict[str, object]], bad_failed["arms"])["cand"]["failed_pools"] = 2
    res_failed = evaluate_promotion(bad_failed, policy=policy)
    assert res_failed.verdict == "REJECT"
    assert any("failed_pools" in r for r in res_failed.reasons)


def test_r2_b2_native_eight_observation_significance_floor() -> None:
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand", min_nonzero_pairs=5)

    # 5 positive deltas gives p=1/32=0.03125 <= 0.05 and nonzero=5 >= 5,
    # YET bakeoff.paired_test marks significant=False because len(deltas) < 8!
    five_pairs = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 5, [0.30] * 5)})
    dec5 = evaluate_promotion(five_pairs, policy=policy)
    assert dec5.verdict == "INSUFFICIENT_DATA"
    assert any("native minimum (8)" in r for r in dec5.reasons)

    # 7 observations is also below native minimum 8 -> INSUFFICIENT_DATA.
    seven_pairs = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 7, [0.30] * 7)})
    assert evaluate_promotion(seven_pairs, policy=policy).verdict == "INSUFFICIENT_DATA"

    # 8 observations with 5 positive + 3 ties (n_obs=8 >= 8, nonzero=5 >= 5, p=1/32<=0.05) -> PROMOTE.
    eight_with_five_nz = _synthetic_bakeoff_report(
        pack_scores={
            "p1": (
                [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
                [0.30, 0.30, 0.30, 0.30, 0.30, 0.10, 0.10, 0.10],
            )
        }
    )
    dec8 = evaluate_promotion(eight_with_five_nz, policy=policy)
    assert dec8.verdict == "PROMOTE"
    assert dec8.total_pairs == 8
    assert dec8.nonzero_pairs == 5

    # 8 observations with only 4 nonzero (4 < 5) -> INSUFFICIENT_DATA.
    eight_with_four_nz = _synthetic_bakeoff_report(
        pack_scores={
            "p1": (
                [0.10] * 8,
                [0.30, 0.30, 0.30, 0.30, 0.10, 0.10, 0.10, 0.10],
            )
        }
    )
    assert evaluate_promotion(eight_with_four_nz, policy=policy).verdict == "INSUFFICIENT_DATA"


def test_r2_b3_reject_summary_only_holdout_and_malformed_pools() -> None:
    primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})
    policy = PromotionPolicy(
        baseline_arm="base",
        candidate_arm="cand",
        max_holdout_regression_ratio=0.0,
        require_holdout=True,
    )

    # 1. Summary-only holdout WITHOUT pack_deltas (aggregate positive) -> REJECT!
    summary_only_holdout: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.5, "failed_pools": 0},
            "cand": {"relative_improvement": 1.0, "failed_pools": 0},
        },
        "pools": [],
        "policies": [{"name": "h1"}, {"name": "h2"}],
        "comparisons": {
            "cand": {
                "mean_delta": 0.20,
                "nonzero": 6,
                "p_value": 0.015625,
                "significant": False,
                "pairs": [],
            }
        },
    }
    dec_sum = evaluate_promotion(primary, policy=policy, holdout_reports=(summary_only_holdout,))
    assert dec_sum.verdict == "REJECT"
    assert any("pack_deltas" in r for r in dec_sum.reasons)

    # 2. Malformed 'pools' (not a list) must REJECT rather than falling through to comparisons.
    malformed_pools_holdout: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.8, "failed_pools": 0},
            "cand": {"relative_improvement": 2.0, "failed_pools": 0},
        },
        "pools": {"corrupt": True},
        "policies": [{"name": "h1"}],
        "comparisons": {
            "cand": {
                "mean_delta": 0.15,
                "nonzero": 8,
                "p_value": 0.00390625,
                "significant": True,
                "pairs": [{"pack": "h1", "seed": i, "delta": 0.15} for i in range(8)],
                "pack_deltas": {"h1": [0.15] * 8},
            }
        },
    }
    dec_mal = evaluate_promotion(primary, policy=policy, holdout_reports=(malformed_pools_holdout,))
    assert dec_mal.verdict == "REJECT"
    assert any("malformed 'pools'" in r for r in dec_mal.reasons)

    # 3. Inconsistent summary stats (tampered mean_delta / p_value) in comparisons -> REJECT.
    tampered_holdout: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.8, "failed_pools": 0},
            "cand": {"relative_improvement": 2.0, "failed_pools": 0},
        },
        "pools": [],
        "policies": [{"name": "h1"}],
        "comparisons": {
            "cand": {
                "mean_delta": 0.99,  # real mean of pack_deltas is 0.15
                "nonzero": 8,
                "p_value": 0.00390625,
                "significant": True,
                "pairs": [{"pack": "h1", "seed": i, "delta": 0.15} for i in range(8)],
                "pack_deltas": {"h1": [0.15] * 8},
            }
        },
    }
    dec_tamper = evaluate_promotion(primary, policy=policy, holdout_reports=(tampered_holdout,))
    assert dec_tamper.verdict == "REJECT"
    assert any("inconsistent with recomputed" in r for r in dec_tamper.reasons)

    # 4. Comparison-only holdout where one pack regresses while aggregate is positive -> REJECT.
    masked_comp_holdout: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 1.0, "failed_pools": 0},
            "cand": {"relative_improvement": 3.0, "failed_pools": 0},
        },
        "pools": [],
        "policies": [{"name": "h_win"}, {"name": "h_reg"}],
        "comparisons": {
            "cand": {
                "mean_delta": 0.225,
                "nonzero": 8,
                "p_value": 0.00390625,
                "significant": True,
                "pairs": [
                    *({"pack": "h_win", "seed": i, "delta": 0.50} for i in range(8)),
                    *({"pack": "h_reg", "seed": i, "delta": -0.05} for i in range(8)),
                ],
                "failed_pairs": [],
                "pack_deltas": {"h_win": [0.50] * 8, "h_reg": [-0.05] * 8},
            }
        },
    }
    dec_masked = evaluate_promotion(primary, policy=policy, holdout_reports=(masked_comp_holdout,))
    assert dec_masked.verdict == "REJECT"
    assert any("h_reg" in r and "regressed" in r for r in dec_masked.reasons)


def test_r2_b4_dpo_train_val_disjoint_across_chosen_and_rejected(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    record_to_attempt: dict[str, str] = {}
    for idx in range(30):
        aid = f"att_pos_{idx:03d}"
        rid = f"rcpt_pos_{idx:03d}"
        rec = _make_trace_dict(
            problem_id="prob_disjoint",
            attempt_id=aid,
            receipt_id=rid,
            split="sft_positive",
            metric=70.0 + idx * 0.2,
            baseline_metric=100.0,
            delta_pct=30.0 - idx * 0.2,
            reward=0.90 - idx * 0.005,
            patch_diff=f"diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-old\n+pos = {idx}\n",
        )
        rows.append(rec)
        record_to_attempt[cast(str, rec["record_id"])] = aid

    for idx in range(20):
        aid = f"att_neg_{idx:03d}"
        rid = f"rcpt_neg_{idx:03d}"
        rec = _make_trace_dict(
            problem_id="prob_disjoint",
            attempt_id=aid,
            receipt_id=rid,
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            replicates=1,
            metric=None,
            baseline_metric=100.0,
            delta_pct=None,
            reward=-0.50 - idx * 0.01,
            patch_diff=f"diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-old\n+neg = {idx}\n",
        )
        rows.append(rec)
        record_to_attempt[cast(str, rec["record_id"])] = aid

    for idx in range(10):
        aid = f"att_rpos_{idx:03d}"
        rid = f"rcpt_rpos_{idx:03d}"
        rec = _make_trace_dict(
            problem_id="prob_disjoint",
            attempt_id=aid,
            receipt_id=rid,
            split="rlvr_positive",
            promoted=False,
            metric=98.0 + idx * 0.1,
            baseline_metric=100.0,
            delta_pct=2.0 - idx * 0.1,
            reward=0.1,
            patch_diff=f"diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-old\n+rpos = {idx}\n",
        )
        rows.append(rec)
        record_to_attempt[cast(str, rec["record_id"])] = aid

    in_path = tmp_path / "disjoint.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    rep = build_corpus(
        in_path, out_dir, BridgeConfig(include_dpo=True, val_ratio=0.35, max_pairs_per_problem=50)
    )
    assert rep.dpo_train_count > 0
    assert rep.dpo_val_count > 0
    assert rep.dpo_train_count + rep.dpo_val_count == 50

    train_attempts: set[str] = set()
    val_attempts: set[str] = set()
    for row in _read_jsonl(out_dir / "sft_train.jsonl"):
        meta = cast(dict[str, object], row["metadata"])
        train_attempts.add(cast(str, meta["attempt_id"]))
    for row in _read_jsonl(out_dir / "sft_val.jsonl"):
        meta = cast(dict[str, object], row["metadata"])
        val_attempts.add(cast(str, meta["attempt_id"]))
    for row in _read_jsonl(out_dir / "dpo_train.jsonl"):
        c_aid = record_to_attempt[cast(str, row["chosen_record_id"])]
        r_aid = record_to_attempt[cast(str, row["rejected_record_id"])]
        assert assign_dataset_split("prob_disjoint", c_aid, val_ratio=0.35) == "train"
        assert assign_dataset_split("prob_disjoint", r_aid, val_ratio=0.35) == "train"
        train_attempts.update((c_aid, r_aid))
    for row in _read_jsonl(out_dir / "dpo_val.jsonl"):
        c_aid = record_to_attempt[cast(str, row["chosen_record_id"])]
        r_aid = record_to_attempt[cast(str, row["rejected_record_id"])]
        assert assign_dataset_split("prob_disjoint", c_aid, val_ratio=0.35) == "val"
        assert assign_dataset_split("prob_disjoint", r_aid, val_ratio=0.35) == "val"
        val_attempts.update((c_aid, r_aid))

    assert train_attempts.isdisjoint(val_attempts)

    # Bounded selection smoke test: 200x200 = 40,000 potential pairs capped cleanly to 16.
    big_rows: list[dict[str, object]] = []
    for idx in range(200):
        big_rows.append(
            _make_trace_dict(
                problem_id="prob_big",
                attempt_id=f"c_{idx:03d}",
                receipt_id=f"rc_{idx:03d}",
                split="sft_positive",
                metric=50.0 + idx * 0.1,
                baseline_metric=100.0,
                delta_pct=50.0 - idx * 0.1,
                reward=0.95 - idx * 0.001,
                patch_diff=f"diff --git a/g.py b/g.py\n@@ -1 +1 @@\n-x\n+c={idx}\n",
            )
        )
        big_rows.append(
            _make_trace_dict(
                problem_id="prob_big",
                attempt_id=f"n_{idx:03d}",
                receipt_id=f"rn_{idx:03d}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                baseline_metric=100.0,
                delta_pct=None,
                reward=-0.95 + idx * 0.001,
                patch_diff=f"diff --git a/g.py b/g.py\n@@ -1 +1 @@\n-x\n+n={idx}\n",
            )
        )
    big_in = tmp_path / "big.jsonl"
    big_in.write_text("\n".join(json.dumps(r) for r in big_rows) + "\n", encoding="utf-8")
    big_rep = build_corpus(
        big_in,
        tmp_path / "big_out",
        BridgeConfig(include_dpo=True, val_ratio=0.0, max_pairs_per_problem=16),
    )
    assert big_rep.dpo_train_count == 16
    top_row = _read_jsonl(tmp_path / "big_out" / "dpo_train.jsonl")[0]
    assert abs(float(cast(float, top_row["margin"])) - 1.90) < 1e-9


def test_r2_b5_canonical_record_id_and_complete_canary_redaction(tmp_path: Path) -> None:
    # 1. Forged/mismatched record_id fails closed.
    bad_rid = _make_trace_dict(attempt_id="att_x", receipt_id="rcpt_x")
    bad_rid["record_id"] = "f" * 64
    bad_in = tmp_path / "bad_rid.jsonl"
    bad_in.write_text(json.dumps(bad_rid) + "\n", encoding="utf-8")

    rep_ns = build_corpus(bad_in, tmp_path / "bad_rid_out", BridgeConfig(val_ratio=0.0))
    assert rep_ns.skipped_invalid == 1
    assert rep_ns.records_valid == 0
    with pytest.raises(ValueError, match="canonical record_id mismatch"):
        build_corpus(bad_in, tmp_path / "bad_rid_strict", BridgeConfig(val_ratio=0.0, strict=True))

    # 2. Canary secrets across every identifier, text field, and local filesystem path.
    dir_canary = "secret-dir-canary-88421"
    file_canary = "secret-file-canary-77319"
    id_canary = "secret-id-canary-66208"
    model_canary = "secret-model-canary-55107"
    secret_dir = tmp_path / dir_canary
    secret_dir.mkdir()
    canary_in = secret_dir / f"traces_{file_canary}.jsonl"

    records: list[dict[str, object]] = []
    for idx in range(20):
        records.append(
            _make_trace_dict(
                problem_id=f"prob_{id_canary}",
                attempt_id=f"att_pos_{idx}_{id_canary}",
                receipt_id=f"rcpt_pos_{idx}_{_FAKE_GH_TOKEN}",
                run_id=f"run_{_FAKE_ANTHROPIC_KEY}",
                model_id=f"oss:{model_canary}",
                base_sha=f"sha_{id_canary}",
                split="sft_positive",
                metric=70.0 + idx,
                baseline_metric=100.0,
                delta_pct=30.0 - idx,
                reward=0.85,
                patch_diff=f"diff --git a/c.py b/c.py\n@@ -1 +1 @@\n-old\n+v={idx} # {_FAKE_CUSTOM_SECRET}\n",
                tool_trace=_episode(f"echo positive{idx}"),
            )
        )
        records.append(
            _make_trace_dict(
                problem_id=f"prob_{id_canary}",
                attempt_id=f"att_neg_{idx}_{id_canary}",
                tool_trace=_episode(f"echo negative{idx}"),
                base_sha=f"sha_{id_canary}",
                receipt_id=f"rcpt_neg_{idx}_{_FAKE_GH_TOKEN}",
                run_id=f"run_{_FAKE_ANTHROPIC_KEY}",
                model_id=f"oss:{model_canary}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                baseline_metric=100.0,
                delta_pct=None,
                reward=-0.5,
                patch_diff=f"diff --git a/c.py b/c.py\n@@ -1 +1 @@\n-old\n+bad={idx} # {id_canary}\n",
            )
        )
    canary_in.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    out_dir = tmp_path / "canary_out"
    rep = build_corpus(
        canary_in,
        out_dir,
        BridgeConfig(
            val_ratio=0.4,
            include_dpo=True,
            max_pairs_per_problem=256,
            extra_secrets=(
                _FAKE_CUSTOM_SECRET,
                dir_canary,
                file_canary,
                id_canary,
                model_canary,
            ),
        ),
    )
    assert rep.sft_train_count > 0 and rep.sft_val_count > 0
    assert rep.dpo_train_count > 0 and rep.dpo_val_count > 0
    assert rep.rlvr_tasks_count == 1

    all_canaries = (
        _FAKE_ANTHROPIC_KEY,
        _FAKE_GH_TOKEN,
        _FAKE_CUSTOM_SECRET,
        dir_canary,
        file_canary,
        id_canary,
        model_canary,
        str(secret_dir),
    )
    for fname in (
        "sft_train.jsonl",
        "sft_val.jsonl",
        "dpo_train.jsonl",
        "dpo_val.jsonl",
        "rlvr_tasks.jsonl",
        "manifest.json",
    ):
        blob = (out_dir / fname).read_text(encoding="utf-8")
        assert blob.strip(), f"expected non-empty artifact {fname}"
        for canary in all_canaries:
            assert canary not in blob, f"canary {canary!r} leaked into {fname}"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    inp_entry = manifest["inputs"][0]
    assert "path" not in inp_entry
    assert "filename" in inp_entry and "[REDACTED]" in inp_entry["filename"]


def test_r2_b6_strict_harvester_contract_and_substantive_diff(tmp_path: Path) -> None:
    # 1. Fabricated top-level security_acceptance without witness_meta.security_acceptance -> rejected!
    fab_sec = _make_trace_dict(attempt_id="fab_sec", receipt_id="r_fab")
    cast(dict[str, object], fab_sec["witness_meta"]).pop("security_acceptance")
    fab_sec["security_acceptance"] = True

    # 2. Missing metric with delta_pct alone -> rejected from positive splits!
    no_metric = _make_trace_dict(
        attempt_id="no_metric",
        receipt_id="r_nomet",
        metric=None,
        baseline_metric=100.0,
        delta_pct=25.0,
    )

    # 3. Header-only diff -> vacuous!
    header_only = _make_trace_dict(
        attempt_id="header_only",
        receipt_id="r_hdr",
        patch_diff="diff --git a/a.py b/a.py\nindex 1111111..2222222 100644\n--- a/a.py\n+++ b/a.py\n",
    )

    # 4. Context-only hunk diff (zero +/- lines) -> vacuous!
    ctx_only = _make_trace_dict(
        attempt_id="ctx_only",
        receipt_id="r_ctx",
        patch_diff="diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n x = 1\n y = 2\n",
    )

    # 5. No-op rename -> vacuous!
    noop_rename = _make_trace_dict(
        attempt_id="noop_ren",
        receipt_id="r_nren",
        patch_diff="diff --git a/a.py b/a.py\nrename from a.py\nrename to a.py\n",
    )

    # 6. Real rename + real binary patch -> accepted!
    real_rename = _make_trace_dict(
        attempt_id="real_ren",
        receipt_id="r_ren",
        patch_diff="diff --git a/a.py b/b.py\nsimilarity index 100%\nrename from a.py\nrename to b.py\n",
    )
    real_binary = _make_trace_dict(
        attempt_id="real_bin",
        receipt_id="r_bin",
        patch_diff="diff --git a/x.bin b/x.bin\nBinary files a/x.bin and b/x.bin differ\n",
    )

    in_path = tmp_path / "b6.jsonl"
    in_path.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                fab_sec,
                no_metric,
                header_only,
                ctx_only,
                noop_rename,
                real_rename,
                real_binary,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    rep = build_corpus(in_path, tmp_path / "b6_out", BridgeConfig(val_ratio=0.0))
    assert rep.skipped_invalid == 1  # fab_sec
    assert rep.rejected_gate == 1  # no_metric
    assert rep.rejected_vacuous == 3  # header_only, ctx_only, noop_rename
    assert rep.sft_train_count == 2  # real_rename, real_binary


def test_r2_b7_authoritative_direction_resolution(tmp_path: Path) -> None:
    # 1. Ambiguous zero-baseline record without direction -> fail closed (NOT default minimize!).
    zero_base = _make_trace_dict(
        problem_id="prob_zero",
        attempt_id="att_z",
        receipt_id="rcpt_z",
        metric=5.0,
        baseline_metric=0.0,
        delta_pct=None,
    )
    z_path = tmp_path / "zero.jsonl"
    z_path.write_text(json.dumps(zero_base) + "\n", encoding="utf-8")

    rep_ambig = build_corpus(z_path, tmp_path / "z_ambig", BridgeConfig(val_ratio=0.0))
    assert rep_ambig.sft_train_count == 0
    assert rep_ambig.rlvr_tasks_count == 0
    assert rep_ambig.rejected_gate == 1
    with pytest.raises(ValueError, match="unable to resolve optimization direction"):
        build_corpus(z_path, tmp_path / "z_strict", BridgeConfig(val_ratio=0.0, strict=True))

    # Providing explicit direction="maximize" admits the zero-baseline record cleanly.
    rep_max = build_corpus(
        z_path, tmp_path / "z_max", BridgeConfig(val_ratio=0.0, direction="maximize")
    )
    assert rep_max.sft_train_count == 1
    assert _read_jsonl(tmp_path / "z_max" / "rlvr_tasks.jsonl")[0]["direction"] == "maximize"

    # 2. Conflicting directions across eligible records for same problem -> fail closed!
    c_min = _make_trace_dict(
        problem_id="prob_conf",
        attempt_id="att_c1",
        receipt_id="rcpt_c1",
        metric=80.0,
        baseline_metric=100.0,
        delta_pct=20.0,  # implies minimize
    )
    c_max = _make_trace_dict(
        problem_id="prob_conf",
        attempt_id="att_c2",
        receipt_id="rcpt_c2",
        metric=120.0,
        baseline_metric=100.0,
        delta_pct=20.0,  # implies maximize
    )
    conf_path = tmp_path / "conf.jsonl"
    conf_path.write_text(json.dumps(c_min) + "\n" + json.dumps(c_max) + "\n", encoding="utf-8")
    rep_conf = build_corpus(conf_path, tmp_path / "conf_out", BridgeConfig(val_ratio=0.0))
    assert rep_conf.sft_train_count == 0
    assert rep_conf.rlvr_tasks_count == 0
    with pytest.raises(ValueError, match="conflicting optimization directions"):
        build_corpus(conf_path, tmp_path / "conf_strict", BridgeConfig(val_ratio=0.0, strict=True))

    # 3. Rejected record (security_acceptance=False) with opposite direction does NOT pollute!
    rejected_opp = _make_trace_dict(
        problem_id="prob_clean",
        attempt_id="att_rej",
        receipt_id="rcpt_rej",
        security_acceptance=False,
        metric=120.0,
        baseline_metric=100.0,
        delta_pct=20.0,  # would imply maximize if not gated out
    )
    good_min = _make_trace_dict(
        problem_id="prob_clean",
        attempt_id="att_ok",
        receipt_id="rcpt_ok",
        metric=80.0,
        baseline_metric=100.0,
        delta_pct=20.0,  # minimize
    )
    clean_path = tmp_path / "clean.jsonl"
    clean_path.write_text(
        json.dumps(rejected_opp) + "\n" + json.dumps(good_min) + "\n", encoding="utf-8"
    )
    rep_clean = build_corpus(clean_path, tmp_path / "clean_out", BridgeConfig(val_ratio=0.0))
    assert rep_clean.sft_train_count == 1
    assert rep_clean.rejected_gate == 1
    assert _read_jsonl(tmp_path / "clean_out" / "rlvr_tasks.jsonl")[0]["direction"] == "minimize"


def test_r2_b8_arm_backend_binding_and_router_schema_validation(tmp_path: Path) -> None:
    primary = _synthetic_bakeoff_report(
        baseline_arm="base",
        candidate_arm="arm-a",
        pack_scores={"p1": ([0.10] * 8, [0.30] * 8)},
    )
    dec_a = evaluate_promotion(
        primary, policy=PromotionPolicy(baseline_arm="base", candidate_arm="arm-a")
    )
    assert dec_a.verdict == "PROMOTE"

    cfg_path = tmp_path / "router.json"
    cfg = {
        "backends": {
            "model-a": _valid_router_backend(8001, upstream_model="m-a"),
            "model-b": _valid_router_backend(8002, upstream_model="m-b"),
            "bad-url": {"base_url": "ftp://127.0.0.1:8003", "upstream_model": "m", "inflight": 4},
            "no-model": {
                "base_url": "http://127.0.0.1:8004",
                "upstream_model": "   ",
                "inflight": 4,
            },
            "zero-inflight": {
                "base_url": "http://127.0.0.1:8005",
                "upstream_model": "m",
                "inflight": 0,
            },
            "bad-rates": {
                "base_url": "http://127.0.0.1:8006",
                "upstream_model": "m",
                "inflight": 4,
                "rates": {"in": -1.0},
            },
        },
        "tiers": {"tier:oss-fast": ["oss:model-a"]},
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    before = cfg_path.read_bytes()

    # 1. Missing binding when candidate_arm != backend_id -> ValueError!
    with pytest.raises(ValueError, match="not bound"):
        apply_router_promotion(
            cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:model-b",
            decision=dec_a,
        )

    # 2. Explicit binding maps arm-a -> oss:model-a, attempting to promote oss:model-b -> ValueError!
    with pytest.raises(ValueError, match="arm-to-backend mismatch"):
        apply_router_promotion(
            cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:model-b",
            decision=dec_a,
            arm_to_backend={"arm-a": "oss:model-a", "arm-b": "oss:model-b"},
        )

    # 3. Invalid backend schemas fail BEFORE writing or creating backup!
    for bad_id, match in (
        ("oss:bad-url", "base_url"),
        ("oss:no-model", "upstream_model"),
        ("oss:zero-inflight", "inflight"),
        ("oss:bad-rates", "rate"),
    ):
        with pytest.raises(ValueError, match=match):
            apply_router_promotion(
                cfg_path,
                tier_name="tier:oss-fast",
                candidate_backend_id=bad_id,
                decision=dec_a,
                arm_to_backend={"arm-a": bad_id},
            )
    assert cfg_path.read_bytes() == before

    # 4. Direct match without arm_to_backend succeeds when candidate_arm matches backend short name.
    primary_direct = _synthetic_bakeoff_report(
        baseline_arm="base",
        candidate_arm="model-b",
        pack_scores={"p1": ([0.10] * 8, [0.30] * 8)},
    )
    dec_direct = evaluate_promotion(
        primary_direct, policy=PromotionPolicy(baseline_arm="base", candidate_arm="model-b")
    )
    res = apply_router_promotion(
        cfg_path,
        tier_name="tier:oss-fast",
        candidate_backend_id="oss:model-b",
        decision=dec_direct,
    )
    assert res.updated_tier == ("oss:model-b", "oss:model-a")


def test_r2_b9_path_collisions_and_cli_clean_exit_code_2(tmp_path: Path) -> None:
    primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(primary), encoding="utf-8")
    holdout_path = tmp_path / "holdout.json"
    holdout_path.write_text(json.dumps(primary), encoding="utf-8")
    router_path = tmp_path / "router.json"
    router_cfg = {
        "backends": {"cand": _valid_router_backend(8001)},
        "tiers": {"tier:oss-fast": ["oss:cand"]},
    }
    router_path.write_text(json.dumps(router_cfg), encoding="utf-8")
    router_sha16 = hashlib.sha256(router_path.read_bytes()).hexdigest()[:16]
    backup_dir = tmp_path / "backups"

    # Promotion CLI path collisions must exit with code 2 BEFORE any write or mutation.
    collision_invocations = [
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--out",
            str(report_path),
        ],
        [
            "--report",
            str(report_path),
            "--holdout-report",
            str(holdout_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--out",
            str(holdout_path),
        ],
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--router-config",
            str(router_path),
            "--out",
            str(router_path),
        ],
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--router-config",
            str(report_path),
            "--tier",
            "tier:oss-fast",
            "--candidate-backend",
            "oss:cand",
            "--apply-on-promote",
        ],
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--router-config",
            str(router_path),
            "--tier",
            "tier:oss-fast",
            "--candidate-backend",
            "oss:cand",
            "--backup-dir",
            str(backup_dir),
            "--out",
            str(backup_dir / f"{router_path.name}.bak-{router_sha16}"),
            "--apply-on-promote",
        ],
    ]
    for argv in collision_invocations:
        with pytest.raises(SystemExit) as exc:
            promotion_gate_main(argv)
        assert exc.value.code == 2

    # Corpus bridge input/output path collision must exit with code 2 BEFORE writing.
    collide_dir = tmp_path / "bridge_dir"
    collide_dir.mkdir()
    collide_in = collide_dir / "sft_train.jsonl"
    orig_line = json.dumps(_make_trace_dict(attempt_id="att_col", receipt_id="rcpt_col")) + "\n"
    collide_in.write_text(orig_line, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        corpus_bridge_main(["--in", str(collide_in), "--out-dir", str(collide_dir)])
    assert exc.value.code == 2
    assert collide_in.read_text(encoding="utf-8") == orig_line

    # Deep recursion and numeric overflow exit cleanly with code 2 in both CLIs (no tracebacks).
    deep_json = tmp_path / "deep.json"
    deep_json.write_text("[" * 2500 + "]" * 2500, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        promotion_gate_main(
            ["--report", str(deep_json), "--baseline-arm", "base", "--candidate-arm", "cand"]
        )
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        corpus_bridge_main(
            ["--in", str(deep_json), "--out-dir", str(tmp_path / "deep_out"), "--strict"]
        )
    assert exc.value.code == 2

    overflow_json = tmp_path / "overflow.json"
    overflow_json.write_text(
        json.dumps(_make_trace_dict(attempt_id="ov", receipt_id="rov")).replace(
            "85.0", "1" + "0" * 500
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        corpus_bridge_main(
            ["--in", str(overflow_json), "--out-dir", str(tmp_path / "ov_out"), "--strict"]
        )
    assert exc.value.code == 2


def test_r2_b10_fifo_nonblocking_refusal_and_durable_backup_fsync(tmp_path: Path) -> None:
    # 1. Named FIFO must fail immediately (O_NONBLOCK) without hanging in BOTH modules.
    fifo_path = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo_path)
    with pytest.raises(ValueError, match="not a regular file"):
        build_corpus(fifo_path, tmp_path / "fifo_out")
    with pytest.raises(ValueError, match="not a regular file"):
        load_strict_json_file(fifo_path)

    # 2. Backup directory fsync failure must abort BEFORE touching live router_config.
    router_cfg_path = tmp_path / "live_router.json"
    router_cfg = {
        "backends": {
            "base": _valid_router_backend(8001),
            "cand": _valid_router_backend(8002),
        },
        "tiers": {"tier:oss-fast": ["oss:base"]},
    }
    router_cfg_path.write_text(json.dumps(router_cfg, indent=2) + "\n", encoding="utf-8")
    original_bytes = router_cfg_path.read_bytes()

    primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})
    dec = evaluate_promotion(
        primary, policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    )
    assert dec.verdict == "PROMOTE"

    real_fsync = os.fsync
    fsync_calls = 0

    def fail_on_backup_dir_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        # Call 1 = backup temp file fsync; Call 2 = backup parent dir fsync.
        if fsync_calls == 2:
            raise OSError("simulated backup directory fsync failure")
        real_fsync(fd)

    with (
        patch("swarmlab.rsi.promotion_gate.os.fsync", side_effect=fail_on_backup_dir_fsync),
        pytest.raises(OSError, match="simulated backup directory fsync failure"),
    ):
        apply_router_promotion(
            router_cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:cand",
            decision=dec,
            backup_dir=tmp_path / "backups",
        )
    # Live router config MUST remain completely untouched.
    assert router_cfg_path.read_bytes() == original_bytes


def test_r2_end_to_end_real_harvest_to_jsonl_into_corpus_bridge(tmp_path: Path) -> None:
    """Exercise real trace_harvester.harvest_to_jsonl() piped directly into corpus_bridge."""
    run_dir = tmp_path / "real_run"
    problem_id = "prob_real_e2e"
    base_sha = "9ceee97713fe8b4602481994976cd52176591d5b"
    (run_dir / "ledger" / "problems").mkdir(parents=True)
    (run_dir / "ledger" / "attempts").mkdir(parents=True)
    (run_dir / "ledger" / "receipts").mkdir(parents=True)

    (run_dir / "ledger" / "problems" / f"{problem_id}.json").write_text(
        json.dumps(
            {
                "problem_id": problem_id,
                "title": "Real E2E Problem",
                "description": "End-to-end harvest -> corpus bridge test",
                "repo_url": "https://example.invalid/repo",
                "base_sha": base_sha,
                "allowed_paths": ["src/app.py"],
                "frozen_paths": ["tests/**"],
                "baseline_metric": 100.0,
                "verifier": {
                    "command": ["python3", "verify.py"],
                    "direction": "minimize",
                    "metric_key": "wall_s",
                    "parse_mode": "json_stdout",
                    "timeout_seconds": 60,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pos_aid = "att_real_pos"
    neg_aid = "att_real_neg"
    for aid, diff_line in (
        (pos_aid, "+return fast_path()\n"),
        (neg_aid, "+raise ValueError('broken')\n"),
    ):
        trajectories = run_dir / "ledger" / "trajectories"
        trajectories.mkdir(exist_ok=True)
        steps = _episode(aid + "x" * 4500)
        tid = hashlib.sha256(aid.encode()).hexdigest()
        identity = {"problem_id": problem_id, "attempt_id": aid, "trajectory_id": tid}
        transcripts = run_dir / "ledger" / "transcripts"
        transcripts.mkdir(exist_ok=True)
        (transcripts / f"{tid}.json").write_text(
            json.dumps({**identity, "transcript": {"messages": _messages(steps)}})
        )
        for step in steps:
            step["tool_name"] = step.pop("tool")
        (trajectories / f"{aid}.jsonl").write_text(
            json.dumps({**identity, "steps": steps}),
            encoding="utf-8",
        )
        (run_dir / "ledger" / "attempts" / f"{aid}.json").write_text(
            json.dumps(
                {
                    "attempt_id": aid,
                    "problem_id": problem_id,
                    "parent_attempt_id": None,
                    "base_sha": base_sha,
                    "contributor_id": "worker-1",
                    "created_at": "2026-12-20T05:00:00+00:00",
                    "hypothesis": f"patch for {aid}",
                    "model": {
                        "family": "openai-compatible",
                        "model_name": "oss:qwen3-coder",
                        "inference_mode": "api",
                    },
                    "patch_diff": (
                        f"diff --git a/src/app.py b/src/app.py\n"
                        f"--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-return slow()\n{diff_line}"
                    ),
                    "changed_paths": ["src/app.py"],
                    "metadata": {"run_status": "submitted"},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    # Write 3 distinct passing replicate receipts for pos_aid and 1 failing receipt for neg_aid.
    for rep_idx, metric in enumerate((82.0, 80.0, 81.0)):
        rid = f"rcpt_real_pos_{rep_idx}"
        (run_dir / "ledger" / "receipts" / f"{rid}.json").write_text(
            json.dumps(
                {
                    "receipt_id": rid,
                    "attempt_id": pos_aid,
                    "problem_id": problem_id,
                    "verdict": "pass",
                    "metric_value": metric,
                    "metrics": {"wall_s": metric},
                    "evidence_level": 3,
                    "sandbox_kind": "openswarm_firecracker",
                    "security_acceptance": True,
                    "allow_unsandboxed_reason": None,
                    "stdout_sha256": "a" * 64,
                    "stderr_sha256": "b" * 64,
                    "duration_seconds": 1.5,
                    "environment_digest": "c" * 64,
                    "replayed_from_base_sha": base_sha,
                    "verified_at": f"2026-12-20T05:0{rep_idx}:00+00:00",
                    "failure_reason": None,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    (run_dir / "ledger" / "receipts" / "rcpt_real_neg_0.json").write_text(
        json.dumps(
            {
                "receipt_id": "rcpt_real_neg_0",
                "attempt_id": neg_aid,
                "problem_id": problem_id,
                "verdict": "fail",
                "metric_value": None,
                "metrics": {},
                "evidence_level": 2,
                "sandbox_kind": "openswarm_firecracker",
                "security_acceptance": True,
                "allow_unsandboxed_reason": None,
                "stdout_sha256": "d" * 64,
                "stderr_sha256": "e" * 64,
                "duration_seconds": 1.0,
                "environment_digest": "c" * 64,
                "replayed_from_base_sha": base_sha,
                "verified_at": "2026-12-20T05:10:00+00:00",
                "failure_reason": "assertion failed",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    harvested_jsonl = tmp_path / "harvested.jsonl"
    h_report = harvest_to_jsonl(
        run_dirs=[run_dir],
        out_path=harvested_jsonl,
        config=HarvestConfig(min_replicates=3, include_negatives=True),
    )
    assert h_report.sft_positive == 1
    assert h_report.rlvr_negative == 1

    corpus_dir = tmp_path / "corpus_out"
    b_report = build_corpus(
        harvested_jsonl,
        corpus_dir,
        BridgeConfig(val_ratio=0.0, strict=True, include_dpo=True),
    )
    assert b_report.skipped_invalid == 0
    assert b_report.sft_train_count == 1
    assert b_report.dpo_train_count == 1
    assert b_report.rlvr_tasks_count == 1
    task = _read_jsonl(corpus_dir / "rlvr_tasks.jsonl")[0]
    assert task["problem_id"] == problem_id
    assert task["direction"] == "minimize"
    assert task["best_metric"] == 81.0
    chat = json.loads((corpus_dir / "sft_train.jsonl").read_text())["messages"]
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert chat[1]["content"] == "Optimize this benchmark"
    assert chat[2]["content"] == "Checking"
    assert chat[2]["tool_calls"][0]["function"]["arguments"]["cmd"] == pos_aid + "x" * 4500
    assert chat[3]["content"] == "12 passed"
    assert chat[3]["tool_call_id"] == chat[2]["tool_calls"][0]["id"]
    assert chat[4]["tool_calls"][0]["function"]["name"] == "finish"
    pair = json.loads((corpus_dir / "dpo_train.jsonl").read_text())
    assert pair["prompt"] == chat[:2]
    assert pair["chosen"] == [chat[2]]
    assert pair["rejected"][0]["tool_calls"][0]["function"]["arguments"]["cmd"].startswith(neg_aid)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (r'{"cmd":[{"\u0061pi_key":"private-value"}]}', "redacted_target"),
        ('{"cmd":{"api_key":\n"private-value"}}', "redacted_target"),
        ('{"cmd":"export password=x"}', "redacted_target"),
        ('{"cmd":"[REDACTED]"}', "redacted_target"),
        ('{"cmd":"__invalid_json__"}', "invalid_arguments"),
        ('{"cmd":{"__invalid_json__":true}}', "invalid_arguments"),
        ('{"cmd":"ls","timeout_s":true}', "invalid_arguments"),
        ('{"cmd":"ls","timeout_s":0}', "invalid_arguments"),
        ('{"command":"ls"}', "invalid_arguments"),
        ("{}", "invalid_arguments"),
    ],
)
def test_replay_target_guard(tmp_path: Path, raw: str, reason: str) -> None:
    steps = _episode("ls")
    steps[1]["output_summary"] = (
        '{"content":null,"tool_calls":[{"name":"bash","arguments":' + raw + "}]}"
    )
    steps[2]["input_summary"] = raw
    source = tmp_path / "input"
    source.write_text(json.dumps(_make_trace_dict(tool_trace=steps)))
    report = build_corpus(source, tmp_path / "out")
    assert report.chat_drops_by_reason == {reason: 1}
    assert not (tmp_path / "out/sft_train.jsonl").read_bytes()


@pytest.mark.parametrize(
    "case",
    [
        "loop",
        "bad_turn",
        "bad_receipt",
        "prompt_marker",
        "literal",
        "post",
        "both",
        "limit",
        "mismatch",
        "missing",
        "corrupt",
        "symlink",
        "oversized",
    ],
)
def test_transcript_provenance(tmp_path: Path, case: str) -> None:
    from swarmlab.rlvr import trace_harvester as h

    steps = _episode("ls")
    marker = "\n...[truncated 92 chars]...\n"
    text = "x" * (8000 - len(marker)) + marker if case in ("loop", "both") else "printed" + marker
    visible = text
    if case == "loop":
        visible += "\nTurn 2/10.  Tokens used: 1; spent: 2 microdollars; tool output cap per call: 9000 bytes."
    if case in ("post", "both"):
        visible = (text if case == "both" else "").ljust(20000, "x")
        text = visible[:10600] + marker + visible[-(5400 - len(marker)) :]
    if case == "limit":
        text = visible = text.ljust(65536, "x")
    steps[2]["output_summary"] = text
    identity = {"attempt_id": "a", "problem_id": "p", "trajectory_id": "a" * 64}
    messages = _messages(steps)
    messages[3]["content"] = visible
    if case == "bad_turn":
        messages[3]["content"] = (
            visible
            + "\nTurn 3/10.  Tokens used: 1; spent: 2 microdollars; tool output cap per call: 9000 bytes."
        )
    if case == "bad_receipt":
        identity["receipt_id"] = "one"
    if case == "prompt_marker":
        steps[0]["input_summary"] = str(steps[0]["input_summary"]) + marker
        messages[1]["content"] = str(messages[1]["content"]) + marker
    if case == "mismatch":
        messages[3]["tool_call_id"] = "wrong"
    (tmp_path / "trajectories").mkdir()
    (tmp_path / "trajectories/t.jsonl").write_text(
        json.dumps({**identity, "steps": [dict(s, tool_name=s["tool"]) for s in steps]})
    )
    if case == "bad_receipt":
        identity["receipt_id"] = "two"
    (tmp_path / "transcripts").mkdir()
    path = tmp_path / "transcripts" / (identity["trajectory_id"] + ".json")
    if case == "symlink":
        path.symlink_to(tmp_path / "trajectories/t.jsonl")
    elif case == "oversized":
        with path.open("wb") as stream:
            stream.truncate(64 * 1024 * 1024 + 1)
    elif case != "missing":
        path.write_text(
            "{"
            if case == "corrupt"
            else json.dumps({**identity, "transcript": {"messages": messages}})
        )
    counters = h._MutableCounters()
    loaded = h._load_trajectory_steps(tmp_path, counters)["a", "p"]
    accepted = case in ("loop", "literal", "prompt_marker")
    assert loaded[2]["observation_complete"] is accepted
    assert counters.unverified_transcripts == int(not accepted)
    source = tmp_path / "in"
    source.write_text(json.dumps(_make_trace_dict(tool_trace=loaded)))
    out = tmp_path / "out"
    assert corpus_bridge_main(["--in", str(source), "--out-dir", str(out), "--val-ratio", "0"]) == 0
    emitted = (out / "sft_train.jsonl").read_text()
    assert bool(emitted) is accepted
    if accepted:
        assert json.loads(emitted)["messages"][3]["content"] == visible


@pytest.mark.parametrize(
    "payload",
    [
        "api_key:\ncanary",
        r"{\"password\":\"canary\"}",
        json.dumps(json.dumps({"password": "canary"})),
        r'prefix {"p\u0061ssword":"canary"}',
        r'{"password":"first\"canary"}',
        "-----BEGIN " + "PRIVATE KEY-----\ncanary",
        *(
            form.format(key)
            for key in (
                "AWS_SECRET_ACCESS_KEY",
                "SECRET_KEY",
                "PRIVATE_KEY",
                "access_key",
                "DB_PASSWD",
                "DB_PWD",
                "authorization",
                "X-Auth-Token",
                "Cookie",
                "api_key",
                "db_password",
                "client_secret",
            )
            for form in ("{}=canary", "{}: canary", '{{"{}":"canary"}}')
        ),
    ],
)
def test_text_credentials(payload: str) -> None:
    from swarmlab.rlvr import corpus_bridge as b
    from swarmlab.rlvr.trace_harvester import redact_secrets

    assert b._unsafe_artifact(payload, ())
    assert "canary" not in redact_secrets(payload)
    for position in ("prompt", "observation", "argument", "assistant"):
        steps = _episode(payload if position == "argument" else "ls")
        if position == "prompt":
            steps[0]["input_summary"] = "Use tools.\n\n" + payload
        elif position == "observation":
            steps[2]["output_summary"] = payload
        elif position == "assistant":
            action = json.loads(str(steps[1]["output_summary"]))
            action["content"] = payload
            steps[1]["output_summary"] = json.dumps(action)
        trace = b._parse_and_validate_record(_make_trace_dict(tool_trace=steps), extra_secrets=())
        if position in ("argument", "assistant"):
            with pytest.raises(ValueError, match="redacted_target"):
                b._build_sft_messages(trace, ())
        else:
            assert "canary" not in json.dumps(b._build_sft_messages(trace, ()))


def test_publication_veto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.rlvr import corpus_bridge as b

    source = tmp_path / "input"
    source.write_text(json.dumps(_make_trace_dict(tool_trace=_episode("ls"))))
    out = tmp_path / "out"

    build_corpus(source, out)
    assert len(list(out.iterdir())) == 6

    # Simulate a missed credential introduced after all redaction.
    def unsafe(_: object) -> bytes:
        return b'{"text":"DB_PWD: canary"}\n'

    monkeypatch.setattr(b, "_serialize_jsonl", unsafe)
    with pytest.raises(
        ValueError, match=r"^unsafe serialized training artifact; check for short secrets$"
    ):
        build_corpus(source, out)
    assert not list(out.iterdir())


def test_long_replay_and_code(tmp_path: Path) -> None:
    import time

    from swarmlab.rlvr import corpus_bridge as b
    from swarmlab.rlvr import trace_harvester as h

    code = "token: str, password: Option<String>, let key = h; secret_key: &SecretKey, $PWD=."
    start = time.monotonic()
    for text in (code, "a" * 200000 + ":", "x:" * 80000):
        assert h.redact_secrets(text) == text
        assert not b._unsafe_artifact(text, ())
    assert time.monotonic() - start < 5
    long = "a" * 14000
    steps = _episode(long, long + "...[truncated 92 chars]...")
    steps[0]["prompt_complete"] = True
    steps[2]["output_summary"] = long
    trace = b._parse_and_validate_record(_make_trace_dict(tool_trace=steps), extra_secrets=())
    assert json.dumps(b._build_sft_messages(trace, ())).count(long) == 3
    (tmp_path / "ledger").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        h.harvest_runs([tmp_path])


def test_replay_context_and_cli_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from swarmlab.rlvr.corpus_bridge import main

    rows: list[dict[str, object]] = []
    for i, obs in enumerate(
        [
            "x" * 2033 + "... [TRUNCATED]",
            "a\n...[truncated 92 chars]...\nb",
            "\ud800",
            "[truncated: 400 bytes total]",
            "ok",
            "ok",
            "ok",
        ]
    ):
        steps = _episode("ls")
        steps[0]["input_summary"] = (
            "Tools: bash(cmd, timeout_s?), read_board(after_seq?, kind?), finish(summary).\nAdditional tool: bench(reps=3)\n\nTask"
        )
        steps[1]["output_summary"] = json.dumps(
            {
                "content": [
                    None,
                    None,
                    None,
                    None,
                    "quoting [truncated",
                    "export password=x",
                    False,
                ][i],
                "tool_calls": [{"name": "read_board", "arguments": {}}],
            }
        )
        steps[2].update(tool="read_board", input_summary="{}", output_summary=obs)
        if i == 1:
            steps[2].pop("observation_complete")
        rows.append(_make_trace_dict(attempt_id=str(i), tool_trace=steps))
    for reason in ("missing_transcript", "invalid_transcript", "transcript_mismatch"):
        steps = _episode("ls")
        steps[2].update(observation_complete=False, observation_error=reason)
        rows.append(_make_trace_dict(attempt_id=reason, tool_trace=steps))
    source = tmp_path / "in"
    source.write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "out"
    assert main(["--in", str(source), "--out-dir", str(out), "--val-ratio", "0"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (
        report["chat_drops_by_reason"]
        == json.loads((out / "manifest.json").read_text())["counts"]["chat_drops_by_reason"]
        == {
            "clipped_observation": 1,
            "unknown_observation_provenance": 1,
            "missing_transcript": 1,
            "invalid_transcript": 1,
            "transcript_mismatch": 1,
            "invalid_unicode": 1,
            "redacted_target": 1,
            "invalid_or_incomplete": 1,
        }
    )
    chats = [json.loads(line) for line in (out / "sft_train.jsonl").read_text().splitlines()]
    assert sorted(row["messages"][2]["content"] for row in chats) == ["", "quoting [truncated"]
    assert {"bench", "read_board"} <= {t["function"]["name"] for t in chats[0]["tools"]}
    assert report["tool_schema_fallbacks"] == 0


def test_serialized_guard_precedes_publication(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.write_text(json.dumps(_make_trace_dict()))
    out = tmp_path / "out"
    with (
        patch(
            "swarmlab.rlvr.corpus_bridge._serialize_jsonl",
            return_value=b'{"nested":[{"\\u0061pi_key":"private-value"}]}\n',
        ),
        pytest.raises(ValueError, match="unsafe serialized"),
    ):
        build_corpus(source, out)
    assert not list(out.glob("*.jsonl"))


def test_truncated_after_finish_is_not_complete(tmp_path: Path) -> None:
    steps = _episode("ls")
    steps[0]["trajectory_clipped"] = True
    source = tmp_path / "input"
    source.write_text(json.dumps(_make_trace_dict(tool_trace=steps)))
    report = build_corpus(source, tmp_path / "out")
    assert report.chat_drops_by_reason == {"clipped_trajectory": 1}
    assert report.sft_train_count + report.sft_val_count == 0


def test_experimental_pairs_backfill(tmp_path: Path) -> None:
    rows = [_make_trace_dict(tool_trace=_episode("ls"))]
    for i, cmd in enumerate(["ls", "pwd", "pwd", "cat"]):
        rows.append(
            _make_trace_dict(
                attempt_id=f"n{i}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                metric=None,
                delta_pct=None,
                reward=-1 + i / 10,
                tool_trace=_episode(cmd),
                patch_diff="diff --git a/x b/x\n+broken\n",
            )
        )
    source = tmp_path / "in"
    source.write_text("\n".join(map(json.dumps, rows)))
    assert not build_corpus(source, tmp_path / "off", BridgeConfig(val_ratio=0)).dpo_train_count
    cfg = BridgeConfig(val_ratio=0, include_dpo=True, max_pairs_per_problem=2)
    report = build_corpus(source, tmp_path / "on", cfg)
    assert (
        report.dpo_train_count,
        report.dpo_duplicate_decisions,
        report.dpo_no_common_decision,
    ) == (2, 1, 1)
    assert report.tool_schema_fallbacks == 5
    for row in rows:
        row["base_sha"] = None
    source.write_text("\n".join(map(json.dumps, rows)))
    assert not build_corpus(source, tmp_path / "missing", cfg).dpo_train_count


def test_incomplete_actions_and_seed_mismatch(tmp_path: Path) -> None:
    steps = _episode("ls")
    steps.insert(0, {"source": "journal", "tool": "llm.turn", "output_summary": "junk"})
    records = [_make_trace_dict(tool_trace=steps)]
    for idx, bad in enumerate(("{}", "{", "... [TRUNCATED]", "...[truncated 3 chars]...")):
        broken = _episode("ls")
        broken[1]["output_summary"] = bad
        records.append(_make_trace_dict(attempt_id=f"bad{idx}", tool_trace=broken))
    mismatch = _episode("ls")
    mismatch[2]["tool"] = "read_file"
    records.append(_make_trace_dict(attempt_id="unmatched", tool_trace=mismatch))
    records.append(_make_trace_dict(attempt_id="legacy", tool_trace=[]))
    records.append(
        _make_trace_dict(
            attempt_id="other",
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            metric=None,
            delta_pct=None,
            reward=-0.5,
            tool_trace=_episode("cat", "Other seed"),
        )
    )
    for aid in ("neg1", "neg2"):
        records.append(
            _make_trace_dict(
                attempt_id=aid,
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                metric=None,
                delta_pct=None,
                reward=-0.5,
                patch_diff="diff --git a/x b/x\n+broken\n",
                tool_trace=_episode("cat"),
            )
        )
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(map(json.dumps, records)))
    out = tmp_path / "out"
    report = build_corpus(source, out, BridgeConfig(val_ratio=0.0, include_dpo=True))
    assert report.sft_train_count == 1 and report.dpo_train_count == 1
    counts = json.loads((out / "manifest.json").read_text())["counts"]
    assert counts["invalid_or_incomplete_chats"] == 6
    assert counts["dpo_context_mismatches"] == 1
    assert counts["dpo_duplicate_decisions"] == 1


# ---------------------------------------------------------------------------
# Part 4: Round 3 precision regression tests
# ---------------------------------------------------------------------------


def test_r3_b1_router_tier_canonical_oss_target_and_tier_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})
    decision = evaluate_promotion(
        primary, policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    )
    assert decision.verdict == "PROMOTE"

    # 1. Bare candidate_backend_id="cand" canonicalizes to "oss:cand" with zero duplicates,
    #    preserving valid OSS and frontier route fallbacks.
    cfg_path = tmp_path / "oss_backends.json"
    cfg = {
        "backends": {
            "base": _valid_router_backend(8001, upstream_model="qwen-base"),
            "cand": _valid_router_backend(8002, upstream_model="qwen-cand"),
        },
        "tiers": {
            "tier:oss-fast": ["oss:base", "oss:cand", "auto-claude-opus-5-5"],
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    res = apply_router_promotion(
        cfg_path,
        tier_name="tier:oss-fast",
        candidate_backend_id="cand",
        decision=decision,
    )
    assert res.candidate_backend_id == "oss:cand"
    assert res.updated_tier == ("oss:cand", "oss:base", "auto-claude-opus-5-5")

    written = json.loads(cfg_path.read_text(encoding="utf-8"))
    tier_targets = cast(list[str], written["tiers"]["tier:oss-fast"])
    backend_keys = set(cast(dict[str, object], written["backends"]).keys())
    assert tier_targets == ["oss:cand", "oss:base", "auto-claude-opus-5-5"]
    assert len(tier_targets) == len(set(tier_targets))
    # Verify swarm_router_v2.load_oss_config target rules: every oss:* target exists in
    # backends and no bare backend name appears in tiers.
    for target in tier_targets:
        assert target not in backend_keys
        if target.startswith("oss:"):
            assert target.removeprefix("oss:") in backend_keys

    # 2. CLI --candidate-backend cand --arm-backend cand=cand writes canonical ["oss:cand", ...].
    cli_cfg_path = tmp_path / "cli_oss_backends.json"
    cli_cfg = {
        "backends": {
            "base": _valid_router_backend(8001, upstream_model="qwen-base"),
            "cand": _valid_router_backend(8002, upstream_model="qwen-cand"),
        },
        "tiers": {"tier:oss-fast": ["oss:base", "oss:cand"]},
    }
    cli_cfg_path.write_text(json.dumps(cli_cfg, indent=2) + "\n", encoding="utf-8")
    report_path = tmp_path / "bakeoff.json"
    report_path.write_text(json.dumps(primary), encoding="utf-8")

    rc = promotion_gate_main(
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--router-config",
            str(cli_cfg_path),
            "--tier",
            "tier:oss-fast",
            "--candidate-backend",
            "cand",
            "--arm-backend",
            "cand=cand",
            "--apply-on-promote",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["router_promotion"]["candidate_backend_id"] == "oss:cand"
    assert cli_out["router_promotion"]["updated_tier"] == ["oss:cand", "oss:base"]
    cli_written = json.loads(cli_cfg_path.read_text(encoding="utf-8"))
    assert cli_written["tiers"]["tier:oss-fast"] == ["oss:cand", "oss:base"]

    # 3. Malformed existing tier entries (bare backend key, unknown oss:<missing>, nested tier)
    #    are rejected fail-closed BEFORE any backup or file write.
    for bad_tier, match in (
        (["base", "oss:cand"], "bare backend target"),
        (["oss:missing", "oss:base"], "unknown or invalid OSS backend target"),
        (["tier:frontier", "oss:base"], "nested tier target"),
    ):
        bad_cfg_path = tmp_path / f"bad_{abs(hash(tuple(bad_tier)))}.json"
        bad_cfg = {
            "backends": {
                "base": _valid_router_backend(8001, upstream_model="qwen-base"),
                "cand": _valid_router_backend(8002, upstream_model="qwen-cand"),
            },
            "tiers": {"tier:oss-fast": bad_tier},
        }
        bad_cfg_path.write_text(json.dumps(bad_cfg, indent=2) + "\n", encoding="utf-8")
        before = bad_cfg_path.read_bytes()
        with pytest.raises(ValueError, match=match):
            apply_router_promotion(
                bad_cfg_path,
                tier_name="tier:oss-fast",
                candidate_backend_id="cand",
                decision=decision,
            )
        assert bad_cfg_path.read_bytes() == before


def test_r3_b4_bounded_deterministic_dpo_selection_on_equal_rewards(tmp_path: Path) -> None:
    # 300 chosen x 300 rejected = 90,000 equal-reward pairs (all margin == 1.3).
    # Best-first min-heap must terminate in O(limit * log(limit)) pops/pushes (<= 50).
    rows: list[dict[str, object]] = []
    chosen_ids: list[tuple[str, str]] = []
    rejected_ids: list[tuple[str, str]] = []

    for idx in range(300):
        c_aid = f"att_eq_c_{idx:03d}"
        c_rid = f"rcpt_eq_c_{idx:03d}"
        c_rec = _make_trace_dict(
            problem_id="prob_equal_ties",
            attempt_id=c_aid,
            receipt_id=c_rid,
            split="sft_positive",
            metric=80.0,
            baseline_metric=100.0,
            delta_pct=20.0,
            reward=0.8,
            patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+chosen={idx}\n",
        )
        rows.append(c_rec)
        chosen_ids.append((cast(str, c_rec["record_id"]), c_aid))

        r_aid = f"att_eq_r_{idx:03d}"
        r_rid = f"rcpt_eq_r_{idx:03d}"
        r_rec = _make_trace_dict(
            problem_id="prob_equal_ties",
            attempt_id=r_aid,
            receipt_id=r_rid,
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            replicates=1,
            metric=None,
            baseline_metric=100.0,
            delta_pct=None,
            reward=-0.5,
            patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+rejected={idx}\n",
        )
        rows.append(r_rec)
        rejected_ids.append((cast(str, r_rec["record_id"]), r_aid))

    # Also add a rejected record sharing attempt_id with the lexicographically smallest chosen
    # record to confirm same-attempt pairs are skipped without breaking boundedness or order.
    chosen_ids.sort(key=lambda pair: pair[0])
    rejected_ids.sort(key=lambda pair: pair[0])
    first_chosen_rec_id, first_chosen_aid = chosen_ids[0]
    same_att_neg = _make_trace_dict(
        problem_id="prob_equal_ties",
        attempt_id=first_chosen_aid,
        receipt_id="rcpt_same_att_neg",
        split="rlvr_negative",
        verdict="fail",
        promoted=False,
        replicates=1,
        metric=None,
        baseline_metric=100.0,
        delta_pct=None,
        reward=-0.5,
        patch_diff="diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+same_att_neg\n",
    )
    rows.append(same_att_neg)

    in_path = tmp_path / "equal_ties.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "equal_ties_out"

    with (
        patch("swarmlab.rlvr.corpus_bridge.heapq.heappop", wraps=heapq.heappop) as pop_spy,
        patch("swarmlab.rlvr.corpus_bridge.heapq.heappush", wraps=heapq.heappush) as push_spy,
    ):
        rep = build_corpus(
            in_path,
            out_dir,
            BridgeConfig(include_dpo=True, val_ratio=0.0, max_pairs_per_problem=5),
        )

    assert rep.dpo_train_count == 5
    assert pop_spy.call_count <= 50, f"expected <= 50 heap pops, got {pop_spy.call_count}"
    assert push_spy.call_count <= 50, f"expected <= 50 heap pushes, got {push_spy.call_count}"

    dpo_rows = _read_jsonl(out_dir / "dpo_train.jsonl")
    assert len(dpo_rows) == 5
    expected_pairs = [(first_chosen_rec_id, r_id) for r_id, _ in rejected_ids[:5]]
    actual_pairs = [
        (cast(str, row["chosen_record_id"]), cast(str, row["rejected_record_id"]))
        for row in dpo_rows
    ]
    assert actual_pairs == expected_pairs
    assert all(row["margin"] == 1.3 for row in dpo_rows)


def test_r4_b4_near_equal_scores_match_exhaustive_ordering(tmp_path: Path) -> None:
    # Regression for distinct scores that round to the same 12-decimal margin:
    # chosen_hi (0.8000000000001) vs chosen_lo (0.8) against rejected (-0.5)
    # both round to margin 1.3, plus exact ties on 0.8 and -0.5.
    # Exact-rational heap ranking must match exhaustive ordering for every limit.
    chosen_specs = [
        ("att_near_c_hi", "rcpt_near_c_hi", 0.8000000000001),
        ("att_near_c_lo1", "rcpt_near_c_lo1", 0.8),
        ("att_near_c_lo2", "rcpt_near_c_lo2", 0.8),
        ("att_near_c_sub", "rcpt_near_c_sub", 0.80000000000005),
    ]
    rejected_specs = [
        ("att_near_r_1", "rcpt_near_r_1", -0.5),
        ("att_near_r_2", "rcpt_near_r_2", -0.5),
        ("att_near_r_3", "rcpt_near_r_3", -0.5000000000001),
    ]
    rows: list[dict[str, object]] = []
    chosen_recs: list[tuple[str, float]] = []
    rejected_recs: list[tuple[str, float]] = []
    for idx, (aid, rid, rew) in enumerate(chosen_specs):
        rec = _make_trace_dict(
            problem_id="prob_near_equal",
            attempt_id=aid,
            receipt_id=rid,
            split="sft_positive",
            metric=80.0,
            baseline_metric=100.0,
            delta_pct=20.0,
            reward=rew,
            patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+near_c={idx}\n",
        )
        rows.append(rec)
        chosen_recs.append((cast(str, rec["record_id"]), rew))
    for idx, (aid, rid, rew) in enumerate(rejected_specs):
        rec = _make_trace_dict(
            problem_id="prob_near_equal",
            attempt_id=aid,
            receipt_id=rid,
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            replicates=1,
            metric=None,
            baseline_metric=100.0,
            delta_pct=None,
            reward=rew,
            patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+near_r={idx}\n",
        )
        rows.append(rec)
        rejected_recs.append((cast(str, rec["record_id"]), rew))

    in_path = tmp_path / "near_equal.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Exhaustive reference ranking over all 12 pairs using exact rational margins.
    from fractions import Fraction

    exhaustive_all = sorted(
        [
            (-(Fraction(c_rew) - Fraction(r_rew)), c_id, r_id)
            for c_id, c_rew in chosen_recs
            for r_id, r_rew in rejected_recs
        ]
    )
    expected_full = [(c_id, r_id) for _, c_id, r_id in exhaustive_all]

    for limit in (1, 2, 3, 5, len(expected_full)):
        out_dir = tmp_path / f"near_equal_out_{limit}"
        rep = build_corpus(
            in_path,
            out_dir,
            BridgeConfig(include_dpo=True, val_ratio=0.0, max_pairs_per_problem=limit),
        )
        assert rep.dpo_train_count == limit
        dpo_rows = _read_jsonl(out_dir / "dpo_train.jsonl")
        actual = [
            (cast(str, row["chosen_record_id"]), cast(str, row["rejected_record_id"]))
            for row in dpo_rows
        ]
        assert actual == expected_full[:limit]


def test_r5_b4_tiny_positive_margins_terminate_in_constant_heap_work(tmp_path: Path) -> None:
    # 200 chosen (0.8000000000001) x 200 rejected (0.8) = 40,000 pairs whose exact
    # margin (~1e-13) is positive but rounds to 0.0 at 12 decimals. The heap must
    # terminate on the first pop instead of scanning the Cartesian product.
    rows: list[dict[str, object]] = []
    for idx in range(200):
        rows.append(
            _make_trace_dict(
                problem_id="prob_tiny_pos",
                attempt_id=f"att_tp_c_{idx:03d}",
                receipt_id=f"rcpt_tp_c_{idx:03d}",
                split="sft_positive",
                metric=80.0,
                baseline_metric=100.0,
                delta_pct=20.0,
                reward=0.8000000000001,
                patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+tp_c={idx}\n",
            )
        )
        rows.append(
            _make_trace_dict(
                problem_id="prob_tiny_pos",
                attempt_id=f"att_tp_r_{idx:03d}",
                receipt_id=f"rcpt_tp_r_{idx:03d}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                baseline_metric=100.0,
                delta_pct=None,
                reward=0.8,
                patch_diff=f"diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-x\n+tp_r={idx}\n",
            )
        )

    in_path = tmp_path / "tiny_pos.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "tiny_pos_out"

    with (
        patch("swarmlab.rlvr.corpus_bridge.heapq.heappop", wraps=heapq.heappop) as pop_spy,
        patch("swarmlab.rlvr.corpus_bridge.heapq.heappush", wraps=heapq.heappush) as push_spy,
    ):
        rep = build_corpus(
            in_path,
            out_dir,
            BridgeConfig(include_dpo=True, val_ratio=0.0, max_pairs_per_problem=1),
        )

    assert rep.dpo_train_count == 0
    assert rep.dpo_val_count == 0
    assert pop_spy.call_count <= 2, f"expected <= 2 heap pops, got {pop_spy.call_count}"
    assert push_spy.call_count == 0, f"expected 0 heap pushes, got {push_spy.call_count}"


def test_r3_b3_reject_explicit_null_pools() -> None:
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    valid_primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})

    null_pools_report: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.8, "failed_pools": 0},
            "cand": {"relative_improvement": 2.0, "failed_pools": 0},
        },
        "pools": None,
        "policies": [{"name": "p1"}],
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

    dec_primary = evaluate_promotion(null_pools_report, policy=policy)
    assert dec_primary.verdict == "REJECT"
    assert any("malformed 'pools'" in r for r in dec_primary.reasons)

    dec_holdout = evaluate_promotion(
        valid_primary,
        policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand", require_holdout=True),
        holdout_reports=(null_pools_report,),
    )
    assert dec_holdout.verdict == "REJECT"
    assert any("malformed 'pools'" in r for r in dec_holdout.reasons)


def test_r3_b4_global_attempt_id_split_disjoint_across_problems(tmp_path: Path) -> None:
    # Identical attempt_id must map to the exact same split across any problem_id.
    for idx in range(50):
        aid = f"shared_att_{idx:03d}"
        split_a = assign_dataset_split("prob_alpha", aid, val_ratio=0.5)
        split_b = assign_dataset_split("prob_beta", aid, val_ratio=0.5)
        assert split_a == split_b

    rows: list[dict[str, object]] = []
    rec_to_attempt: dict[str, str] = {}
    for idx in range(25):
        shared_aid = f"att_reused_{idx:03d}"
        for prob_idx, pid in enumerate(("prob_one", "prob_two")):
            pos = _make_trace_dict(
                problem_id=pid,
                attempt_id=shared_aid,
                receipt_id=f"rcpt_pos_{prob_idx}_{idx:03d}",
                split="sft_positive",
                metric=75.0 + idx * 0.2,
                baseline_metric=100.0,
                delta_pct=25.0 - idx * 0.2,
                reward=0.85,
                patch_diff=f"diff --git a/p.py b/p.py\n@@ -1 +1 @@\n-old\n+v={prob_idx}_{idx}\n",
            )
            rows.append(pos)
            rec_to_attempt[cast(str, pos["record_id"])] = shared_aid

            neg_aid = f"att_neg_reused_{idx:03d}"
            neg = _make_trace_dict(
                problem_id=pid,
                attempt_id=neg_aid,
                receipt_id=f"rcpt_neg_{prob_idx}_{idx:03d}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                baseline_metric=100.0,
                delta_pct=None,
                reward=-0.5,
                patch_diff=f"diff --git a/p.py b/p.py\n@@ -1 +1 @@\n-old\n+bad={prob_idx}_{idx}\n",
            )
            rows.append(neg)
            rec_to_attempt[cast(str, neg["record_id"])] = neg_aid

    in_path = tmp_path / "global_split.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "global_split_out"

    rep = build_corpus(
        in_path, out_dir, BridgeConfig(include_dpo=True, val_ratio=0.4, max_pairs_per_problem=32)
    )
    assert rep.sft_train_count > 0 and rep.sft_val_count > 0
    assert rep.dpo_train_count > 0 and rep.dpo_val_count > 0

    train_attempts: set[str] = set()
    val_attempts: set[str] = set()
    for row in _read_jsonl(out_dir / "sft_train.jsonl"):
        train_attempts.add(cast(str, cast(dict[str, object], row["metadata"])["attempt_id"]))
    for row in _read_jsonl(out_dir / "sft_val.jsonl"):
        val_attempts.add(cast(str, cast(dict[str, object], row["metadata"])["attempt_id"]))
    for row in _read_jsonl(out_dir / "dpo_train.jsonl"):
        train_attempts.add(rec_to_attempt[cast(str, row["chosen_record_id"])])
        train_attempts.add(rec_to_attempt[cast(str, row["rejected_record_id"])])
    for row in _read_jsonl(out_dir / "dpo_val.jsonl"):
        val_attempts.add(rec_to_attempt[cast(str, row["chosen_record_id"])])
        val_attempts.add(rec_to_attempt[cast(str, row["rejected_record_id"])])

    assert train_attempts.isdisjoint(val_attempts)


def test_r3_nb1_failed_baseline_row_mirrors_bakeoff_comparison() -> None:
    # Mirror bakeoff._comparison on failed pairs: use min(-1.0, -abs(base_rel)) whenever
    # base_row["relative_improvement"] is a finite float, even when base_row["valid"] is False.
    pools: list[dict[str, object]] = []
    for seed in range(8):
        if seed == 0:
            pools.append(
                {
                    "run_id": f"pool-base-p1-{seed}",
                    "arm": "base",
                    "pack": "p1",
                    "seed": seed,
                    "budget": 2.0,
                    "valid": False,
                    "relative_improvement": 2.5,
                    "failure": "execution failed: late_error",
                }
            )
            pools.append(
                {
                    "run_id": f"pool-cand-p1-{seed}",
                    "arm": "cand",
                    "pack": "p1",
                    "seed": seed,
                    "budget": 2.0,
                    "valid": True,
                    "relative_improvement": 0.30,
                }
            )
        else:
            pools.append(
                {
                    "run_id": f"pool-base-p1-{seed}",
                    "arm": "base",
                    "pack": "p1",
                    "seed": seed,
                    "budget": 2.0,
                    "valid": True,
                    "relative_improvement": 0.10,
                }
            )
            pools.append(
                {
                    "run_id": f"pool-cand-p1-{seed}",
                    "arm": "cand",
                    "pack": "p1",
                    "seed": seed,
                    "budget": 2.0,
                    "valid": True,
                    "relative_improvement": 0.30,
                }
            )

    expected_deltas = [-2.5, *([0.20] * 7)]
    expected_mean = sum(expected_deltas) / len(expected_deltas)
    report_obj: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.70, "failed_pools": 1},
            "cand": {"relative_improvement": 2.40, "failed_pools": 0},
        },
        "policies": [{"name": "p1"}],
        "pools": pools,
        "comparisons": {
            "cand": {
                "mean_delta": expected_mean,
                "nonzero": 8,
                "pack_deltas": {"p1": expected_deltas},
            }
        },
    }

    dec = evaluate_promotion(
        report_obj, policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    )
    assert dec.verdict == "REJECT"
    assert not any("inconsistent with recomputed" in r for r in dec.reasons)
    assert dec.mean_delta is not None and abs(dec.mean_delta - expected_mean) < 1e-12


# ---------------------------------------------------------------------------
# Part 5: Round 5 unified secret guard, completeness, and provenance regressions
# ---------------------------------------------------------------------------

_R5_CANARY = "CANARY_SECRET_77419"


def _r5_adversarial_payloads() -> list[tuple[str, str]]:
    """Every credential form from R5 blockers 1-5 and Opus gaps (synthetic only)."""
    c = _R5_CANARY
    return [
        # Blocker 1: 11 multiline assignment forms
        ("ml_triple_dq", 'api_key = """\n' + c + '\n"""'),
        ("ml_triple_sq", "api_key = '''\n" + c + "\n'''"),
        ("ml_triple_r", 'api_key = r"""\n' + c + '\n"""'),
        ("ml_triple_f", 'api_key = f"""\n' + c + '\n"""'),
        ("ml_triple_b", "api_key = b'''\n" + c + "\n'''"),
        ("ml_paren", 'api_key = (\n  "' + c + '"\n)'),
        ("ml_backtick", "const api_key = `\n" + c + "\n`;"),
        ("ml_backslash", "export API_KEY=\\\n" + c),
        ("ml_backslash_ws", "export API_KEY=\\ \n" + c),
        ("ml_yaml_comment", "api_key: # prod\n  " + c),
        ("ml_yaml_anchor", "api_key: &a\n  " + c),
        ("ml_yaml_tag", "api_key: !!str\n  " + c),
        # Blocker 2: JSON-escaped URLs on localhost/IP/internal hosts + userinfo-only URLs
        ("url_esc_localhost", r'{"url": "https:\/\/admin:' + c + r'@localhost:5432\/app"}'),
        ("url_esc_ip", r"postgres:\/\/user:" + c + r"@10.0.0.1:5432\/prod"),
        ("url_esc_internal", r"redis:\/\/:" + c + r"@redis-primary:6379\/0"),
        ("url_userinfo_only", "https://" + c + "@10.0.0.1/org/repo.git"),
        # Blocker 3: redactor/veto parity (must never crash build_corpus)
        (
            "pgp_block",
            "-----BEGIN "
            + "PGP PRIVATE KEY BLOCK-----\n"
            + c
            + "\n-----END "
            + "PGP PRIVATE KEY BLOCK-----",
        ),
        ("underscore_sk", "foo_" + "sk" + "-" + c + "abcdef"),
        ("underscore_jwt", "jwt_eyJhbGciOiJIUzI1NiJ9." + c + ".sig123456"),
        ("unicode_sk", r"\u0073k-ant-api03-" + c),
        ("unicode_ghp", r"\u0067hp_" + c + "12345"),
        ("unicode_bearer", r"\u0042earer " + c + "token"),
        ("unicode_url", r"https://admin:" + c + r"\u0040localhost:5432/db"),
        # Blocker 4: PEM END-only tail, truncation-split, ASIA, suffixed vars, curl -u, xapp-, 5-part JWE
        ("pem_end_tail", c + "\n-----END " + "RSA PRIVATE KEY-----"),
        ("pgp_end_tail", c + "\n-----END " + "PGP PRIVATE KEY BLOCK-----"),
        ("trunc_split_assign", "API_KEY=head\n...[truncated 92 chars]...\n" + c),
        ("trunc_split_sk", "sk" + "-ant-api03-abcd\n...[truncated 92 chars]...\n" + c),
        ("aws_asia", "AWS_ACCESS_KEY_ID=" + "AS" + "IAIOSFODNN7EXAMPLE"),
        ("suffix_api_key", "OPENAI_API_KEY_PROD=" + c),
        ("suffix_auth_token", "AUTH_TOKEN_V2=" + c),
        ("suffix_db_password", "DB_PASSWORD_PRIMARY=" + c),
        ("suffix_private_key", "PRIVATE_KEY_HEX=" + c),
        ("curl_short_u", "curl -u admin:" + c + " https://example.invalid/api"),
        ("curl_long_user", "curl --user admin:" + c + " https://example.invalid/api"),
        ("curl_long_user_eq", "curl --user=admin:" + c + " https://example.invalid/api"),
        ("slack_xapp", "xapp" + "-1-A0123-" + c),
        ("jwe_5part_dir", "eyJhbGciOiJkaXIifQ..iv1234." + c + ".tag9012"),
        ("jwe_5part_rsa", "eyJhbGciOiJSU0EifQ.enckey.iv1234." + c + ".tag9012"),
        # Blocker 5: exempt-code prefix bypasses
        ("exempt_token_semi", "token=0;" + c),
        ("exempt_password_semi", "password=0;" + c),
        ("exempt_input_or", 'secret: input.or("secret", "' + c + '")'),
        ("exempt_type_comma", "password: str," + c),
        ("exempt_type_semi", "api_key: str;" + c),
        ("exempt_secret_true", "secret: true," + c),
        ("exempt_dollar_pwd", "$PWD=" + c),
        # Opus additions
        ("cli_token_flag", "tool --token " + c),
        ("cli_password_flag", "tool --password " + c),
        ("passphrase_assign", "passphrase=" + c),
        ("credentials_yaml", "credentials: " + c),
        ("hf_token", "hf" + "_" + "aBcDeFgHiJkLmNoP123456"),
        ("npm_token", "npm" + "_" + "aBcDeFgHiJkLmNoP123456"),
        ("board_seed_hex", "SWARMLAB_BOARD_SEED=0123456789abcdef0123456789abcdef"),
    ]


def _make_r5_e2e_run(
    run_dir: Path,
    *,
    attempt_id: str,
    steps: list[dict[str, object]],
    messages: list[dict[str, object]],
    run_id: str = "run_r5",
    problem_id: str = "prob_r5",
    receipt_id: str = "rcpt_r5_0",
    model_id: str = "oss:qwen3-coder",
    witness_node: str = "node-r5",
    traj_receipt_id: str | None = "rcpt_r5_0",
    trans_receipt_id: str | None = "rcpt_r5_0",
    include_traj_rid: bool = True,
    include_trans_rid: bool = True,
) -> None:
    base_sha = "9ceee97713fe8b4602481994976cd52176591d5b"
    (run_dir / "ledger" / "problems").mkdir(parents=True, exist_ok=True)
    (run_dir / "ledger" / "attempts").mkdir(parents=True, exist_ok=True)
    (run_dir / "ledger" / "receipts").mkdir(parents=True, exist_ok=True)
    (run_dir / "ledger" / "trajectories").mkdir(parents=True, exist_ok=True)
    (run_dir / "ledger" / "transcripts").mkdir(parents=True, exist_ok=True)

    (run_dir / "status.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (run_dir / "ledger" / "problems" / f"{problem_id}.json").write_text(
        json.dumps(
            {
                "problem_id": problem_id,
                "base_sha": base_sha,
                "baseline_metric": 100.0,
                "verifier": {"direction": "minimize"},
            }
        ),
        encoding="utf-8",
    )
    tid = hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
    traj_doc: dict[str, object] = {
        "problem_id": problem_id,
        "attempt_id": attempt_id,
        "trajectory_id": tid,
        "steps": [
            {("tool_name" if k == "tool" else k): v for k, v in step.items()} for step in steps
        ],
    }
    if include_traj_rid:
        traj_doc["receipt_id"] = traj_receipt_id
    (run_dir / "ledger" / "trajectories" / f"{attempt_id}.jsonl").write_text(
        json.dumps(traj_doc) + "\n", encoding="utf-8"
    )
    trans_doc: dict[str, object] = {
        "problem_id": problem_id,
        "attempt_id": attempt_id,
        "trajectory_id": tid,
        "transcript": {"messages": messages},
    }
    if include_trans_rid:
        trans_doc["receipt_id"] = trans_receipt_id
    (run_dir / "ledger" / "transcripts" / f"{tid}.json").write_text(
        json.dumps(trans_doc), encoding="utf-8"
    )
    (run_dir / "ledger" / "attempts" / f"{attempt_id}.json").write_text(
        json.dumps(
            {
                "attempt_id": attempt_id,
                "problem_id": problem_id,
                "base_sha": base_sha,
                "model": {"family": "openai-compatible", "model_name": model_id},
                "patch_diff": (
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-slow()\n+fast()\n"
                ),
                "metadata": {"run_status": "submitted", "witness_node": witness_node},
            }
        ),
        encoding="utf-8",
    )
    for idx, metric in enumerate((80.0, 81.0, 82.0)):
        rid = receipt_id if idx == 0 else f"{receipt_id}_{idx}"
        (run_dir / "ledger" / "receipts" / f"{rid}.json").write_text(
            json.dumps(
                {
                    "receipt_id": rid,
                    "attempt_id": attempt_id,
                    "problem_id": problem_id,
                    "verdict": "pass",
                    "metric_value": metric,
                    "evidence_level": 2,
                    "security_acceptance": True,
                    "environment_digest": "c" * 64,
                    "replayed_from_base_sha": base_sha,
                    "verified_at": f"2026-12-21T00:0{idx}:00+00:00",
                }
            ),
            encoding="utf-8",
        )


@pytest.mark.parametrize(("name", "payload"), _r5_adversarial_payloads())
def test_r5_all_credential_forms_end_to_end_all_positions(
    tmp_path: Path, name: str, payload: str
) -> None:
    """Every R5 credential form is redacted in context/metadata and dropped in targets, e2e."""
    from swarmlab.rlvr._secret_guard import detect_credential, redact_secrets

    assert detect_credential(payload) is not None, f"detector missed {name}"
    redacted = redact_secrets(payload)
    assert detect_credential(redacted) is None, f"redactor/detector disagree on {name}"

    # Determine the secret token substring that must never survive in any artifact.
    if _R5_CANARY in payload:
        must_not_leak = _R5_CANARY
    elif "AS" + "IA" in payload:
        must_not_leak = "AS" + "IAIOSFODNN7EXAMPLE"
    elif "aBcDeFgHiJkLmNoP123456" in payload:
        must_not_leak = "aBcDeFgHiJkLmNoP123456"
    else:
        must_not_leak = "0123456789abcdef0123456789abcdef"

    assert must_not_leak not in redacted, f"redact_secrets leaked {name}"

    for position in ("system", "user", "tool_result", "assistant", "tool_arg", "metadata"):
        run_dir = tmp_path / f"{name}_{position}_run"
        steps = _episode(payload if position == "tool_arg" else "ls")
        if position == "system":
            steps[0]["input_summary"] = payload + "\n\nOptimize benchmark"
        elif position == "user":
            steps[0]["input_summary"] = "Use tools.\n\n" + payload
        elif position == "tool_result":
            steps[2]["output_summary"] = payload
        elif position == "assistant":
            act = json.loads(str(steps[1]["output_summary"]))
            act["content"] = payload
            steps[1]["output_summary"] = json.dumps(act)

        msgs = _messages(steps)
        if position == "system":
            msgs[0]["content"] = payload
            msgs[1]["content"] = "Optimize benchmark"
        elif position == "user":
            msgs[1]["content"] = payload
        elif position == "assistant":
            msgs[2]["content"] = payload

        meta_kwargs: dict[str, Any] = {}
        if position == "metadata":
            meta_kwargs["run_id"] = payload
            meta_kwargs["model_id"] = payload
            meta_kwargs["witness_node"] = payload

        _make_r5_e2e_run(
            run_dir,
            attempt_id=f"att_{name}_{position}",
            steps=steps,
            messages=msgs,
            **meta_kwargs,
        )
        harvest_out = tmp_path / f"{name}_{position}_harvest.jsonl"
        harvest_to_jsonl([run_dir], harvest_out, HarvestConfig(min_replicates=3))
        assert must_not_leak not in harvest_out.read_text(encoding="utf-8"), (
            f"leaked into harvest.jsonl for {name} @ {position}"
        )

        out_dir = tmp_path / f"{name}_{position}_corpus"
        rep = build_corpus(harvest_out, out_dir, BridgeConfig(val_ratio=0.0, min_replicates=3))
        for fname in (
            "sft_train.jsonl",
            "sft_val.jsonl",
            "dpo_train.jsonl",
            "dpo_val.jsonl",
            "rlvr_tasks.jsonl",
            "manifest.json",
        ):
            blob = (out_dir / fname).read_text(encoding="utf-8")
            assert must_not_leak not in blob, f"leaked into {fname} for {name} @ {position}"

        if position in ("assistant", "tool_arg"):
            assert rep.sft_train_count == 0, f"target secret should drop episode: {name}@{position}"
            assert rep.chat_drops_by_reason.get("redacted_target", 0) == 1
        elif position in ("system", "user", "tool_result"):
            assert rep.sft_train_count == 1, (
                f"context secret should redact whole field: {name}@{position}"
            )
            row = _read_jsonl(out_dir / "sft_train.jsonl")[0]
            emitted_msgs = cast(list[dict[str, object]], row["messages"])
            if position == "system":
                assert emitted_msgs[0]["content"] == "[REDACTED]"
            elif position == "user":
                assert emitted_msgs[1]["content"] == "[REDACTED]"
            elif position == "tool_result":
                assert emitted_msgs[3]["content"] == "[REDACTED]"


def test_r5_ordinary_word_and_code_negatives_preserved(tmp_path: Path) -> None:
    """Ordinary words with sk-, Rust PASSWD OnceLock, and benign code never trigger false positives."""
    from swarmlab.rlvr._secret_guard import detect_credential, redact_secrets

    benign_lines = [
        "disk-throughput-bench.py",
        "task-decomposition",
        "risk-adjusted-notes.md",
        "static PASSWD: OnceLock<String> = OnceLock::new();",
        "self.token = token",
        "self.token = self.slot, self.span, self.pos",
        'eos_token = "<|endoftext|>"',
        "pad_token = tokenizer.pad_token",
        "next_token = logits.argmax(-1)",
        "pwd = os.getcwd()",
        "OLD_PWD=$(pwd)",
        "def decode(token: int = 0) -> str:",
        "def f(token: Optional[str] = None):",
        "is_secret = False",
        "is_secret: bool = False",
        "let token = iter.next();",
        "token := lexer.Next()",
        "const token: Token = parse();",
        '{"eos_token": "<|im_end|>"}',
        '{"b": "1092", "s": [896, 1], "secret": false, "pow": 1}',
        '--remap-path-prefix "$PWD=." --remap-path-prefix "$root=/rustc"',
    ]
    for sample in benign_lines:
        assert detect_credential(sample) is None, f"false positive detection on {sample!r}"
        assert redact_secrets(sample) == sample, f"false positive redaction on {sample!r}"

    # End-to-end: all benign snippets survive intact inside assistant args and tool output.
    joined = "\n".join(benign_lines)
    steps = _episode(joined)
    steps[2]["output_summary"] = joined
    run_dir = tmp_path / "benign_run"
    _make_r5_e2e_run(run_dir, attempt_id="att_benign", steps=steps, messages=_messages(steps))
    harvest_out = tmp_path / "benign.jsonl"
    harvest_to_jsonl([run_dir], harvest_out)
    out_dir = tmp_path / "benign_corpus"
    rep = build_corpus(harvest_out, out_dir, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 1
    row = _read_jsonl(out_dir / "sft_train.jsonl")[0]
    msgs = cast(list[dict[str, object]], row["messages"])
    assert msgs[3]["content"] == joined


def test_r5_blocker7_truncated_tool_arg_leaves_and_system_rejected(tmp_path: Path) -> None:
    """Truncated argument leaves (`... [TRUNCATED]`) and clipped system prompts never enter SFT."""
    # Case 1: write_file argument leaf ending in "... [TRUNCATED]"
    steps_write = _episode("ls")
    write_args = {"path": "src/a.py", "content": "def f():\n    return 1... [TRUNCATED]"}
    steps_write[1]["output_summary"] = json.dumps(
        {"content": "Writing file", "tool_calls": [{"name": "write_file", "arguments": write_args}]}
    )
    steps_write[2].update(
        tool="write_file", input_summary=json.dumps(write_args), output_summary="ok"
    )

    # Case 2: bash argument leaf ending in "... [TRUNCATED]"
    steps_bash = _episode("echo hi... [TRUNCATED]")

    # Case 3: system prompt ending in "... [TRUNCATED]" before "\n\n" + task
    steps_sys = _episode("ls")
    steps_sys[0]["input_summary"] = "Use tools... [TRUNCATED]\n\nOptimize benchmark"

    rows = [
        _make_trace_dict(attempt_id="trunc_write", tool_trace=steps_write),
        _make_trace_dict(attempt_id="trunc_bash", tool_trace=steps_bash),
        _make_trace_dict(attempt_id="trunc_sys", tool_trace=steps_sys),
    ]
    source = tmp_path / "trunc_leaves.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "trunc_out"
    rep = build_corpus(source, out, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 0
    assert rep.chat_drops_by_reason == {"invalid_or_incomplete": 3}
    assert not (out / "sft_train.jsonl").read_bytes()


@pytest.mark.parametrize(
    ("case", "traj_rid", "trans_rid", "inc_traj", "inc_trans"),
    [
        ("traj_only", "rcpt_r5_0", None, True, False),
        ("trans_forged_only", None, "rcpt_FORGED_999", False, True),
        (
            "both_forged_not_in_ledger",
            "rcpt_FORGED_NOT_IN_LEDGER",
            "rcpt_FORGED_NOT_IN_LEDGER",
            True,
            True,
        ),
    ],
)
def test_r5_blocker8_forged_or_mismatched_receipt_id_rejected(
    tmp_path: Path,
    case: str,
    traj_rid: str | None,
    trans_rid: str | None,
    inc_traj: bool,
    inc_trans: bool,
) -> None:
    """Forged or asymmetric receipt_id on trajectory/transcript fails closed as transcript_mismatch."""
    run_dir = tmp_path / f"run_{case}"
    steps = _episode("ls")
    _make_r5_e2e_run(
        run_dir,
        attempt_id=f"att_{case}",
        steps=steps,
        messages=_messages(steps),
        traj_receipt_id=traj_rid,
        trans_receipt_id=trans_rid,
        include_traj_rid=inc_traj,
        include_trans_rid=inc_trans,
    )
    harvest_out = tmp_path / f"{case}.jsonl"
    hrep = harvest_to_jsonl([run_dir], harvest_out)
    assert hrep.unverified_transcripts == 1
    out = tmp_path / f"out_{case}"
    brep = build_corpus(harvest_out, out, BridgeConfig(val_ratio=0.0))
    assert brep.sft_train_count == 0
    assert brep.chat_drops_by_reason == {"transcript_mismatch": 1}


def test_r5_row_level_drop_continues_build_and_records_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A suspicious serialized row is dropped with record_id+reason in manifest while clean rows publish."""
    from swarmlab.rlvr import corpus_bridge as b

    good_rec = _make_trace_dict(attempt_id="att_clean_row", receipt_id="rcpt_clean_row")
    bad_rec = _make_trace_dict(attempt_id="att_bad_row", receipt_id="rcpt_bad_row")
    bad_rid = str(bad_rec["record_id"])
    source = tmp_path / "mixed.jsonl"
    source.write_text(json.dumps(good_rec) + "\n" + json.dumps(bad_rec) + "\n", encoding="utf-8")

    # Simulate an unsafe value slipping into one serialized SFT row only.
    real_check = b._check_serialized_row

    def injected_check(row: dict[str, object], extras: tuple[str, ...]) -> str | None:
        meta = row.get("metadata")
        if isinstance(meta, dict) and cast(dict[str, object], meta).get("record_id") == bad_rid:
            return "key_value_leak"
        return real_check(row, extras)

    monkeypatch.setattr(b, "_check_serialized_row", injected_check)
    out = tmp_path / "row_drop_out"
    rep = build_corpus(source, out, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 1
    assert rep.dropped_unsafe_rows == 1
    assert rep.unsafe_row_drops_by_reason == {"key_value_leak": 1}

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["dropped_unsafe_rows"] == 1
    assert manifest["dropped_unsafe_rows"] == [
        {
            "artifact": "sft_train.jsonl",
            "record_id": bad_rid,
            "reason": "key_value_leak",
        }
    ]
    published = _read_jsonl(out / "sft_train.jsonl")
    assert len(published) == 1
    assert cast(dict[str, object], published[0]["metadata"])["attempt_id"] == "att_clean_row"


def test_r5_secrets_file_cli_and_no_logging_in_manifest(tmp_path: Path) -> None:
    """Known live secret values passed via --secrets-file are redacted/dropped and never logged."""
    live_secret_a = "synthetic-live-pool-key-alpha-99812"
    live_secret_b = "synthetic-live-pool-key-beta-77451"
    sec_file = tmp_path / "live_secrets.txt"
    sec_file.write_text(f"{live_secret_a}\n\n{live_secret_b}\n", encoding="utf-8")

    # Episode 1: secret in tool_result (context -> redacted whole field, episode kept)
    run_ctx = tmp_path / "run_ctx"
    steps_ctx = _episode("ls")
    steps_ctx[2]["output_summary"] = f"loaded {live_secret_a} from env"
    _make_r5_e2e_run(
        run_ctx, attempt_id="att_ctx_sf", steps=steps_ctx, messages=_messages(steps_ctx)
    )

    # Episode 2: secret in assistant arg (target -> episode dropped)
    run_tgt = tmp_path / "run_tgt"
    steps_tgt = _episode(f"echo {live_secret_b}")
    _make_r5_e2e_run(
        run_tgt, attempt_id="att_tgt_sf", steps=steps_tgt, messages=_messages(steps_tgt)
    )

    harvest_out = tmp_path / "sf_harvest.jsonl"
    from swarmlab.rlvr.trace_harvester import main as harvester_main

    assert (
        harvester_main(
            [
                "--run-dir",
                str(run_ctx),
                "--run-dir",
                str(run_tgt),
                "--out",
                str(harvest_out),
                "--secrets-file",
                str(sec_file),
            ]
        )
        == 0
    )
    h_blob = harvest_out.read_text(encoding="utf-8")
    assert live_secret_a not in h_blob and live_secret_b not in h_blob

    out_dir = tmp_path / "sf_corpus"
    assert (
        corpus_bridge_main(
            [
                "--in",
                str(harvest_out),
                "--out-dir",
                str(out_dir),
                "--val-ratio",
                "0",
                "--secrets-file",
                str(sec_file),
            ]
        )
        == 0
    )
    for fname in ("sft_train.jsonl", "sft_val.jsonl", "rlvr_tasks.jsonl", "manifest.json"):
        blob = (out_dir / fname).read_text(encoding="utf-8")
        assert live_secret_a not in blob
        assert live_secret_b not in blob
        assert str(sec_file) not in blob
        assert "live_secrets.txt" not in blob

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["extra_secrets_files_count"] == 1
    assert manifest["counts"]["splits"]["sft_train"] == 1
    assert manifest["counts"]["chat_drops_by_reason"].get("redacted_target") == 1


def test_r5_strict_errors_do_not_echo_secrets_and_manifest_veto_atomic(tmp_path: Path) -> None:
    """Strict-mode errors never echo raw secret values, and symlinked secrets file fails closed."""
    fake_ant = "sk" + "-ant-api03-strict-error-canary-123456"
    bad = _make_trace_dict()
    bad["direction"] = fake_ant
    src = tmp_path / "strict_bad.jsonl"
    src.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        build_corpus(src, tmp_path / "strict_out", BridgeConfig(strict=True))
    assert fake_ant not in str(exc_info.value)

    # Duplicate key error also never echoes secret key name.
    dup_src = tmp_path / "dup_bad.jsonl"
    dup_src.write_text(f'{{"{fake_ant}": 1, "{fake_ant}": 2}}\n', encoding="utf-8")
    with pytest.raises(ValueError) as dup_exc:
        build_corpus(dup_src, tmp_path / "dup_out", BridgeConfig(strict=True))
    assert fake_ant not in str(dup_exc.value)


def _add_r6_attempt(
    run_dir: Path,
    *,
    attempt_id: str,
    steps: list[dict[str, object]],
    messages: list[dict[str, object]],
    problem_id: str = "prob_r6",
    verdict: str = "pass",
    metric: float = 80.0,
    model_id: str = "oss:qwen3-coder",
    witness_node: str = "node-r6",
    patch_diff: str | None = None,
) -> None:
    base_sha = "9ceee97713fe8b4602481994976cd52176591d5b"
    for sub in ("problems", "attempts", "receipts", "trajectories", "transcripts"):
        (run_dir / "ledger" / sub).mkdir(parents=True, exist_ok=True)
    if not (run_dir / "status.json").exists():
        (run_dir / "status.json").write_text(json.dumps({"run_id": "run_r6"}), encoding="utf-8")
    prob_path = run_dir / "ledger" / "problems" / f"{problem_id}.json"
    if not prob_path.exists():
        prob_path.write_text(
            json.dumps(
                {
                    "problem_id": problem_id,
                    "base_sha": base_sha,
                    "baseline_metric": 100.0,
                    "verifier": {"direction": "minimize"},
                }
            ),
            encoding="utf-8",
        )
    tid = hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
    receipt_id = f"rcpt_{attempt_id}_0"
    traj_doc: dict[str, object] = {
        "problem_id": problem_id,
        "attempt_id": attempt_id,
        "trajectory_id": tid,
        "receipt_id": receipt_id,
        "steps": [
            {("tool_name" if k == "tool" else k): v for k, v in step.items()} for step in steps
        ],
    }
    (run_dir / "ledger" / "trajectories" / f"{attempt_id}.jsonl").write_text(
        json.dumps(traj_doc) + "\n", encoding="utf-8"
    )
    trans_doc: dict[str, object] = {
        "problem_id": problem_id,
        "attempt_id": attempt_id,
        "trajectory_id": tid,
        "receipt_id": receipt_id,
        "transcript": {"messages": messages},
    }
    (run_dir / "ledger" / "transcripts" / f"{tid}.json").write_text(
        json.dumps(trans_doc), encoding="utf-8"
    )
    diff = (
        patch_diff
        if patch_diff is not None
        else (
            "diff --git a/app.py b/app.py\n"
            f"--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-slow_{attempt_id}()\n+fast_{attempt_id}()\n"
        )
    )
    (run_dir / "ledger" / "attempts" / f"{attempt_id}.json").write_text(
        json.dumps(
            {
                "attempt_id": attempt_id,
                "problem_id": problem_id,
                "base_sha": base_sha,
                "model": {"family": "openai-compatible", "model_name": model_id},
                "patch_diff": diff,
                "metadata": {"run_status": "submitted", "witness_node": witness_node},
            }
        ),
        encoding="utf-8",
    )
    for idx in range(3):
        rid = receipt_id if idx == 0 else f"rcpt_{attempt_id}_{idx}"
        (run_dir / "ledger" / "receipts" / f"{rid}.json").write_text(
            json.dumps(
                {
                    "receipt_id": rid,
                    "attempt_id": attempt_id,
                    "problem_id": problem_id,
                    "verdict": verdict,
                    "metric_value": metric + idx * 0.1,
                    "evidence_level": 2,
                    "security_acceptance": True,
                    "environment_digest": "c" * 64,
                    "replayed_from_base_sha": base_sha,
                    "verified_at": f"2026-12-21T00:0{idx}:00+00:00",
                }
            ),
            encoding="utf-8",
        )


def _r6_generated_variants(canary: str) -> list[tuple[str, str]]:
    """Generate matrix of key styles, assignment syntaxes, value shapes, headers, URLs, and CLI flags."""
    variants: list[tuple[str, str]] = []
    # 1. Key-style x syntax x value-shape matrix (Blockers 1, 4, 5).
    keys = (
        "accessToken",
        "clientSecret",
        "refreshToken",
        "awsAccessKeyId",
        "apiKeyProd",
        "dbPasswordProd",
        "dbPass",
        "TOKEN_PROD",
        "TOKEN_V2",
        "SECRET_PROD",
        "SECRET_V2",
        "PWD_PROD",
        "TOKEN_VALUE",
        "SECRET_HEX",
        "API_KEYS",
        "PASSWORDS",
        "AUTH_TOKENS",
        "CLIENT_SECRETS",
        "PRIVATE_KEYS",
        "DB_PASS",
        "REDIS_PASS",
        "SMTP_PASS",
        "DB_PASS_PROD",
    )
    syntaxes: tuple[tuple[str, Callable[[str, str], str]], ...] = (
        ("eq_quoted", lambda k, v: f'{k} = "{v}"'),
        ("eq_bare", lambda k, v: f"{k}={v}"),
        ("json_pair", lambda k, v: f'{{"{k}": "{v}"}}'),
        ("subscript", lambda k, v: f'os.environ["{k}"] = "{v}"'),
        ("list_val", lambda k, v: f'{k} = ["{v}"]'),
        ("ml_call", lambda k, v: f'{k} = Secret(\n    "{v}"\n)'),
        ("ml_yaml", lambda k, v: f"{k}: first_part\n  {v}"),
        ("cli_long_eq", lambda k, v: f"tool --{k}={v}"),
        ("cli_long_sp", lambda k, v: f"tool --{k} {v}"),
        ("cli_single", lambda k, v: f"gotool -{k}={v}"),
    )
    for idx, key in enumerate(keys):
        # Cycle across all syntaxes and also hit every syntax at least twice.
        for s_off in (0, 3, 7):
            s_name, builder = syntaxes[(idx + s_off) % len(syntaxes)]
            variants.append((f"k_{key}_{s_name}", builder(key, canary)))

    # 2. Blocker 2: code & type-annotation exemption bypasses.
    variants.extend(
        [
            ("b2_dotted_caps", f"secret = v1.prod.{canary}"),
            ("b2_dotted_alnum", "token = live.q7z9m2.p4w8v3"),
            ("b2_paren_bang", f"pwd = Pass(2026)!{canary}"),
            ("b2_bracket_bang", f"secret = MyPass[2026]!{canary}"),
            ("b2_comment_tail", f"token = iter.next() # {canary}"),
            ("b2_type_union", f"api_key: str | {canary}"),
            ("b2_type_ctor", f"api_key: Secret = Secret({canary})"),
            ("b2_type_generic", f"api_key: Option<{canary}>"),
            ("b2_type_return", f"api_key: str -> {canary}"),
            ("b2_type_let", f"api_key: str; let x = {canary}"),
            ("b2_eq_canary", f"token == {canary}"),
        ]
    )

    # 3. Blocker 4 + Opus Blocker: multiline expressions, auth headers, URL edge cases.
    variants.extend(
        [
            ("b4_heredoc", f"API_KEY=$(cat <<EOF\n{canary}\nEOF\n)"),
            ("b4_getenv_ml", f'api_key = os.getenv(\n    "K", "{canary}"\n)'),
            ("b4_go_struct", f'api_key := KeyStruct{{\n    Val: "{canary}",\n}}'),
            ("b4_concat_tq", f'api_key = prefix + """\n{canary}\n"""'),
            ("b4_auth_digest", f'Authorization: Digest username="admin", response="{canary}"'),
            (
                "b4_auth_aws4",
                f"Authorization: AWS4-HMAC-SHA256 SignedHeaders=host, Signature={canary}",
            ),
            (
                "b4_auth_oauth",
                f'Authorization: OAuth oauth_consumer_key="k", oauth_signature="{canary}"',
            ),
            ("b4_url_at_pw", f"postgres://admin:P@ss_{canary}@10.0.0.1:5432/db"),
            ("b4_url_over256", f"https://{'a' * 260}:{canary}@10.0.0.1:5432/db"),
            ("opus_bearer_nl", f"Bearer\n{canary}abcdefgh"),
            ("opus_auth_bearer_nl_indent", f"Authorization: Bearer\n  {canary}abcdefgh"),
            ("opus_auth_bearer_nl_bare", f"Authorization: Bearer\n{canary}abcdefgh"),
        ]
    )

    # 4. Blocker 5 + Neon notes: subscript headers, CLI short flags, extra provider prefixes.
    variants.extend(
        [
            ("b5_hdr_auth", f'headers["Authorization"] = "Custom {canary}"'),
            ("b5_hdr_xapi", f'headers["X-Api-Key"] = "{canary}"'),
            ("b5_flag_uscore", f"tool --api_key={canary}"),
            ("b5_flag_suffix", f"tool --api-key-prod={canary}"),
            ("b5_flag_go_sp", f"gotool -token {canary}"),
            (
                "b5_curl_long_flags",
                "curl " + ("-H 'X-Pad: val' " * 20) + f"-uadmin:{canary} https://example.invalid",
            ),
            ("b5_redis_a", f"redis-cli -a {canary}"),
            ("b5_mysql_p", f"mysql -u root -p{canary}"),
            ("b5_sshpass_p", f"sshpass -p {canary} ssh host"),
            ("prov_stripe", "sk" + "_live_1234567890abcdef" + canary.replace("_", "")),
            ("prov_pypi", "pypi-AgEIcHlwaS5vcmc_" + canary),
            ("prov_jwt_pad", f"eyJhbGciOiJIUzI1NiJ9.{canary}.sig123456=="),
        ]
    )
    return variants


def test_r6_generated_variants_e2e_all_positions_and_dpo(tmp_path: Path) -> None:
    """Every R6 generated variant never leaks across system/user/tool/assistant/args/meta/patch/DPO."""
    from swarmlab.rlvr._secret_guard import detect_credential, redact_secrets

    canary = "R6_CANARY_98231"
    variants = _r6_generated_variants(canary)

    # Fast in-process unit invariant check across the full generated matrix.
    for name, payload in variants:
        assert detect_credential(payload) is not None, f"detector missed {name}: {payload!r}"
        red = redact_secrets(payload)
        assert detect_credential(red) is None, f"parity failed for {name}: {red!r}"
        must_hide = "q7z9m2" if "q7z9m2" in payload else canary
        assert must_hide not in red, f"redact_secrets leaked {name}: {red!r}"

    # Batch ALL variants into ONE shared run_dir covering all 8 positions (fast single harvest+bridge).
    run_dir = tmp_path / "r6_shared_run"
    positions = ("system", "user", "tool_obs", "assistant", "tool_arg", "metadata", "patch_diff")
    expected_sft_surviving = 0
    expected_target_drops = 0

    # Add a clean positive + weaker positive/negative for DPO pairing with shared context.
    dpo_task = "Optimize DPO target"
    dpo_win_steps = _episode("pytest -q dpo_clean_win", task=dpo_task)
    dpo_win_msgs = _messages(dpo_win_steps)
    dpo_win_msgs[1]["content"] = dpo_task
    _add_r6_attempt(
        run_dir,
        attempt_id="att_r6_dpo_win",
        problem_id="prob_r6_dpo",
        steps=dpo_win_steps,
        messages=dpo_win_msgs,
        verdict="pass",
        metric=70.0,
    )
    expected_sft_surviving += 1

    # DPO rejected candidate carrying R6 camelCase + Authorization Bearer\n secrets in assistant/tool_arg.
    dpo_bad_steps = _episode(f"curl -H 'Authorization: Bearer\n  {canary}'", task=dpo_task)
    dpo_bad_steps[1]["output_summary"] = json.dumps(
        {
            "content": f'const accessToken = "{canary}";',
            "tool_calls": [
                {
                    "name": "bash",
                    "arguments": {"cmd": f"curl -H 'Authorization: Bearer\n  {canary}'"},
                }
            ],
        }
    )
    dpo_bad_msgs = _messages(dpo_bad_steps)
    dpo_bad_msgs[1]["content"] = dpo_task
    dpo_bad_msgs[2]["content"] = f'const accessToken = "{canary}";'
    _add_r6_attempt(
        run_dir,
        attempt_id="att_r6_dpo_bad_rej",
        problem_id="prob_r6_dpo",
        steps=dpo_bad_steps,
        messages=dpo_bad_msgs,
        verdict="pass",
        metric=99.5,
    )
    expected_target_drops += 1

    # Also test Opus's exact "Authorization: Bearer\n  <token>" in BOTH tool_obs and tool_arg explicitly.
    opus_auth_nl = f"Authorization: Bearer\n  {canary}abcdefgh"
    explicit_pairs: list[tuple[str, str, str]] = [
        ("opus_auth_tool_obs", "tool_obs", opus_auth_nl),
        ("opus_auth_tool_arg", "tool_arg", opus_auth_nl),
        ("opus_bearer_tool_obs", "tool_obs", f"Bearer\n{canary}abcdefgh"),
        ("opus_bearer_tool_arg", "tool_arg", f"Bearer\n{canary}abcdefgh"),
    ]
    for idx, (name, payload) in enumerate(variants):
        pos = positions[idx % len(positions)]
        explicit_pairs.append((name, pos, payload))

    for idx, (_name, pos, payload) in enumerate(explicit_pairs):
        aid = f"att_r6_{idx:03d}"
        if pos == "system":
            steps = _episode(f"pytest -q {aid}", task="Clean user prompt")
            steps[0]["input_summary"] = f"Use tools.\n{payload}\n\nClean user prompt"
            msgs = _messages(steps)
            msgs[0]["content"] = f"Use tools.\n{payload}"
            msgs[1]["content"] = "Clean user prompt"
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_sft_surviving += 1
        elif pos == "user":
            steps = _episode(f"pytest -q {aid}", task=f"Fix issue:\n{payload}")
            msgs = _messages(steps)
            msgs[1]["content"] = f"Fix issue:\n{payload}"
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_sft_surviving += 1
        elif pos == "tool_obs":
            steps = _episode(f"pytest -q {aid}")
            steps[2]["output_summary"] = f"log line:\n{payload}\ndone"
            msgs = _messages(steps)
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_sft_surviving += 1
        elif pos == "assistant":
            steps = _episode(f"pytest -q {aid}")
            steps[1]["output_summary"] = json.dumps(
                {
                    "content": f"Checked:\n{payload}",
                    "tool_calls": [{"name": "bash", "arguments": {"cmd": f"pytest -q {aid}"}}],
                }
            )
            msgs = _messages(steps)
            msgs[2]["content"] = f"Checked:\n{payload}"
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_target_drops += 1
        elif pos == "tool_arg":
            steps = _episode(payload)
            msgs = _messages(steps)
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_target_drops += 1
        elif pos == "metadata":
            steps = _episode(f"pytest -q {aid}")
            msgs = _messages(steps)
            _add_r6_attempt(
                run_dir,
                attempt_id=aid,
                steps=steps,
                messages=msgs,
                witness_node=f"node-{payload}",
                model_id=f"model-{payload}",
            )
            expected_sft_surviving += 1
        elif pos == "patch_diff":
            steps = _episode(f"pytest -q {aid}")
            msgs = _messages(steps)
            patch = (
                "diff --git a/cfg.py b/cfg.py\n--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-x=1\n"
                + "\n".join("+" + ln for ln in payload.splitlines())
                + "\n"
            )
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs, patch_diff=patch)
            expected_sft_surviving += 1

    harvest_out = tmp_path / "r6_harvest.jsonl"
    harvested = harvest_to_jsonl([run_dir], harvest_out, HarvestConfig(include_negatives=True))
    corpus_dir = tmp_path / "r6_corpus"
    rep = build_corpus(harvest_out, corpus_dir, BridgeConfig(val_ratio=0.0, include_dpo=True))

    # Zero leaks across harvest.jsonl, all 5 output JSONLs, and manifest.json!
    for check_path in (
        harvest_out,
        corpus_dir / "sft_train.jsonl",
        corpus_dir / "sft_val.jsonl",
        corpus_dir / "dpo_train.jsonl",
        corpus_dir / "dpo_val.jsonl",
        corpus_dir / "rlvr_tasks.jsonl",
        corpus_dir / "manifest.json",
    ):
        blob = check_path.read_text(encoding="utf-8")
        assert canary not in blob, f"LEAK of {canary} in {check_path.name}"
        assert "q7z9m2" not in blob, f"LEAK of q7z9m2 in {check_path.name}"

    assert rep.dropped_unsafe_rows == 0
    assert rep.chat_drops_by_reason.get("redacted_target") == expected_target_drops
    # Two metadata probes name model-api_key, classified as closed by open_weight.
    assert harvested.quarantined == 2
    expected_sft_surviving -= harvested.quarantined
    assert rep.sft_train_count >= expected_sft_surviving - len(explicit_pairs) // 7


def test_r6_blocker3_prompt_blankline_split_verified_and_unverified(tmp_path: Path) -> None:
    """Blocker 3: blank line inside PGP/multiline secret in system never leaks body into user."""
    canary = "PGP_BODY_CANARY_66219"
    pgp_sys = (
        "Tools: write_file, finish.\n"
        "-----BEGIN "
        + "PGP PRIVATE KEY BLOCK-----\n"
        + "Version: GnuPG v2\n\n"
        + f"lQOYBF_{canary}_BODY"
    )
    tq_sys = f'Tools: bash, finish.\napi_key = """\n\n{canary}\n"""'
    yaml_sys = f"Tools: bash, finish.\napi_key: |\n\n  {canary}"
    user_task = "Optimize app.py cleanly"

    run_dir = tmp_path / "r6_b3_run"
    for idx, sys_text in enumerate((pgp_sys, tq_sys, yaml_sys)):
        steps = _episode(f"pytest -q b3_{idx}", task=user_task)
        steps[0]["input_summary"] = sys_text + "\n\n" + user_task
        msgs = _messages(steps)
        msgs[0]["content"] = sys_text
        msgs[1]["content"] = user_task
        _add_r6_attempt(
            run_dir,
            attempt_id=f"att_b3_{idx}",
            problem_id="prob_b3",
            steps=steps,
            messages=msgs,
            metric=75.0 + idx,
        )

    # Add a weaker passing DPO candidate sharing the same PGP system prompt.
    neg_steps = _episode("pytest -q b3_neg", task=user_task)
    neg_steps[0]["input_summary"] = pgp_sys + "\n\n" + user_task
    neg_msgs = _messages(neg_steps)
    neg_msgs[0]["content"] = pgp_sys
    neg_msgs[1]["content"] = user_task
    _add_r6_attempt(
        run_dir,
        attempt_id="att_b3_neg",
        problem_id="prob_b3",
        steps=neg_steps,
        messages=neg_msgs,
        verdict="pass",
        metric=99.5,
    )

    harvest_out = tmp_path / "b3_harvest.jsonl"
    harvest_to_jsonl([run_dir], harvest_out, HarvestConfig(include_negatives=True))
    corpus_dir = tmp_path / "b3_corpus"
    rep = build_corpus(harvest_out, corpus_dir, BridgeConfig(val_ratio=0.0, include_dpo=True))
    assert rep.sft_train_count == 3
    assert rep.dpo_train_count >= 1

    for check_path in (
        harvest_out,
        corpus_dir / "sft_train.jsonl",
        corpus_dir / "dpo_train.jsonl",
        corpus_dir / "rlvr_tasks.jsonl",
        corpus_dir / "manifest.json",
    ):
        assert canary not in check_path.read_text(encoding="utf-8")

    # Unterminated PGP and multiline secrets in system fail closed on BOTH system and user
    # so a forged or mid-block prompt_split_index can never leak body lines into user.
    for row in _read_jsonl(corpus_dir / "sft_train.jsonl"):
        msgs = cast(list[dict[str, object]], row["messages"])
        assert msgs[0] == {"role": "system", "content": "[REDACTED]"}
        assert msgs[1] == {"role": "user", "content": "[REDACTED]"}

    # Unverified legacy harvest.jsonl WITHOUT prompt_split_index fails closed on BOTH parts.
    legacy = _make_trace_dict(attempt_id="att_b3_legacy", receipt_id="rcpt_b3_legacy")
    legacy_steps = cast(list[dict[str, object]], legacy["tool_trace"])
    legacy_steps[0]["input_summary"] = pgp_sys + "\n\n" + user_task
    legacy_src = tmp_path / "legacy_b3.jsonl"
    legacy_src.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    legacy_out = tmp_path / "legacy_b3_out"
    legacy_rep = build_corpus(legacy_src, legacy_out, BridgeConfig(val_ratio=0.0))
    assert legacy_rep.sft_train_count == 1
    assert canary not in (legacy_out / "sft_train.jsonl").read_text(encoding="utf-8")
    legacy_msgs = cast(
        list[dict[str, object]], _read_jsonl(legacy_out / "sft_train.jsonl")[0]["messages"]
    )
    assert legacy_msgs[0]["content"] == "[REDACTED]"
    assert legacy_msgs[1]["content"] == "[REDACTED]"


def test_r6_blocker7_strict_errors_and_secrets_file_symlink_no_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Blocker 7: strict validation errors and --secrets-file symlink errors never echo secrets/paths."""
    canary = "STRICT_VAL_CANARY_77312"
    bad_fields = (
        ("schema_version", canary),
        ("evidence_level", canary),
        ("replicates", canary),
        ("promoted", canary),
        ("metric", canary),
        ("reward", canary),
        ("security_acceptance_meta", canary),
    )
    for field_name, val in bad_fields:
        rec = _make_trace_dict()
        if field_name == "security_acceptance_meta":
            cast(dict[str, object], rec["witness_meta"])["security_acceptance"] = val
        else:
            rec[field_name] = val
        src = tmp_path / f"strict_{field_name}.jsonl"
        src.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc_sys:
            corpus_bridge_main(
                ["--in", str(src), "--out-dir", str(tmp_path / f"out_{field_name}"), "--strict"]
            )
        captured = capsys.readouterr()
        assert exc_sys.value.code == 2
        assert canary not in captured.err, f"strict error for {field_name} leaked canary"
        assert canary not in captured.out

    # Symlinked --secrets-file via CLI must not echo the secret directory or filename.
    priv_dir = tmp_path / "secret_vault_dir_77312"
    priv_dir.mkdir()
    real_sec = priv_dir / "prod_keys.txt"
    real_sec.write_text("CANARY_FROM_FILE_77312\n", encoding="utf-8")
    sym_sec = priv_dir / "sym_prod_keys.txt"
    sym_sec.symlink_to(real_sec)
    good_src = tmp_path / "good.jsonl"
    good_src.write_text(json.dumps(_make_trace_dict()) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_sym:
        corpus_bridge_main(
            [
                "--in",
                str(good_src),
                "--out-dir",
                str(tmp_path / "out_sym"),
                "--secrets-file",
                str(sym_sec),
            ]
        )
    captured = capsys.readouterr()
    assert exc_sym.value.code == 2
    assert "secret_vault_dir_77312" not in captured.err
    assert "sym_prod_keys.txt" not in captured.err


def test_r6_ordinary_code_negatives_and_opus_cases(tmp_path: Path) -> None:
    """Ordinary code snippets (including Opus's Rust/CLI cases) survive intact end-to-end."""
    from swarmlab.rlvr._secret_guard import detect_credential, redact_secrets

    benign = [
        "token == other",
        "let token = 5;",
        "match token {\n    Token::Eof => break,\n}",
        "sort -u a:b",
        "secret: [u8; 32],",
        "def login(username: str, password: str, timeout: int = 30) -> bool:",
        "forward_pass = model(x)",
        "first_pass = True",
        "maxTokens = 1024",
        "eosToken = 2",
    ]
    for snippet in benign:
        assert detect_credential(snippet) is None, f"FP detect on {snippet!r}"
        assert redact_secrets(snippet) == snippet, f"FP redact on {snippet!r}"

    joined = "\n".join(benign)
    run_dir = tmp_path / "r6_benign_run"
    steps = _episode(joined)
    steps[2]["output_summary"] = joined
    _add_r6_attempt(run_dir, attempt_id="att_r6_benign", steps=steps, messages=_messages(steps))
    harvest_out = tmp_path / "r6_benign.jsonl"
    harvest_to_jsonl([run_dir], harvest_out)
    out_dir = tmp_path / "r6_benign_corpus"
    rep = build_corpus(harvest_out, out_dir, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 1
    row = _read_jsonl(out_dir / "sft_train.jsonl")[0]
    msgs = cast(list[dict[str, object]], row["messages"])
    assert msgs[3]["content"] == joined


def test_r6_identical_chat_content_grouped_into_same_split(tmp_path: Path) -> None:
    """Identical chat content from different attempt_ids always lands in the same train/val split."""
    # Find two attempt_ids that individually hash to opposite splits under val_ratio=0.5.
    train_aid = next(
        f"att_dup_{i}"
        for i in range(100)
        if assign_dataset_split("p", f"att_dup_{i}", val_ratio=0.5) == "train"
    )
    val_aid = next(
        f"att_dup_{i}"
        for i in range(100)
        if assign_dataset_split("p", f"att_dup_{i}", val_ratio=0.5) == "val"
    )
    # Give both attempts the EXACT same chat messages.
    shared_steps = _episode("pytest -q identical_chat")
    rec_a = _make_trace_dict(attempt_id=train_aid, receipt_id="r_a", tool_trace=shared_steps)
    rec_b = _make_trace_dict(attempt_id=val_aid, receipt_id="r_b", tool_trace=shared_steps)
    # Also add a distinct attempt in the opposite split to confirm splits still work normally.
    other_aid = next(
        f"att_uniq_{i}"
        for i in range(100)
        if assign_dataset_split("p", f"att_uniq_{i}", val_ratio=0.5)
        != assign_dataset_split("p", min(train_aid, val_aid), val_ratio=0.5)
    )
    rec_other = _make_trace_dict(
        attempt_id=other_aid,
        receipt_id="r_other",
        tool_trace=_episode("pytest -q unique_chat"),
    )

    src = tmp_path / "dup_chats.jsonl"
    src.write_text(
        "\n".join(json.dumps(r) for r in (rec_a, rec_b, rec_other)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "dup_chats_out"
    rep = build_corpus(src, out_dir, BridgeConfig(val_ratio=0.5))
    assert rep.sft_train_count + rep.sft_val_count == 3

    train_rows = _read_jsonl(out_dir / "sft_train.jsonl")
    val_rows = _read_jsonl(out_dir / "sft_val.jsonl")
    train_chats = {json.dumps(r["messages"], sort_keys=True) for r in train_rows}
    val_chats = {json.dumps(r["messages"], sort_keys=True) for r in val_rows}
    assert train_chats.isdisjoint(val_chats), "identical chat landed in both train and val"
    train_aids = {cast(dict[str, object], r["metadata"])["attempt_id"] for r in train_rows}
    val_aids = {cast(dict[str, object], r["metadata"])["attempt_id"] for r in val_rows}
    assert (train_aid in train_aids and val_aid in train_aids) or (
        train_aid in val_aids and val_aid in val_aids
    )


def test_r7_diff_cli_concat_keys_secrets_and_narrow_exemptions_e2e(tmp_path: Path) -> None:
    """R7 Blockers 3, 4, 5, 6, 8 + narrow token metric exemptions: unit + e2e SFT/DPO."""
    from swarmlab.rlvr._secret_guard import detect_credential, detect_in_object, redact_secrets

    canary = "CANARY_ZXQ_77419"
    long_user = "u" * 265

    leaks: list[tuple[str, str]] = [
        # Blocker 3: column-0 diff prefixes
        ("diff_pg", f"+postgres://admin:{canary}@10.0.0.1:5432/prod"),
        ("diff_redis", f"-redis://:{canary}@10.0.0.2:6379/0"),
        ("diff_pg_at", f"+postgres://admin:P@ss_{canary}@10.0.0.1:5432/db"),
        ("diff_https_long_user", f"+https://{long_user}:{canary}@10.0.0.1:5432/db"),
        ("diff_api_key_yaml", f"-api_key: {canary}"),
        ("diff_db_password_yaml", f"-db_password: {canary}"),
        ("diff_auth_digest", f'-Authorization: Digest username="admin", response="{canary}"'),
        ("diff_auth_apikey", f"-Authorization: ApiKey {canary}"),
        ("diff_api_key_eq_quoted", f'-api_key = "{canary}"'),
        # Blocker 4a: CLI regressions from ad57a54 + absolute paths
        ("cli_py_sync", f"python3 sync.py -u admin:{canary}"),
        ("cli_bash_http", f"bash -c 'http -u admin:{canary} https://api.example.com'"),
        ("cli_env_http", f"env FOO=1 http -u admin:{canary} https://api.example.com"),
        ("cli_abs_curl", f"/usr/bin/curl -uadmin:{canary} https://api.example.com"),
        ("cli_abs_mysql", f"/usr/bin/mysql -u root -p{canary}"),
        ("cli_abs_redis", f"/usr/local/bin/redis-cli -a {canary}"),
        ("cli_abs_sshpass", f"/usr/bin/sshpass -p {canary} ssh host"),
        # Blocker 4b: mixed quotes (consume full shell word)
        ("cli_mq_curl_dq", f'curl -u admin:"{canary}" https://api.example.com'),
        ("cli_mq_curl_sq", f"curl -u 'admin':'{canary}'"),
        ("cli_mq_mycli", f'mycli --password=pre"{canary}"'),
        ("cli_mq_mysql", f"mysql -u root -p\"pre\"'{canary}'"),
        # Blocker 4c: backslash-newline continuations
        ("cli_bs_curl", f"curl \\\n  -uadmin:{canary} https://api.example.com"),
        ("cli_bs_redis", f"redis-cli \\\n  -a {canary}"),
        ("cli_bs_sshpass", f"sshpass \\\n  -p {canary} ssh host"),
        ("cli_bs_mysql", f"mysql -u root \\\n  -p{canary}"),
        # Blocker 5: implicit Python string concatenation at equal indentation
        ("py_concat_dict_api", f'{{\n    "api_key": "prefix_"\n    "{canary}",\n}}'),
        ("py_concat_dict_auth", f'{{\n    "Authorization": "Bearer "\n    "{canary}",\n}}'),
        ("py_concat_unquoted", f'api_key = "prefix_"\n"{canary}"'),
        # Blocker 6: benign first-token exemptions hiding real credential names
        ("key_test_db_pass", f"TEST_DB_PASS={canary}"),
        ("key_main_db_pass", f"MAIN_DB_PASS={canary}"),
        ("key_build_registry_pass", f"BUILD_REGISTRY_PASS={canary}"),
        ("key_new_discord_token", f"NEW_DISCORD_TOKEN={canary}"),
        ("key_old_stripe_token", f"OLD_STRIPE_TOKEN={canary}"),
        ("key_new_cloudflare_token", f"NEW_CLOUDFLARE_TOKEN={canary}"),
        ("key_old_db_pwd", f"OLD_DB_PWD={canary}"),
        ("key_use_stripe_secret", f"USE_STRIPE_SECRET={canary}"),
        # Blocker 8: bare `secrets` as container or key
        ("secrets_yaml_block", f"secrets:\n  prod: {canary}"),
        ("secrets_json_obj", f'{{"secrets": {{"prod": "{canary}"}}}}'),
        ("secrets_env", f"SECRETS={canary}"),
        # Narrow follow-up must NOT exempt real credential names
        ("non_exempt_secret_bytes", f"secret_bytes = {canary}"),
        ("non_exempt_api_key_bytes", f"api_key_bytes = {canary}"),
        ("non_exempt_used_api_tokens", f"used_api_tokens = {canary}"),
    ]

    for name, payload in leaks:
        assert detect_credential(payload) is not None, f"missed detect for {name}: {payload!r}"
        redacted = redact_secrets(payload)
        assert canary not in redacted, f"leaked canary for {name}: {redacted!r}"
        assert detect_credential(redacted) is None, (
            f"post-redact detect failed for {name}: {redacted!r}"
        )
        assert redact_secrets(redacted) == redacted, (
            f"second pass unstable for {name}: {redacted!r}"
        )

    # Verify `-api_key = "CANARY"` does not redact only `=` and leave the value.
    assert redact_secrets(f'-api_key = "{canary}"') == "[REDACTED]"
    # Verify object detection on bare `secrets` containers vs safe metadata.
    assert detect_in_object({"secrets": {"prod": canary}}) is not None
    assert detect_in_object({"secrets": 0}) is None
    assert detect_in_object({"secrets": False}) is None

    # Safe metadata and narrow FlashProve token metric exemptions stay untouched.
    safe_samples = (
        '{"secrets": 0}',
        '{"secrets": false}',
        'tokens = ["a", "b"]',
        "used_tokens = 4096",
        'added_tokens = ["x"]',
        "self.own_tokens = arr",
        'facts["token_bytes"] = named[1]',
    )
    for sample in safe_samples:
        assert detect_credential(sample) is None, f"false positive on {sample!r}"
        assert redact_secrets(sample) == sample, f"false positive redaction on {sample!r}"

    # End-to-end harvest + SFT + DPO across all positions in one shared run_dir.
    run_dir = tmp_path / "r7_run"
    positions = ("system", "user", "tool_obs", "assistant", "tool_arg", "metadata", "patch_diff")
    expected_target_drops = 0

    dpo_task = "Optimize R7 benchmark"
    dpo_win_steps = _episode("pytest -q r7_dpo_win", task=dpo_task)
    dpo_win_msgs = _messages(dpo_win_steps)
    dpo_win_msgs[1]["content"] = dpo_task
    _add_r6_attempt(
        run_dir,
        attempt_id="att_r7_dpo_win",
        problem_id="prob_r7_dpo",
        steps=dpo_win_steps,
        messages=dpo_win_msgs,
        metric=70.0,
    )
    dpo_rej_payload = f'curl -u admin:"{canary}" https://api.example.com'
    dpo_rej_steps = _episode(dpo_rej_payload, task=dpo_task)
    dpo_rej_msgs = _messages(dpo_rej_steps)
    dpo_rej_msgs[1]["content"] = dpo_task
    _add_r6_attempt(
        run_dir,
        attempt_id="att_r7_dpo_rej",
        problem_id="prob_r7_dpo",
        steps=dpo_rej_steps,
        messages=dpo_rej_msgs,
        metric=95.0,
    )
    expected_target_drops += 1

    # Also add a clean weaker candidate with a secret in tool_obs so DPO pair is emitted cleanly.
    dpo_obs_steps = _episode("pytest -q r7_dpo_obs", task=dpo_task)
    dpo_obs_steps[2]["output_summary"] = (
        f"-api_key: {canary}\n+postgres://admin:{canary}@10.0.0.1/db"
    )
    dpo_obs_msgs = _messages(dpo_obs_steps)
    dpo_obs_msgs[1]["content"] = dpo_task
    _add_r6_attempt(
        run_dir,
        attempt_id="att_r7_dpo_obs",
        problem_id="prob_r7_dpo",
        steps=dpo_obs_steps,
        messages=dpo_obs_msgs,
        metric=99.5,
    )

    for idx, (_name, payload) in enumerate(leaks):
        pos = positions[idx % len(positions)]
        aid = f"att_r7_{idx:03d}"
        if pos == "system":
            steps = _episode(f"pytest -q {aid}", task="Clean task")
            steps[0]["input_summary"] = f"Use tools.\n{payload}\n\nClean task"
            msgs = _messages(steps)
            msgs[0]["content"] = f"Use tools.\n{payload}"
            msgs[1]["content"] = "Clean task"
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
        elif pos == "user":
            steps = _episode(f"pytest -q {aid}", task=f"Task:\n{payload}")
            msgs = _messages(steps)
            msgs[1]["content"] = f"Task:\n{payload}"
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
        elif pos == "tool_obs":
            steps = _episode(f"pytest -q {aid}")
            steps[2]["output_summary"] = f"out:\n{payload}\nend"
            msgs = _messages(steps)
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
        elif pos == "assistant":
            steps = _episode(f"pytest -q {aid}")
            steps[1]["output_summary"] = json.dumps(
                {
                    "content": payload,
                    "tool_calls": [{"name": "bash", "arguments": {"cmd": f"pytest -q {aid}"}}],
                }
            )
            msgs = _messages(steps)
            msgs[2]["content"] = payload
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_target_drops += 1
        elif pos == "tool_arg":
            steps = _episode(payload)
            msgs = _messages(steps)
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs)
            expected_target_drops += 1
        elif pos == "metadata":
            steps = _episode(f"pytest -q {aid}")
            msgs = _messages(steps)
            _add_r6_attempt(
                run_dir,
                attempt_id=aid,
                steps=steps,
                messages=msgs,
                witness_node=f"node {payload}",
                model_id=f"model {payload}",
            )
        elif pos == "patch_diff":
            steps = _episode(f"pytest -q {aid}")
            msgs = _messages(steps)
            patch = (
                "diff --git a/cfg.py b/cfg.py\n--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-x=1\n"
                + "\n".join(
                    ln if ln.startswith(("+", "-")) else "+" + ln for ln in payload.splitlines()
                )
                + "\n"
            )
            _add_r6_attempt(run_dir, attempt_id=aid, steps=steps, messages=msgs, patch_diff=patch)

    harvest_out = tmp_path / "r7_harvest.jsonl"
    harvest_to_jsonl([run_dir], harvest_out, HarvestConfig(include_negatives=True))
    corpus_dir = tmp_path / "r7_corpus"
    rep = build_corpus(harvest_out, corpus_dir, BridgeConfig(val_ratio=0.0, include_dpo=True))

    for check_path in (
        harvest_out,
        corpus_dir / "sft_train.jsonl",
        corpus_dir / "sft_val.jsonl",
        corpus_dir / "dpo_train.jsonl",
        corpus_dir / "dpo_val.jsonl",
        corpus_dir / "rlvr_tasks.jsonl",
        corpus_dir / "manifest.json",
    ):
        blob = check_path.read_text(encoding="utf-8")
        assert canary not in blob, f"LEAK of {canary} in {check_path.name}"

    assert rep.dropped_unsafe_rows == 0
    assert rep.dpo_train_count >= 1
    assert rep.chat_drops_by_reason.get("redacted_target") == expected_target_drops


def test_r7_prompt_split_index_trust_and_strict_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R7 Blocker 7: prompt_split_index cannot leak PGP/triple-quote bodies and validates under --strict."""
    from swarmlab.rlvr._secret_guard import split_and_redact_prompt

    canary = "SPLIT_CANARY_91827"
    pgp_prompt = (
        "Tools: bash, finish.\n"
        "-----BEGIN "
        + "PGP PRIVATE KEY BLOCK-----\n"
        + "Version: GnuPG v2\n\n"
        + f"lQOYBF_{canary}_BODY"
    )
    tq_prompt = f'Tools: bash, finish.\napi_key = """\n\n{canary}\n"""'
    dangling_prompt = f"Tools: bash, finish.\ntoken = {canary}1\napi_key:\n\n{canary}2"

    # Direct split_and_redact_prompt fails closed even with an in-range split_index pointing at `\n\n`.
    for raw in (pgp_prompt, tq_prompt, dangling_prompt):
        mid_idx = raw.index("\n\n")
        red_sys, red_user, had_sep = split_and_redact_prompt(raw, split_index=mid_idx)
        assert had_sep is True
        assert red_sys == "[REDACTED]" and red_user == "[REDACTED]"
        assert canary not in red_sys and canary not in red_user

    # Clean system + secret user preserves system tool inventory and redacts user.
    clean_sys = "Tools: bash(cmd), finish(summary)."
    secret_user = f"Use api_key={canary}"
    combined_clean_sys = clean_sys + "\n\n" + secret_user
    red_sys, red_user, had_sep = split_and_redact_prompt(
        combined_clean_sys, split_index=len(clean_sys)
    )
    assert had_sep is True and red_sys == clean_sys and red_user == "[REDACTED]"

    # End-to-end corpus_bridge: crafted mid-secret split_index with prompt_complete=False OR True
    # never publishes the body in user (both SFT and DPO).
    for complete_flag in (False, True):
        for tag, raw in (("pgp", pgp_prompt), ("tq", tq_prompt)):
            mid_idx = raw.index("\n\n")
            rec_win = _make_trace_dict(
                attempt_id=f"att_w_{tag}_{complete_flag}",
                receipt_id=f"rcpt_w_{tag}_{complete_flag}",
                metric=70.0,
                baseline_metric=100.0,
                delta_pct=30.0,
                reward=0.9,
            )
            rec_win_steps = cast(list[dict[str, object]], rec_win["tool_trace"])
            rec_win_steps[0]["input_summary"] = raw
            rec_win_steps[0]["prompt_complete"] = complete_flag
            rec_win_steps[0]["prompt_split_index"] = mid_idx

            rec_loss = _make_trace_dict(
                attempt_id=f"att_l_{tag}_{complete_flag}",
                receipt_id=f"rcpt_l_{tag}_{complete_flag}",
                split="rlvr_positive",
                metric=95.0,
                baseline_metric=100.0,
                delta_pct=5.0,
                reward=0.1,
                patch_diff="diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=3\n",
                tool_trace=_episode("pytest -q slower"),
            )
            rec_loss_steps = cast(list[dict[str, object]], rec_loss["tool_trace"])
            rec_loss_steps[0]["input_summary"] = raw
            rec_loss_steps[0]["prompt_complete"] = complete_flag
            rec_loss_steps[0]["prompt_split_index"] = mid_idx

            src = tmp_path / f"crafted_{tag}_{complete_flag}.jsonl"
            src.write_text(
                json.dumps(rec_win) + "\n" + json.dumps(rec_loss) + "\n", encoding="utf-8"
            )
            out_dir = tmp_path / f"out_{tag}_{complete_flag}"
            rep = build_corpus(src, out_dir, BridgeConfig(val_ratio=0.0, include_dpo=True))
            assert rep.sft_train_count == 1
            assert rep.dpo_train_count == 1
            for fname in (
                "sft_train.jsonl",
                "dpo_train.jsonl",
                "rlvr_tasks.jsonl",
                "manifest.json",
            ):
                assert canary not in (out_dir / fname).read_text(encoding="utf-8")
            for row in _read_jsonl(out_dir / "sft_train.jsonl"):
                msgs = cast(list[dict[str, object]], row["messages"])
                assert msgs[0]["content"] == "[REDACTED]"
                assert msgs[1]["content"] == "[REDACTED]"

    # Under --strict, present-but-invalid prompt_split_index values are rejected without leaking values.
    invalid_cases: tuple[tuple[str, object, bool], ...] = (
        ("str_canary", f"bad_{canary}", True),
        ("bool_true", True, True),
        ("none_val", None, True),
        ("negative", -1, True),
        ("out_of_range", 99_999, True),
        ("not_double_nl", 0, True),
        ("in_range_but_unverified", len("Use tools."), False),
    )
    for case_name, bad_val, complete_flag in invalid_cases:
        rec = _make_trace_dict(attempt_id=f"att_bad_{case_name}", receipt_id=f"rcpt_{case_name}")
        steps = cast(list[dict[str, object]], rec["tool_trace"])
        steps[0]["input_summary"] = "Use tools.\n\nOptimize benchmark"
        steps[0]["prompt_complete"] = complete_flag
        steps[0]["prompt_split_index"] = bad_val
        src = tmp_path / f"strict_psi_{case_name}.jsonl"
        src.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc_info:
            corpus_bridge_main(
                ["--in", str(src), "--out-dir", str(tmp_path / f"out_psi_{case_name}"), "--strict"]
            )
        captured = capsys.readouterr()
        assert exc_info.value.code == 2, f"--strict did not reject {case_name}"
        assert canary not in captured.err and canary not in captured.out

    # Legitimate harvest with prompt_complete=True + valid index, AND older harvest without the field,
    # both succeed under --strict.
    legit_new = _make_trace_dict(attempt_id="att_legit_new", receipt_id="rcpt_legit_new")
    legit_new_steps = cast(list[dict[str, object]], legit_new["tool_trace"])
    legit_new_steps[0]["input_summary"] = "Use tools.\n\nOptimize new"
    legit_new_steps[0]["prompt_complete"] = True
    legit_new_steps[0]["prompt_split_index"] = len("Use tools.")

    legit_old = _make_trace_dict(attempt_id="att_legit_old", receipt_id="rcpt_legit_old")
    legit_old_steps = cast(list[dict[str, object]], legit_old["tool_trace"])
    legit_old_steps[0]["input_summary"] = "Use tools.\n\nOptimize old"
    legit_old_steps[0].pop("prompt_split_index", None)
    legit_old_steps[0].pop("prompt_complete", None)

    legit_src = tmp_path / "legit_both.jsonl"
    legit_src.write_text(
        json.dumps(legit_new) + "\n" + json.dumps(legit_old) + "\n", encoding="utf-8"
    )
    legit_out = tmp_path / "legit_both_out"
    legit_rep = build_corpus(legit_src, legit_out, BridgeConfig(val_ratio=0.0, strict=True))
    assert legit_rep.sft_train_count == 2
    assert legit_rep.skipped_invalid == 0


def _make_open_trace(**kwargs: Any) -> dict[str, object]:
    row = _make_trace_dict(**kwargs)
    row.update(rights_class="open_weight_oss", served_model="qwen", provider_model="qwen")
    return row


def test_r8_lineage_leakage_repro_unexported_ancestors_and_rlvr_split(tmp_path: Path) -> None:
    """R8 Blocker 1a: lineage union prevents parent/child train/val leaks across SFT, DPO, RLVR."""
    # Repro of real case: parent (train) -> child (val) -> grandchild (train).
    train_aids = [
        f"att_lin_{i}"
        for i in range(60)
        if assign_dataset_split("p_lin", f"att_lin_{i}", val_ratio=0.5) == "train"
    ]
    val_aids = [
        f"att_lin_{i}"
        for i in range(60)
        if assign_dataset_split("p_lin", f"att_lin_{i}", val_ratio=0.5) == "val"
    ]
    parent_aid, grandchild_aid = train_aids[0], train_aids[1]
    child_aid = val_aids[0]

    # Separate family sharing an UNEXPORTED ancestor (`unexported_root` is not in JSONL).
    unexported_root = "att_unexported_root_000"
    sib_train_aid = train_aids[2]
    sib_val_aid = val_aids[1]

    # Distinct negative for DPO inside the parent family.
    neg_aid = val_aids[2]

    rows: list[dict[str, object]] = [
        {
            **_make_open_trace(
                problem_id="p_lin",
                attempt_id=parent_aid,
                receipt_id="r_p",
                metric=80.0,
                delta_pct=20.0,
                patch_diff="diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+1\n",
                tool_trace=_episode("pytest -q p1"),
            ),
            "parent_attempt_id": None,
            "root_attempt_id": parent_aid,
            "lineage_attempt_ids": [],
        },
        {
            **_make_open_trace(
                problem_id="p_lin",
                attempt_id=child_aid,
                receipt_id="r_c",
                metric=70.0,
                delta_pct=30.0,
                patch_diff="diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+2\n",
                tool_trace=_episode("pytest -q p2"),
            ),
            "parent_attempt_id": parent_aid,
            "root_attempt_id": parent_aid,
            "lineage_attempt_ids": [parent_aid],
        },
        {
            **_make_open_trace(
                problem_id="p_lin",
                attempt_id=grandchild_aid,
                receipt_id="r_gc",
                metric=65.0,
                delta_pct=35.0,
                patch_diff="diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+3\n",
                tool_trace=_episode("pytest -q p3"),
            ),
            "parent_attempt_id": child_aid,
            "root_attempt_id": parent_aid,
            "lineage_attempt_ids": [child_aid, parent_aid],
        },
        {
            **_make_open_trace(
                problem_id="p_lin",
                attempt_id=neg_aid,
                receipt_id="r_neg",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                delta_pct=None,
                reward=-0.5,
                patch_diff="diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+bad\n",
                tool_trace=_episode("pytest -q neg_branch"),
            ),
            "parent_attempt_id": parent_aid,
            "root_attempt_id": parent_aid,
            "lineage_attempt_ids": [parent_aid],
        },
        {
            **_make_open_trace(
                problem_id="p_sib",
                attempt_id=sib_train_aid,
                receipt_id="r_st",
                metric=75.0,
                delta_pct=25.0,
                patch_diff="diff --git a/s.py b/s.py\n@@ -1 +1 @@\n-0\n+10\n",
                tool_trace=_episode("pytest -q sib_a"),
            ),
            "parent_attempt_id": unexported_root,
            "root_attempt_id": unexported_root,
            "lineage_attempt_ids": [unexported_root],
        },
        {
            **_make_open_trace(
                problem_id="p_sib",
                attempt_id=sib_val_aid,
                receipt_id="r_sv",
                metric=74.0,
                delta_pct=26.0,
                patch_diff="diff --git a/s.py b/s.py\n@@ -1 +1 @@\n-0\n+11\n",
                tool_trace=_episode("pytest -q sib_b"),
            ),
            "parent_attempt_id": unexported_root,
            "root_attempt_id": unexported_root,
            "lineage_attempt_ids": [unexported_root],
        },
    ]

    # Add a third problem with BOTH a train family (metric 85) and a better val family (metric 50)
    # to confirm rlvr_tasks.jsonl picks best_record_id strictly from train (never leaking val).
    rlvr_train_aid = train_aids[3]
    rlvr_val_aid = val_aids[3]
    rows.extend(
        [
            {
                **_make_open_trace(
                    problem_id="p_rlvr_iso",
                    attempt_id=rlvr_train_aid,
                    receipt_id="r_rt",
                    metric=85.0,
                    delta_pct=15.0,
                    patch_diff="diff --git a/r.py b/r.py\n@@ -1 +1 @@\n-0\n+train\n",
                    tool_trace=_episode("pytest -q rt"),
                ),
                "parent_attempt_id": None,
                "root_attempt_id": rlvr_train_aid,
                "lineage_attempt_ids": [],
            },
            {
                **_make_open_trace(
                    problem_id="p_rlvr_iso",
                    attempt_id=rlvr_val_aid,
                    receipt_id="r_rv",
                    metric=50.0,
                    delta_pct=50.0,
                    patch_diff="diff --git a/r.py b/r.py\n@@ -1 +1 @@\n-0\n+val\n",
                    tool_trace=_episode("pytest -q rv"),
                ),
                "parent_attempt_id": None,
                "root_attempt_id": rlvr_val_aid,
                "lineage_attempt_ids": [],
            },
        ]
    )

    src = tmp_path / "lineage.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "lineage_out"
    rep = build_corpus(src, out_dir, BridgeConfig(val_ratio=0.5, include_dpo=True))
    assert rep.records_without_lineage == 0

    sft_train = _read_jsonl(out_dir / "sft_train.jsonl")
    sft_val = _read_jsonl(out_dir / "sft_val.jsonl")
    train_aids_out = {
        cast(str, cast(dict[str, object], r["metadata"])["attempt_id"]) for r in sft_train
    }
    val_aids_out = {
        cast(str, cast(dict[str, object], r["metadata"])["attempt_id"]) for r in sft_val
    }

    # Family 1 (parent, child, grandchild) must be 100% in ONE split.
    fam1 = {parent_aid, child_aid, grandchild_aid}
    assert fam1 <= train_aids_out or fam1 <= val_aids_out

    # Family 2 (siblings sharing unexported_root) must be 100% in ONE split.
    fam2 = {sib_train_aid, sib_val_aid}
    assert fam2 <= train_aids_out or fam2 <= val_aids_out

    # DPO pairs in fam1 stay inside the exact same split as SFT fam1.
    dpo_train = _read_jsonl(out_dir / "dpo_train.jsonl")
    dpo_val = _read_jsonl(out_dir / "dpo_val.jsonl")
    if fam1 <= train_aids_out:
        assert len(dpo_train) >= 1 and len(dpo_val) == 0
    else:
        assert len(dpo_val) >= 1 and len(dpo_train) == 0

    # RLVR task for p_rlvr_iso must select best_record_id from train (metric 85.0), NOT val (50.0).
    rlvr_by_prob = {
        cast(str, r["problem_id"]): r for r in _read_jsonl(out_dir / "rlvr_tasks.jsonl")
    }
    assert rlvr_by_prob["p_rlvr_iso"]["split"] == "train"
    assert rlvr_by_prob["p_rlvr_iso"]["best_metric"] == 85.0
    assert rlvr_by_prob["p_rlvr_iso"]["best_record_id"] == compute_record_id(rlvr_train_aid, "r_rt")


def test_r8_same_patch_different_tool_output_transitivity_order_and_legacy(tmp_path: Path) -> None:
    """R8 Blocker 1b: same normalized patch groups across differing tool output, transitive & order-independent."""
    train_aids = [
        f"att_p_{i}"
        for i in range(60)
        if assign_dataset_split("p_patch", f"att_p_{i}", val_ratio=0.5) == "train"
    ]
    val_aids = [
        f"att_p_{i}"
        for i in range(60)
        if assign_dataset_split("p_patch", f"att_p_{i}", val_ratio=0.5) == "val"
    ]
    # Transitive chain across all 3 mechanisms:
    # A (train) --lineage--> B (val) --same patch (diff elapsed/index/CRLF)--> C (train) --same chat--> D (val)
    aid_a, aid_c = train_aids[0], train_aids[1]
    aid_b, aid_d = val_aids[0], val_aids[1]

    patch_lf = (
        "diff --git a/src/mod.py b/src/mod.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/src/mod.py\n"
        "+++ b/src/mod.py\n"
        "@@ -1,2 +1,2 @@ def f():\n"
        "-return 1\n"
        "+return 2\n"
    )
    patch_crlf_diff_meta = (
        "diff --git a/src/mod.py b/src/mod.py\r\n"
        "index 9999999..aaaaaaa 100644\r\n"
        "--- a/src/mod.py\t2026-12-21 00:00:00Z\r\n"
        "+++ b/src/mod.py\t2026-12-21 00:00:03Z\r\n"
        "@@ -1,2 +1,2 @@\r\n"
        "-return 1\r\n"
        "+return 2\r\n\r\n"
    )

    steps_elapsed_0 = _episode("pytest -q run_b")
    steps_elapsed_0[2]["output_summary"] = "ok elapsed 0s"
    steps_elapsed_3 = _episode("pytest -q run_b")
    steps_elapsed_3[2]["output_summary"] = "ok elapsed 3s"

    # Notice: C and D omit lineage fields to also verify legacy records without lineage!
    rec_a: dict[str, object] = {
        **_make_open_trace(
            problem_id="p_patch",
            attempt_id=aid_a,
            receipt_id="ra",
            patch_diff="diff --git a/src/a.py b/src/a.py\n@@ -1 +1 @@\n-0\n+a\n",
            tool_trace=_episode("pytest -q run_a"),
        ),
        "parent_attempt_id": None,
        "root_attempt_id": aid_a,
        "lineage_attempt_ids": [],
    }
    rec_b: dict[str, object] = {
        **_make_open_trace(
            problem_id="p_patch",
            attempt_id=aid_b,
            receipt_id="rb",
            patch_diff=patch_lf,
            tool_trace=steps_elapsed_0,
        ),
        "parent_attempt_id": aid_a,
        "root_attempt_id": aid_a,
        "lineage_attempt_ids": [aid_a],
    }
    rec_c = _make_trace_dict(
        problem_id="p_patch",
        attempt_id=aid_c,
        receipt_id="rc",
        patch_diff=patch_crlf_diff_meta,
        tool_trace=steps_elapsed_3,
    )
    rec_d = _make_trace_dict(
        problem_id="p_patch",
        attempt_id=aid_d,
        receipt_id="rd",
        patch_diff="diff --git a/src/d.py b/src/d.py\n@@ -1 +1 @@\n-0\n+d\n",
        tool_trace=steps_elapsed_3,
    )

    orders = (
        ("fwd", [rec_a, rec_b, rec_c, rec_d]),
        ("rev", [rec_d, rec_c, rec_b, rec_a]),
        ("mix", [rec_c, rec_a, rec_d, rec_b]),
    )
    baselines: dict[str, bytes] = {}
    for label, ordered in orders:
        src = tmp_path / f"order_{label}.jsonl"
        src.write_text("\n".join(json.dumps(r) for r in ordered) + "\n", encoding="utf-8")
        out_dir = tmp_path / f"out_{label}"
        rep = build_corpus(src, out_dir, BridgeConfig(val_ratio=0.5, strict=True))
        assert rep.records_without_lineage == 2  # legacy rec_c and rec_d
        assert rep.sft_train_count + rep.sft_val_count == 4
        # All 4 transitive members must land in the EXACT same split (either 4/0 or 0/4).
        assert (rep.sft_train_count, rep.sft_val_count) in ((4, 0), (0, 4))
        for fname in ("sft_train.jsonl", "sft_val.jsonl", "rlvr_tasks.jsonl"):
            blob = (out_dir / fname).read_bytes()
            if label == "fwd":
                baselines[fname] = blob
            else:
                assert blob == baselines[fname], f"order dependence detected in {fname} ({label})"


def test_r8_empty_val_reports_no_validation_split_in_manifest_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R8 Blocker 1: never break a single family to fill val; report explicit no_validation_split."""
    # Find a root attempt_id that hashes to train under val_ratio=0.1.
    root_aid = next(
        f"att_fam_root_{i:02d}"
        for i in range(40)
        if assign_dataset_split("p_single", f"att_fam_root_{i:02d}", val_ratio=0.1) == "train"
    )
    # Give children lexicographically larger IDs so canonical split key == root_aid (hashes to train).
    rows: list[dict[str, object]] = [
        {
            **_make_open_trace(
                problem_id="p_single",
                attempt_id=root_aid,
                receipt_id="r_0",
                metric=90.0,
                delta_pct=10.0,
                patch_diff="diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-0\n+0\n",
                tool_trace=_episode("pytest -q fam_0"),
            ),
            "parent_attempt_id": None,
            "root_attempt_id": root_aid,
            "lineage_attempt_ids": [],
        }
    ]
    for idx in range(1, 5):
        aid = f"zzz_child_{idx:02d}"
        rows.append(
            {
                **_make_open_trace(
                    problem_id="p_single",
                    attempt_id=aid,
                    receipt_id=f"r_{idx}",
                    metric=85.0 - idx,
                    delta_pct=15.0 + idx,
                    patch_diff=f"diff --git a/f.py b/f.py\n@@ -1 +1 @@\n-0\n+{idx}\n",
                    tool_trace=_episode(f"pytest -q fam_{idx}"),
                ),
                "parent_attempt_id": root_aid,
                "root_attempt_id": root_aid,
                "lineage_attempt_ids": [root_aid],
            }
        )

    src = tmp_path / "single_family.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "single_family_out"

    rc = corpus_bridge_main(["--in", str(src), "--out-dir", str(out_dir), "--val-ratio", "0.1"])
    assert rc == 0
    captured = capsys.readouterr()
    cli_obj = cast(dict[str, object], json.loads(captured.out))
    assert cli_obj["sft_train_count"] == 5
    assert cli_obj["sft_val_count"] == 0
    assert cli_obj["validation_split_status"] == "no_validation_split"
    assert "no validation split" in cast(str, cli_obj["validation_split_reason"])
    assert cli_obj["split_families_train"] == 1
    assert cli_obj["split_families_val"] == 0
    assert "no validation split" in captured.err

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    vs = manifest["validation_split"]
    assert vs["status"] == "no_validation_split"
    assert "no validation split" in vs["reason"]
    assert vs["train_families"] == 1 and vs["val_families"] == 0
    assert (out_dir / "sft_val.jsonl").read_bytes() == b""


def test_r8_secret_forms_caught_and_harmless_code_preserved(tmp_path: Path) -> None:
    """R8 Items 3 & 4: catch new secret forms without over-redacting harmless code."""
    from swarmlab.rlvr._secret_guard import detect_credential, detect_in_object, redact_secrets

    canary = "SYNTH_CANARY_88421"

    # Item 3: all 7 newly covered secret forms must be detected and redacted idempotently.
    secret_cases = (
        ("curl_su", f"curl -su alice:{canary} https://api.example.com/v1"),
        ("curl_fssl_u", f"curl -fsSLu alice:{canary} https://api.example.com/v1"),
        ("curl_su_nospace", f"curl -suuser:{canary} https://api.example.com/v1"),
        ("curl_proxy_u", f"curl -sU proxy:{canary} https://api.example.com/v1"),
        ("os_getenv_default", f'k = os.getenv("API_KEY", "{canary}")'),
        ("os_getenv_kw", f'k = os.getenv("API_KEY", default="{canary}")'),
        ("os_environ_setdefault", f'os.environ.setdefault("API_KEY", "{canary}")'),
        ("dict_setdefault", f'cfg.setdefault("secret_token", "{canary}")'),
        ("tuple_pair", f'headers.append(("api_key", "{canary}"))'),
        ("list_pair", f'pair = ["api_key", "{canary}"]'),
        ("netrc_single", f"machine api.example.com login alice password {canary}"),
        ("netrc_multi", f"machine api.example.com\n  login alice\n  password {canary}"),
        ("fish_set_x", f"set -x API_KEY {canary}"),
        ("fish_set_gx", f'set -gx OPENAI_API_KEY "{canary}"'),
        ("fish_set_export", f"set --export DB_PASSWORD '{canary}'"),
        ("xml_tag", f"<api_key>{canary}</api_key>"),
        ("xml_ns_tag", f"<auth:password>{canary}</auth:password>"),
        ("xml_multiline", f"<password>\n  {canary}\n</password>"),
        ("prose_api_key", f"API key: {canary}"),
        ("prose_client_secret", f"Use this client secret: {canary}"),
        ("prose_md_bold", f"**API key**: {canary}"),
        # Literal secrets adjacent to Item 4 harmless shapes must STILL be caught!
        ("def_literal", f'def tokenize(token: str): return "{canary}"'),
        ("ctor_literal", f'let token = Token::new("{canary}");'),
        ("next_literal", f'token = next(it, "{canary}")'),
        ("env_or_literal", f'api_key = os.environ["OPENAI_API_KEY"] or "{canary}"'),
        ("env_assign_literal", f'os.environ["OPENAI_API_KEY"] = "{canary}"'),
        ("pwd_dot_canary", f"$PWD=.{canary}"),
        ("secret_true_canary", f"secret: true,{canary}"),
        ("secret_str_literal", f'{{"secret":"{canary}"}}'),
    )
    for label, payload in secret_cases:
        det = detect_credential(payload)
        assert det is not None, f"{label}: detect_credential missed {payload!r}"
        red = redact_secrets(payload)
        assert canary not in red, f"{label}: redact_secrets leaked canary -> {red!r}"
        assert detect_credential(red) is None, f"{label}: redacted text still triggers: {red!r}"
        assert redact_secrets(red) == red, f"{label}: redact_secrets not idempotent"

    assert detect_in_object({"pairs": [["api_key", canary]]}) == "mapping_key_leak"

    # Item 4: harmless code must survive intact (neither detected nor mutated).
    harmless_cases = (
        "def tokenize(token: str): return token.strip()",
        "def tokenize(token: str) -> str: return token.strip()",
        "let token = Token::new(kind, span);",
        "let token = Token::new(...)",
        "api_key = os.environ[...]",
        "let token = Token::new(TokenKind::Ident, 0);",
        "token = next(it)",
        "token = next(it, None)",
        'api_key = os.environ["OPENAI_API_KEY"]',
        "api_key = os.environ[env_name]",
        'api_key = os.getenv("OPENAI_API_KEY")',
        'api_key = os.getenv("OPENAI_API_KEY", "")',
        'api_key = os.environ.get("OPENAI_API_KEY", None)',
        "$PWD=.",
        'RUSTFLAGS="--remap-path-prefix=$PWD=." cargo test',
        "cargo test --remap-path-prefix $PWD=. --release",
        '"secret":true',
        '{"secret":true}',
        '[{"secret":true},{"a":1}]',
        '{"secret":true,"payload":"' + "a" * 300 + '"}',
        # Non-credential lookalikes for Item 3 scanners.
        "let x: Option<Token> = None;",
        "curl -oout.txt -XPUT https://example.com/item",
        'REQUIRED = ("api_key", "base_url", "model")',
        "set -euo pipefail",
        "primary key: user_id",
    )
    for snippet in harmless_cases:
        assert detect_credential(snippet) is None, f"over-redacted detect: {snippet[:80]!r}"
        assert redact_secrets(snippet) == snippet, f"over-redacted redact: {snippet[:80]!r}"

    # End-to-end check: harmless code survives intact in exported SFT, while Item 3 secret is redacted.
    safe_steps = _episode("pytest -q harmless")
    safe_steps[2]["output_summary"] = (
        "_jane@example.com_ ...jane@example.com %3Cjane@example.com%3E jane@example.com_2026\n"
        "def tokenize(token: str): return token.strip()\n"
        "let token = Token::new(kind, span);\n"
        "token = next(it)\n"
        'api_key = os.environ["OPENAI_API_KEY"]\n'
        'RUSTFLAGS="--remap-path-prefix=$PWD=." cargo test\n'
        '[{"secret":true},{"a":1}]'
    )
    secret_steps = _episode("pytest -q with_secret")
    secret_steps[2]["output_summary"] = (
        f"curl -su alice:{canary} https://api.example.com\nAPI key: {canary}"
    )
    src = tmp_path / "r8_guard_e2e.jsonl"
    src.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                _make_trace_dict(
                    attempt_id="att_r8_safe",
                    receipt_id="rcpt_r8_safe",
                    patch_diff="diff --git a/s.py b/s.py\n@@ -1 +1 @@\n-0\n+safe\n",
                    tool_trace=safe_steps,
                ),
                _make_trace_dict(
                    attempt_id="att_r8_sec",
                    receipt_id="rcpt_r8_sec",
                    patch_diff="diff --git a/s.py b/s.py\n@@ -1 +1 @@\n-0\n+sec\n",
                    tool_trace=secret_steps,
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "r8_guard_e2e_out"
    rep = build_corpus(src, out_dir, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 2
    assert rep.dropped_unsafe_rows == 0
    sft_rows = _read_jsonl(out_dir / "sft_train.jsonl")
    by_aid = {cast(str, cast(dict[str, object], r["metadata"])["attempt_id"]): r for r in sft_rows}
    safe_obs = cast(
        str, cast(list[dict[str, object]], by_aid["att_r8_safe"]["messages"])[3]["content"]
    )
    assert "jane" not in safe_obs and "@example.com" not in safe_obs
    assert "def tokenize(token: str): return token.strip()" in safe_obs
    assert 'api_key = os.environ["OPENAI_API_KEY"]' in safe_obs
    assert '[{"secret":true},{"a":1}]' in safe_obs
    sec_blob = (out_dir / "sft_train.jsonl").read_text(encoding="utf-8")
    assert canary not in sec_blob


@pytest.mark.parametrize(
    "mode",
    ["indexer", "proved", "manifest", "missing", "malformed", "excluded", "legacy", "conflict"],
)
def test_reference_bench_replay(tmp_path: Path, mode: str) -> None:
    from swarmlab.harness.reference_bench import bench_guidance

    steps = _episode("ls")
    guidance = bench_guidance(indexer=mode == "indexer", seeded=False)
    steps[0]["input_summary"] = (
        "Tools: bash(cmd), finish(summary)."
        + ("" if mode in ("manifest", "missing") else guidance)
        + "\n\nTask"
    )
    if mode == "legacy":
        steps[0]["input_summary"] = "Tools: use those provided.\n\nTask"
    if mode in ("manifest", "excluded", "conflict"):
        steps[0]["tools"] = [{"function": {"name": "bench" if mode == "manifest" else "bash"}}]
    args = {"reps": "2" if mode == "malformed" else 2}
    steps[1]["output_summary"] = json.dumps(
        {"content": None, "tool_calls": [{"name": "bench", "arguments": args}]}
    )
    steps[2].update(tool="bench", input_summary=json.dumps(args))
    row = _make_trace_dict(
        tool_trace=steps,
        model_id="tier:frontier",
        witness_meta={
            "security_acceptance": True,
            "served_model": "actual",
            "rights_class": "open_weight_oss",
        },
    )
    if mode == "legacy":
        row["tools"] = 3
    if mode == "conflict":
        row["tool_manifest"] = ["bench"]
    path = tmp_path / "in.jsonl"
    path.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out"
    report = build_corpus(path, out, BridgeConfig(val_ratio=0.0))
    if mode in ("malformed", "missing", "excluded", "conflict"):
        assert report.sft_train_count == 0
        return
    assert report.sft_train_count == 1
    meta = json.loads((out / "sft_train.jsonl").read_text())["metadata"]
    assert (meta["model_id"], meta["served_model"], meta["rights_class"]) == (
        "tier:frontier",
        "actual",
        "open_weight_oss",
    )
    assert json.loads((out / "manifest.json").read_text())["counts"]["by_model"] == {"actual": 1}


@pytest.mark.parametrize(
    "key",
    ["served_model", "provider_model", "rights_class", "provenance", "tools", "tool_manifest"],
)
def test_metadata_conflicts(tmp_path: Path, key: str) -> None:
    tools = key in ("tools", "tool_manifest")
    row = _make_trace_dict(
        witness_meta={"security_acceptance": True, key: ["bash"] if tools else "first"}
    )
    path = tmp_path / "in.jsonl"
    bad_values: list[object] = [["bench"]] if tools else ["second", 3, [], " "]
    for bad in bad_values:
        row[key] = bad
        path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match=key):
            build_corpus(path, tmp_path / "out", BridgeConfig(strict=True))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("served", ["  ", "[REDACTED]", "model-[REDACTED:credential]"])
def test_duplicate_provenance(tmp_path: Path, reverse: bool, served: str) -> None:
    first = _make_trace_dict(
        witness_meta={"security_acceptance": True, "rights_class": "open_weight_oss"}
    )
    first["rights_class"] = None
    other = _make_trace_dict()
    other.update(provider_model=" actual ", served_model=served)
    rows = [other, first] if reverse else [first, other]
    path = tmp_path / "in.jsonl"
    out = tmp_path / "out"
    path.write_text("\n".join(map(json.dumps, rows)))
    build_corpus(path, out, BridgeConfig(val_ratio=0, strict=True))
    meta = json.loads((out / "sft_train.jsonl").read_text())["metadata"]
    assert "served_model" not in meta
    assert meta["rights_class"] == "open_weight_oss"
    assert json.loads((out / "manifest.json").read_text())["counts"]["by_model"] == {"actual": 1}
    other["rights_class"] = "public"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="quarantined"):
        build_corpus(path, tmp_path / "bad", BridgeConfig(strict=True))


@pytest.mark.parametrize(
    ("note", "tamper", "reason"),
    [
        ("compare results", False, None),
        ("def f(token: str):\n    return token", False, None),
        ("class A:\n    token: str\n    count: int", False, None),
        ("token = tokens[i]\ni += 1", False, None),
        ("secret = None\nif secret is None:\n    return", False, None),
        ("h\n    f_" + "Q" * 24, False, "redacted_target"),
        ("private fi\nxture", False, "redacted_target"),
        ("git@github.com:wakesync/swarmlab.git", False, None),
        (
            "/home/" + "shad0w/projects/swarmlab/src/foo.py user@example.com 127.0.0.1:8080",
            False,
            None,
        ),
        ("sk-" + "proj-" + "B" * 48, False, "redacted_target"),
        ("Bearer " + "B" * 24, False, "redacted_target"),
        ("postgres://user:example@localhost/db", False, "redacted_target"),
        (
            "-----BEGIN " + "PRIVATE KEY-----\nfixture\n-----END PRIVATE KEY-----",
            False,
            "redacted_target",
        ),
        ("compare results", True, "transcript_mismatch"),
        ("hf_" + "Q" * 24, False, "redacted_target"),
        ("private fixture", False, "redacted_target"),
    ],
)
def test_reasoning_harvest_replay(
    tmp_path: Path, note: str, tamper: bool, reason: str | None
) -> None:
    steps = _episode("ls")
    messages = _messages(steps)
    steps[1]["reasoning_content"] = note
    messages[2]["reasoning_content"] = "changed" if tamper else note
    run = tmp_path / "run"
    _make_r5_e2e_run(run, attempt_id="att_note", steps=steps, messages=messages)
    source = tmp_path / "harvest.jsonl"
    harvest_to_jsonl([run], source, HarvestConfig(extra_secrets=("private fixture",)))
    out = tmp_path / "corpus"
    report = build_corpus(source, out, BridgeConfig(val_ratio=0))
    if reason:
        assert report.chat_drops_by_reason == {reason: 1}
        assert report.sft_train_count == 0
        if not tamper:
            assert note not in source.read_text()
    else:
        assert report.sft_train_count == 1
        chat = json.loads((out / "sft_train.jsonl").read_text())["messages"]
        assert chat[2]["reasoning_content"] == (
            "[REDACTED:home_path]/projects/swarmlab/src/foo.py "
            "[REDACTED:email] [REDACTED:private_ip]"
            if note.startswith("/home/")
            else note
        )
        assert "reasoning_content" not in chat[4]
        assert note not in (out / "rlvr_tasks.jsonl").read_text()


def test_dpo_uses_visible_decision_not_reasoning(tmp_path: Path) -> None:
    win, loss = _episode("ls"), _episode("ls")
    for steps, label in ((win, "good"), (loss, "bad")):
        steps[1]["reasoning_content"] = label
        steps[3]["reasoning_content"] = label + " finish"
        steps[3]["output_summary"] = str(steps[3]["output_summary"]).replace("Checking", label)
    source = tmp_path / "input.jsonl"
    source.write_text(
        json.dumps(_make_trace_dict(tool_trace=win))
        + "\n"
        + json.dumps(
            _make_trace_dict(
                attempt_id="other",
                receipt_id="other_receipt",
                split="rlvr_negative",
                verdict="fail",
                reward=-0.5,
                patch_diff="+other",
                tool_trace=loss,
            )
        )
        + "\n"
    )
    build_corpus(source, tmp_path / "out", BridgeConfig(val_ratio=0, include_dpo=True))
    row = json.loads((tmp_path / "out/dpo_train.jsonl").read_text())
    assert row["chosen"][0]["reasoning_content"] == "good finish"
    assert row["rejected"][0]["reasoning_content"] == "bad finish"
    assert "reasoning_content" not in row["prompt"][2]


@pytest.mark.parametrize(
    "field,value",
    [
        ("closed_model_non_gym", True),
        ("tag", " CLOSED_MODEL_NON_GYM "),
        ("tags", ["open", {"source": ["closed_model_non_gym"]}]),
        ("labels", {" Closed_Model_Non_Gym ": True}),
        ("metadata", {"nested": {"rights_class": "closed_frontier_quarantined"}}),
        ("witness_meta", {"security_acceptance": True, "labels": ["closed_model_non_gym"]}),
        ("data_rights", {"class": " CLOSED_FRONTIER_QUARANTINED "}),
        ("rights_class", "closed_frontier_quarantined"),
        ("tags", ["open"] * 10001),
        ("metadata", json.loads("[" * 40 + "0" + "]" * 40)),
    ],
)
def test_bridge_quarantine_exports(tmp_path: Path, field: str, value: object) -> None:
    clean = _make_trace_dict()
    rows = [clean]
    for split in ("sft_positive", "rlvr_positive", "rlvr_negative"):
        aid = "blocked_" + split
        row = _make_trace_dict(
            attempt_id=aid,
            split=split,
            tool_trace=_episode("privatebody"),
            metric=115.0,
            delta_pct=15.0,
        )
        if split == "rlvr_negative":
            row.update(verdict="fail", metric=None, delta_pct=None, reward=-0.5, promoted=False)
        row[field] = value
        rows.append(row)
    source = tmp_path / "input"
    source.write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "out"
    report = build_corpus(source, out, BridgeConfig(val_ratio=0))
    for file in out.iterdir():
        text = file.read_text()
        assert "privatebody" not in text and "blocked_" not in text
        assert all(str(row["record_id"]) not in text for row in rows[1:])
    # Exact bytes of the current writer.
    for name, digest in (
        ("rlvr_tasks.jsonl", "3b6e67cbeadbdb57656152f6c3a5682d8f377ed1d9d6ddb8f9b620492de30bbf"),
        ("sft_train.jsonl", "85eab81d35db40a73ce68515e970d503dc9eb7b1166b4d3033e681fbd729e44e"),
    ):
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    # Clean-only fixture bytes at 0801e14, apart from the key check added and the count renamed
    # since. Conflicting directions must not matter.
    (task,), (sft,) = (_read_jsonl(out / name) for name in ("rlvr_tasks.jsonl", "sft_train.jsonl"))
    assert task.pop("best_witness_key_check") == "unsigned"
    task["verified_positive_count"] = task.pop("positive_count")
    assert cast(dict[str, object], sft["metadata"]).pop("witness_key_check") == "unsigned"
    for row, digest in (
        (task, "08e19f9fd10d1023cc1d42d8674e6261282dd757ff204c60b397a03dff6ae4c3"),
        (sft, "cb3e18cf4f7806a32a8d77f2dab697762ee7e28a6990a7a43691c9f89d5c9ae4"),
    ):
        data = (json.dumps(row, sort_keys=True) + "\n").encode()
        assert hashlib.sha256(data).hexdigest() == digest
    assert report.to_dict()["quarantined"] == 3
    assert json.loads((out / "manifest.json").read_text())["counts"]["quarantined"] == 3
    assert report.skipped_invalid == 0 and report.records_valid == 1
    with pytest.raises(ValueError, match="quarantine"):
        build_corpus(source, tmp_path / "strict", BridgeConfig(strict=True))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("malformed", [False, True])
def test_bridge_quarantine_duplicate(tmp_path: Path, reverse: bool, malformed: bool) -> None:
    row = _make_trace_dict(attempt_id="blocked_copy", tool_trace=_episode("privatebody"))
    tagged = {**row, "metadata": {"labels": ["closed_model_non_gym"]}}
    if malformed:
        del tagged["schema_version"]
    paths = [tmp_path / "a", tmp_path / "b"]
    for path, data in zip(paths, [row, tagged], strict=True):
        path.write_text(json.dumps(data))
    out = tmp_path / "out"
    report = build_corpus(paths[::-1] if reverse else paths, out)
    assert not any(f.read_bytes() for f in out.glob("*.jsonl"))
    assert report.records_valid == report.skipped_invalid == 0
    assert report.to_dict()["quarantined"] == 2


def test_bridge_quarantine_text(tmp_path: Path) -> None:
    row = _make_trace_dict(tool_trace=_episode("explain closed_model_non_gym here"))
    row.update(
        closed_model_non_gym=False, metadata={"notes": "mentions closed_frontier_quarantined here"}
    )
    path = tmp_path / "input"
    path.write_text(json.dumps(row))
    assert build_corpus(path, tmp_path / "out", BridgeConfig(val_ratio=0)).sft_train_count == 1


@pytest.mark.parametrize("defect", ["nonfinite", "duplicate", "too_long"])
def test_bridge_quarantine_readable_invalid_copy(tmp_path: Path, defect: str) -> None:
    row = _make_trace_dict()
    tagged = json.dumps({**row, "tags": ["closed_model_non_gym"]})
    extra = {
        "nonfinite": '"bad":NaN',
        "duplicate": '"tags":[]',
        "too_long": '"pad":"' + "a" * 4096 + '"',
    }
    source = tmp_path / "input"
    source.write_text(json.dumps(row) + "\n" + tagged[:-1] + "," + extra[defect] + "}")
    report = build_corpus(source, tmp_path / "out", BridgeConfig(max_line_bytes=4096))
    assert report.records_valid == 0 and report.quarantined == 2


def test_bridge_quarantine_uninspectable_copy(tmp_path: Path) -> None:
    row = _make_trace_dict()
    line = json.dumps(row)
    tagged = line[:-1] + ',"tags":' + "[" * 10_000 + '"closed_model_non_gym"' + "]" * 10_000 + "}"
    path = tmp_path / "input"
    path.write_text(line + "\n" + tagged)
    with pytest.raises(ValueError, match="nesting"):
        build_corpus(path, tmp_path / "out")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "case", ["receipt", "missing", "wrong", "padded", "redacted_attempt", "redacted_record"]
)
def test_quarantine_attempt_across_files(tmp_path: Path, case: str, reverse: bool) -> None:
    aid = "blocked_episode"
    clean = _make_trace_dict(attempt_id=aid, tool_trace=_episode("privatebody"))
    marked = _make_trace_dict(
        attempt_id=aid, receipt_id="other" if case == "receipt" else "rcpt_001"
    )
    secrets: tuple[str, ...] = ()
    if case == "missing":
        del marked["record_id"]
    elif case == "wrong":
        marked["record_id"] = "0" * 64
    elif case == "padded":
        marked["record_id"] = str(marked["record_id"]) + " "
    elif case == "redacted_attempt":
        secrets = ("episode",)
        clean = _make_trace_dict(
            attempt_id="blocked_[REDACTED]", tool_trace=_episode("privatebody")
        )
    elif case == "redacted_record":
        secrets = (str(clean["record_id"]),)
        del marked["attempt_id"]
    marked["rights_class"] = "closed_frontier_quarantined"
    files = [tmp_path / "a", tmp_path / "b"]
    files[0].write_text(json.dumps(marked))
    files[1].write_text((json.dumps(clean) + "\n") * 2)
    out = tmp_path / "out"
    report = build_corpus(
        files[::-1] if reverse else files, out, BridgeConfig(val_ratio=0, extra_secrets=secrets)
    )
    assert all(not path.read_bytes() for path in out.glob("*.jsonl"))
    assert all("privatebody" not in path.read_text() for path in out.iterdir())
    assert report.quarantined == report.records_read == 3
    assert report.duplicates_skipped == report.records_valid == report.skipped_invalid == 0


def test_quarantine_oversized_copy_aborts(tmp_path: Path) -> None:
    row = _make_trace_dict()
    source = tmp_path / "input"
    tagged = {**row, "tags": ["closed_model_non_gym"], "pad": "x" * (2 * 1024 * 1024)}
    source.write_text(json.dumps(row) + "\n" + json.dumps(tagged))
    with pytest.raises(ValueError, match="max_line_bytes"):
        build_corpus(source, tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_quarantine_wide_mapping(tmp_path: Path) -> None:
    row = _make_trace_dict()
    row.update({f"key{i}": i for i in range(10_001)})
    source = tmp_path / "input"
    source.write_text(json.dumps(row))
    report = build_corpus(source, tmp_path / "out")
    assert report.quarantined == 1 and report.records_valid == 0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("field", ["parent_attempt_id", "root_attempt_id", "lineage_attempt_ids"])
@pytest.mark.parametrize("redacted", [False, True])
def test_quarantine_directed_lineage(
    tmp_path: Path, field: str, reverse: bool, redacted: bool
) -> None:
    tagged = _make_trace_dict(attempt_id="blocked_private")
    tagged.update(metadata={"rights_class": "unverified_quarantined"}, parent_attempt_id="root")
    del tagged["record_id"]
    root = _make_trace_dict(attempt_id="root")
    root.update(rights_class="open_weight_oss", served_model="qwen", provider_model="qwen")
    sibling = _make_trace_dict(attempt_id="sibling")
    sibling["parent_attempt_id"] = "root"
    child = _make_trace_dict(attempt_id="bad_child", tool_trace=_episode("forbiddenbody"))
    ancestor = "blocked_[REDACTED]" if redacted else "blocked_private"
    child[field] = [ancestor] if field == "lineage_attempt_ids" else ancestor
    negative = _make_trace_dict(
        attempt_id="bad_negative",
        split="rlvr_negative",
        verdict="fail",
        metric=None,
        delta_pct=None,
        reward=-0.5,
        promoted=False,
        tool_trace=_episode("forbiddenbody"),
    )
    negative["parent_attempt_id"] = "bad_child"
    grandchild = _make_trace_dict(attempt_id="bad_grandchild", tool_trace=_episode("forbiddenbody"))
    grandchild["parent_attempt_id"] = "bad_negative"
    files = [tmp_path / "one", tmp_path / "two"]
    files[0].write_text("\n".join(map(json.dumps, [tagged, negative, root])))
    files[1].write_text("\n".join(map(json.dumps, [grandchild, child, sibling, child])))
    out = tmp_path / "out"
    report = build_corpus(
        files[::-1] if reverse else files,
        out,
        BridgeConfig(val_ratio=0, extra_secrets=("private",) if redacted else ()),
    )
    assert report.records_valid == report.sft_train_count == 2
    assert report.quarantined == 1 and report.quarantined_descendants == 4
    assert report.skipped_invalid == report.duplicates_skipped == 0 and report.records_read == 7
    assert report.records_without_lineage == 1
    assert report.to_dict()["quarantined_descendants"] == 4
    assert report.to_dict()["quarantined_descendants_by_problem"] == {"prob_alpha": 4}
    assert json.loads((out / "manifest.json").read_text())["counts"]["quarantined_descendants"] == 4
    for path in out.iterdir():
        text = path.read_text()
        assert "forbiddenbody" not in text and "bad_" not in text and "blocked_" not in text


def test_quarantine_malformed_intermediate_and_direct_precedence(tmp_path: Path) -> None:
    parent = _make_trace_dict(attempt_id="parent")
    parent.update(tags=["closed_model_non_gym"])
    mid = _make_trace_dict(attempt_id="mid", schema_version=99)
    mid["parent_attempt_id"] = "parent"
    leaf = _make_trace_dict(attempt_id="leaf")
    leaf["parent_attempt_id"] = "mid"
    direct = _make_trace_dict(attempt_id="direct")
    direct.update(parent_attempt_id="leaf", rights_class="unverified_quarantined")
    path = tmp_path / "rows"
    path.write_text("\n".join(map(json.dumps, [leaf, mid, parent, direct])))
    report = build_corpus(path, tmp_path / "out")
    assert report.records_valid == 0 and report.skipped_invalid == 1
    assert report.quarantined == 2 and report.quarantined_descendants == 1


@pytest.mark.parametrize("fail_at", range(1, 7))
def test_quarantine_failed_rebuild(tmp_path: Path, fail_at: int) -> None:
    from swarmlab.rlvr import corpus_bridge as bridge

    source = tmp_path / "rows"
    out = tmp_path / "out"
    row = _make_trace_dict(attempt_id="tainted", tool_trace=_episode("taintedbody"))
    source.write_text(json.dumps(row))
    build_corpus(source, out, BridgeConfig(val_ratio=0))
    assert "taintedbody" in (out / "sft_train.jsonl").read_text()
    assert "tainted" in (out / "rlvr_tasks.jsonl").read_text()
    source.write_text(json.dumps({**row, "tags": ["closed_model_non_gym"]}))
    original = bridge._atomic_write_bytes
    calls = 0

    def fail_write(path: Path, data: bytes) -> str:
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise OSError("interrupted rebuild")
        return original(path, data)

    with (
        patch.object(bridge, "_atomic_write_bytes", side_effect=fail_write),
        pytest.raises(OSError, match="interrupted rebuild"),
    ):
        build_corpus(source, out)
    assert calls == fail_at and not (out / "manifest.json").exists()
    assert all("tainted" not in file.read_text() for file in out.iterdir())


def test_quarantine_legacy_middle_from_ordered_chain(tmp_path: Path) -> None:
    tagged = _make_trace_dict(attempt_id="T")
    tagged["tags"] = ["closed_model_non_gym"]
    middle = _make_trace_dict(attempt_id="mid")
    leaf = _make_trace_dict(attempt_id="leaf")
    leaf["lineage_attempt_ids"] = ["mid", "T", "root"]
    source = tmp_path / "rows"
    source.write_text(
        "\n".join(map(json.dumps, [middle, tagged, leaf, _make_trace_dict(attempt_id="root")]))
    )
    report = build_corpus(source, tmp_path / "out")
    assert report.records_valid == 1 and report.quarantined_descendants == 2
    assert "mid" not in (tmp_path / "out/rlvr_tasks.jsonl").read_text()


@pytest.mark.parametrize("defect", ["nan", "duplicate", "length"])
def test_quarantine_middle_rejected_before_validation(tmp_path: Path, defect: str) -> None:
    tagged = _make_trace_dict(attempt_id="T")
    tagged["tags"] = ["closed_model_non_gym"]
    leaf = _make_trace_dict(attempt_id="leaf")
    leaf["parent_attempt_id"] = "mid"
    middle = json.dumps({"attempt_id": "mid", "parent_attempt_id": "T"})[:-1]
    middle += {
        "nan": ',"metric":NaN}',
        "duplicate": ',"n":0,"n":1}',
        "length": ',"pad":"' + "a" * 5000 + '"}',
    }[defect]
    source = tmp_path / "rows"
    source.write_text("\n".join([middle, json.dumps(tagged), json.dumps(leaf)]))
    report = build_corpus(source, tmp_path / "out", BridgeConfig(max_line_bytes=4096))
    assert (
        report.records_valid == 0 and report.skipped_invalid == report.quarantined_descendants == 1
    )


@pytest.mark.parametrize(
    "case",
    [
        "raw_secret_parent",
        "padded_parent",
        "padded_tag",
        "padded_copy",
        "padded_mid",
        "duplicate_id",
        "orphan_record",
        "orphan_secret",
    ],
)
def test_quarantine_identity_recovery(tmp_path: Path, case: str) -> None:
    aid = "T_private" if case in ("raw_secret_parent", "orphan_secret") else "T"
    tagged = _make_trace_dict(attempt_id=aid, receipt_id="old")
    tagged["tags"] = ["closed_model_non_gym"]
    clean = _make_trace_dict(attempt_id=" T " if case == "padded_copy" else aid, receipt_id="new")
    leaf = _make_trace_dict(attempt_id="leaf")
    leaf["parent_attempt_id"] = " T " if case == "padded_parent" else aid
    rows = [clean, leaf]
    if case == "padded_tag":
        tagged["attempt_id"] = " T "
    if case == "padded_mid":
        middle = _make_trace_dict(attempt_id=" mid ")
        middle["parent_attempt_id"] = aid
        rows.append(middle)
        leaf["parent_attempt_id"] = "mid"
    if case in ("orphan_record", "orphan_secret"):
        del tagged["attempt_id"]
    raw = json.dumps(tagged)
    if case == "duplicate_id":
        raw = raw[:-1] + ',"attempt_id":"second"}'
        rows.append(_make_trace_dict(attempt_id="second"))
    path = tmp_path / "rows"
    path.write_text("\n".join([*map(json.dumps, rows), raw]))
    report = build_corpus(path, tmp_path / "out", BridgeConfig(extra_secrets=("private",)))
    assert report.records_valid == 0 and report.skipped_invalid == 0
    assert report.quarantined + report.quarantined_descendants == len(rows) + 1
    assert report.quarantined_descendants == (2 if case == "padded_mid" else 1)


def test_quarantine_cycle_terminates() -> None:
    import os
    import sys

    from swarmlab.rlvr import trace_harvester

    subprocess.run(
        [
            sys.executable,
            "-c",
            'from swarmlab.rlvr.trace_harvester import QuarantineLineage as Q; q=Q(); q.add("a",("T","b")); q.add("b",("a",)); assert q.descendants({"T"})=={"a","b"}',
        ],
        env={**os.environ, "PYTHONPATH": str(Path(trace_harvester.__file__).resolve().parents[2])},
        check=True,
        timeout=8,
    )


def test_quarantine_unknown_ancestors(tmp_path: Path) -> None:
    row = _make_trace_dict()
    row.update(parent_attempt_id="absent", lineage_attempt_ids=["absent", "older"])
    path = tmp_path / "rows"
    path.write_text(json.dumps(row))
    report = build_corpus(path, tmp_path / "out")
    assert report.records_valid == 1 and report.to_dict()["unknown_parents"] == 2
    assert (
        json.loads((tmp_path / "out/manifest.json").read_text())["counts"]["unknown_parents"] == 2
    )


@pytest.mark.parametrize("case", ["recovery", "recovery_text", "ambiguous"])
def test_quarantine_inspection_limits_abort(tmp_path: Path, case: str) -> None:
    from swarmlab.rlvr.trace_harvester import QuarantineLimitError

    out = tmp_path / "out"
    path = tmp_path / "rows"
    path.write_text(json.dumps(_make_trace_dict(attempt_id="old")))
    build_corpus(path, out)
    if case.startswith("recovery"):
        row = _make_trace_dict(attempt_id="T")
        row["lineage_attempt_ids"] = [f"a{i}" for i in range(1000)]
        rows = [json.dumps(row)]
        for i in range(1001 if case == "recovery" else 1):
            receipt = f"r{i}" if case == "recovery" else "r" * 140_000
            tagged = {"record_id": "a" * 64, "receipt_id": receipt, "tags": "closed_model_non_gym"}
            rows.append(json.dumps(tagged))
    else:
        ids = ",".join(f'"attempt_id":"m{i}"' for i in range(400))
        rows = [
            "{" + ids + ',"lineage_attempt_ids":' + json.dumps([f"x{i}" for i in range(300)]) + "}"
        ]
    path.write_text("\n".join(rows))
    with pytest.raises(QuarantineLimitError) as error:
        build_corpus(path, out)
    line_no = len(rows)
    assert f"rows:{line_no}:" in str(error.value)
    assert "closed_model_non_gym" not in str(error.value)
    assert {file.name: file.read_bytes() for file in out.iterdir()} == {}


def test_quarantine_orphan_owner_known_only_as_parent(tmp_path: Path) -> None:
    tagged = _make_trace_dict(attempt_id="T", receipt_id="old")
    tagged["tags"] = ["closed_model_non_gym"]
    del tagged["attempt_id"]
    leaf = _make_trace_dict(attempt_id="leaf")
    leaf["parent_attempt_id"] = "T"
    path = tmp_path / "rows"
    path.write_text("\n".join(map(json.dumps, [tagged, leaf])))
    report = build_corpus(path, tmp_path / "out")
    assert report.records_valid == 0 and report.quarantined_descendants == 1


@pytest.mark.parametrize(
    "stuck",
    [
        "manifest.json",
        "rlvr_tasks.jsonl",
        "dpo_val.jsonl",
        "dpo_train.jsonl",
        "sft_val.jsonl",
        "sft_train.jsonl",
        "multiple",
    ],
)
def test_quarantine_failed_deletion_removes_the_rest(tmp_path: Path, stuck: str) -> None:
    path = tmp_path / "rows"
    out = tmp_path / "out"
    row = _make_trace_dict(attempt_id="tainted", tool_trace=_episode("taintedbody"))
    path.write_text(json.dumps(row))
    build_corpus(path, out, BridgeConfig(val_ratio=0))
    path.write_text(json.dumps({**row, "tags": ["closed_model_non_gym"]}))
    original = Path.unlink
    attempted: list[str] = []
    failures = ["rlvr_tasks.jsonl", "sft_val.jsonl"] if stuck == "multiple" else [stuck]

    def unlink(self: Path, missing_ok: bool = False) -> None:
        attempted.append(self.name)
        if self.name in failures:
            raise PermissionError(self.name)
        original(self, missing_ok=missing_ok)

    with patch.object(Path, "unlink", unlink), pytest.raises(PermissionError) as error:
        build_corpus(path, out)
    assert str(error.value) == failures[0]
    assert attempted[0] == "manifest.json" and len(attempted) == 6
    assert sorted(file.name for file in out.iterdir()) == sorted(failures)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "closed",
        "unknown",
        "orphan",
        "teacher",
        "unverified",
        "conflict",
        "nested",
        "message",
        "teacher_dict",
    ],
)
def test_open_child_requires_open_parent(tmp_path: Path, case: str) -> None:
    parent = _make_trace_dict(attempt_id="parent")
    child = _make_open_trace(attempt_id="child")
    child.update(parent_attempt_id="parent", provider_model_verified=True)
    if case in ("teacher", "unverified"):
        parent = _make_open_trace(attempt_id="parent")
        if case == "teacher":
            parent.update(teacher_model="claude-opus-5-6")
        else:
            parent.update(provider_model_verified=False)
    if case in ("conflict", "nested", "message", "teacher_dict"):
        parent = _make_open_trace(attempt_id="parent")
        parent["provider_model_verified"] = True
        if case == "message":
            parent["messages"] = [{"model": "claude-opus-5-6"}]
        elif case == "teacher_dict":
            parent["teacher"] = {"name": "claude-opus-5-6"}
        else:
            denied = {"provider_model_verified": False}
            parent["metadata"] = denied if case == "conflict" else {"provenance": denied}
    if case == "closed":
        parent.update(rights_class="open_weight_oss", served_models=["qwen", "claude"])
    if case == "unknown":
        parent.update(rights_class="unrecognized")
    if case == "orphan":
        del parent["attempt_id"]
        parent.update(model="claude")
    raw = json.dumps(parent)
    if case == "orphan":
        raw = raw[:-1] + ',"record_id":"other","receipt_id":"other"}'
    path = tmp_path / "rows"
    path.write_text(raw + "\n" + json.dumps(child))
    report = build_corpus(path, tmp_path / "out")
    assert report.quarantined_descendants == 1
    assert report.records_valid == int(case in ("missing", "unverified", "conflict", "nested"))


def test_utf8_preflight_invalidates_stale_corpus(tmp_path: Path) -> None:
    path = tmp_path / "rows"
    out = tmp_path / "out"
    path.write_text(json.dumps(_make_trace_dict()))
    build_corpus(path, out)
    path.write_bytes(path.read_bytes() + b"\n\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        build_corpus(path, out)
    assert not list(out.iterdir())


@pytest.mark.parametrize("legacy", [True, False])
def test_redacted_uncertain_parent_collision(tmp_path: Path, legacy: bool) -> None:
    parent = _make_open_trace(attempt_id="sec_parent")
    if legacy:
        del parent["rights_class"]
    else:
        parent["provider_model_verified"] = False
    child = _make_open_trace(attempt_id="sec_child", tool_trace=_episode("childbody"))
    child.update(parent_attempt_id="sec_parent", provider_model_verified=True)
    path = tmp_path / "rows"
    path.write_text("\n".join(map(json.dumps, [parent, child])))
    out = tmp_path / "out"
    report = build_corpus(path, out, BridgeConfig(extra_secrets=("sec_parent", "sec_child")))
    assert report.records_valid == 0
    for name in ("sft_train.jsonl", "sft_val.jsonl", "rlvr_tasks.jsonl"):
        assert not (out / name).read_bytes()


def test_split_key_ignores_quarantined_only_ancestor(tmp_path: Path) -> None:
    clean = _make_open_trace(attempt_id="att_open")
    closed = _make_open_trace(attempt_id="zz_closed")
    closed.update(parent_attempt_id="00_closed_parent", tags=["closed_model_non_gym"])
    path = tmp_path / "rows"
    path.write_text("\n".join(map(json.dumps, [clean, closed])))
    out = tmp_path / "out"
    build_corpus(path, out, BridgeConfig(val_ratio=0))
    row = json.loads((out / "sft_train.jsonl").read_text())
    assert row["metadata"]["split_key"] == "att_open"
