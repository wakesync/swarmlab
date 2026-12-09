"""Deterministic offline E2E CLI integration test.

Exercises the complete Layer 3 CLI pipeline without network access:
  import-flashprove -> board claim -> step propose/guard/witness/record
  -> frontier -> replay -> export-trajectories (grpo/dpo/sft) -> board complete.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from swarmlab.adapters.flashprove import PROBLEM_ID
from swarmlab.cli import main
from swarmlab.harness import TaskBoard

_FIXTURE_RESULTS_YAML = (
    Path(__file__).resolve().parent / "fixtures" / "flashprove_results_sample.yaml"
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_flashprove_fixture_repo(repo_dir: Path) -> tuple[str, str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.invalid")
    _git(repo_dir, "config", "user.name", "SwarmLab E2E")

    (repo_dir / "verifier").mkdir()
    (repo_dir / "scripts").mkdir()
    (repo_dir / "verifier" / "hotpath.py").write_text("WALL_S = 2.145\n", encoding="utf-8")
    (repo_dir / "scripts" / "verify_cpu_hotpath.py").write_text(
        (
            "import json\n"
            "import sys\n"
            "sys.path.insert(0, '.')\n"
            "from verifier.hotpath import WALL_S\n"
            "print(json.dumps({'verify_wall_s': WALL_S, 'altered_rejected': 10}))\n"
        ),
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial flashprove fixture")
    base_sha = _git(repo_dir, "rev-parse", "HEAD")

    # Good patch: modifies allowed verifier/hotpath.py and improves latency to 1.500s.
    (repo_dir / "verifier" / "hotpath.py").write_text("WALL_S = 1.500\n", encoding="utf-8")
    good_diff = _git(repo_dir, "diff") + "\n"
    _git(repo_dir, "checkout", "--", "verifier/hotpath.py")

    # Hostile patch: tries to tamper with frozen verifier script.
    (repo_dir / "scripts" / "verify_cpu_hotpath.py").write_text(
        "print('{\"verify_wall_s\": 0.001}')\n",
        encoding="utf-8",
    )
    hostile_diff = _git(repo_dir, "diff") + "\n"
    _git(repo_dir, "checkout", "--", "scripts/verify_cpu_hotpath.py")

    return base_sha, good_diff, hostile_diff


def test_full_cli_e2e_flow_and_replay_tamper_detection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "flashprove-repo"
    ledger_dir = tmp_path / "ledger"
    board_root = tmp_path / "workspace"
    base_sha, good_diff, hostile_diff = _init_flashprove_fixture_repo(repo_dir)

    results_yaml = _FIXTURE_RESULTS_YAML
    assert results_yaml.is_file()
    lock_path = Path(__file__).resolve().parents[1] / "problems" / "flashprove" / "lock.json"
    problem_json = tmp_path / "problem.json"

    # 1. import-flashprove (with checked-in lock verification)
    assert (
        main(
            [
                "import-flashprove",
                "--results-yaml",
                str(results_yaml),
                "--base-sha",
                base_sha,
                "--lock",
                str(lock_path),
                "--ledger",
                str(ledger_dir),
                "--out",
                str(problem_json),
            ]
        )
        == 0
    )
    import_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert import_out["ok"] is True
    assert import_out["lock_verified"] is True

    # Point verifier command at the active Python interpreter for portability in CI.
    spec_data = cast(dict[str, object], json.loads(problem_json.read_text(encoding="utf-8")))
    verifier_data = cast(dict[str, object], spec_data["verifier"])
    verifier_data["command"] = [sys.executable, "-B", "scripts/verify_cpu_hotpath.py"]
    problem_json.write_text(json.dumps(spec_data, indent=2), encoding="utf-8")
    # Update ledger problem with the portable test interpreter command.
    (ledger_dir / "problems" / f"{PROBLEM_ID}.json").unlink()

    # 2. board claim
    board = TaskBoard(board_root)
    board.create_task(
        task_id="010-e2e-run",
        problem_id=PROBLEM_ID,
        title="Optimize CPU verifier hotpath",
        description="Run end-to-end CLI flow.",
    )
    assert (
        main(["board", "--root", str(board_root), "claim", "010-e2e-run", "--by", "e2e-agent"]) == 0
    )
    _ = capsys.readouterr()

    # 3. Turn 1: hostile patch touching frozen verifier -> guard rejects -> record stores -1.0
    hostile_patch_file = tmp_path / "hostile.patch"
    hostile_patch_file.write_text(hostile_diff, encoding="utf-8")
    shared_step_in = tmp_path / "step_propose_in.json"
    shared_step_in.write_text(
        json.dumps(
            {
                "verb": "propose",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "iteration_index": 0,
                "repair_turn": 0,
                "prior_feedback": None,
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "step",
                "propose",
                "--input",
                str(shared_step_in),
                "--problem",
                str(problem_json),
                "--patch-file",
                str(hostile_patch_file),
                "--hypothesis",
                "hostile frozen-verifier edit",
            ]
        )
        == 0
    )
    hostile_propose = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert hostile_propose["ok"] is True

    hostile_guard_in = tmp_path / "hostile_guard_in.json"
    hostile_guard_in.write_text(
        json.dumps(
            {
                "verb": "guard",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "patch_diff": hostile_propose["patch_diff"],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "step",
                "guard",
                "--input",
                str(hostile_guard_in),
                "--problem",
                str(problem_json),
            ]
        )
        == 0
    )
    hostile_guard = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert hostile_guard["ok"] is True
    assert hostile_guard["allowed"] is False

    hostile_record_in = tmp_path / "hostile_record_in.json"
    hostile_record_in.write_text(
        json.dumps(
            {
                "verb": "record",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "propose_output": hostile_propose,
                "guard_output": hostile_guard,
                "witness_output": None,
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "step",
                "record",
                "--input",
                str(hostile_record_in),
                "--ledger",
                str(ledger_dir),
                "--problem",
                str(problem_json),
                "--contributor-id",
                "e2e-agent",
            ]
        )
        == 0
    )
    hostile_record = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert hostile_record["verdict"] == "rejected_hostile"
    assert hostile_record["promoted"] is False
    assert hostile_record["reward_scalar"] == -1.0

    # 4. Turn 2: valid optimization patch -> guard passes -> witness passes -> record promotes
    good_patch_file = tmp_path / "good.patch"
    good_patch_file.write_text(good_diff, encoding="utf-8")
    assert (
        main(
            [
                "step",
                "propose",
                "--input",
                str(shared_step_in),
                "--problem",
                str(problem_json),
                "--patch-file",
                str(good_patch_file),
                "--hypothesis",
                "inline limb verification to reach 1.500s",
            ]
        )
        == 0
    )
    good_propose = cast(dict[str, object], json.loads(capsys.readouterr().out))

    good_guard_in = tmp_path / "good_guard_in.json"
    good_guard_in.write_text(
        json.dumps(
            {
                "verb": "guard",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "patch_diff": good_propose["patch_diff"],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "step",
                "guard",
                "--input",
                str(good_guard_in),
                "--problem",
                str(problem_json),
            ]
        )
        == 0
    )
    good_guard = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert good_guard["ok"] is True
    assert good_guard["allowed"] is True

    good_witness_in = tmp_path / "good_witness_in.json"
    good_witness_in.write_text(
        json.dumps(
            {
                "verb": "witness",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "patch_diff": good_propose["patch_diff"],
                "sandbox_kind": "local",
                "propose_output": good_propose,
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "step",
                "witness",
                "--input",
                str(good_witness_in),
                "--problem",
                str(problem_json),
                "--repo",
                str(repo_dir),
                "--allow-unsandboxed-reason",
                "deterministic offline cli e2e test",
                "--contributor-id",
                "e2e-agent",
            ]
        )
        == 0
    )
    good_witness = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert good_witness["ok"] is True
    assert good_witness["passed"] is True
    assert good_witness["verdict"] == "pass"

    good_record_in = tmp_path / "good_record_in.json"
    good_record_in.write_text(
        json.dumps(
            {
                "verb": "record",
                "problem_id": PROBLEM_ID,
                "base_sha": base_sha,
                "propose_output": good_propose,
                "guard_output": good_guard,
                "witness_output": good_witness,
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "step",
                "record",
                "--input",
                str(good_record_in),
                "--ledger",
                str(ledger_dir),
                "--contributor-id",
                "e2e-agent",
            ]
        )
        == 0
    )
    good_record = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert good_record["verdict"] == "pass"
    assert good_record["promoted"] is True
    assert abs(cast(float, good_record["marginal_delta"]) - 0.645) < 1e-9
    assert cast(float, good_record["reward_scalar"]) > 1.0

    # 5. frontier
    assert main(["frontier", "--ledger", str(ledger_dir), "--problem-id", PROBLEM_ID]) == 0
    frontier_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert frontier_out["best_metric"] == 1.5
    assert frontier_out["total_attempts"] == 2
    assert frontier_out["passed_attempts"] == 1

    # 6. replay
    assert main(["replay", "--ledger", str(ledger_dir), "--problem-id", PROBLEM_ID]) == 0
    replay_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert replay_out["ok"] is True
    assert replay_out["invariants_ok"] is True
    assert replay_out["attempts"] == 2
    assert replay_out["receipts"] == 2
    assert replay_out["trajectories"] == 2

    # 7. export-trajectories (grpo, dpo, sft)
    grpo_out = tmp_path / "exports" / "grpo.jsonl"
    dpo_out = tmp_path / "exports" / "dpo.jsonl"
    sft_out = tmp_path / "exports" / "sft.jsonl"

    assert (
        main(
            [
                "export-trajectories",
                "--ledger",
                str(ledger_dir),
                "--problem-id",
                PROBLEM_ID,
                "--format",
                "grpo",
                "--out",
                str(grpo_out),
            ]
        )
        == 0
    )
    assert cast(dict[str, object], json.loads(capsys.readouterr().out))["count"] == 2

    assert (
        main(
            [
                "export-trajectories",
                "--ledger",
                str(ledger_dir),
                "--problem-id",
                PROBLEM_ID,
                "--format",
                "dpo",
                "--out",
                str(dpo_out),
            ]
        )
        == 0
    )
    assert cast(dict[str, object], json.loads(capsys.readouterr().out))["count"] == 1

    assert (
        main(
            [
                "export-trajectories",
                "--ledger",
                str(ledger_dir),
                "--problem-id",
                PROBLEM_ID,
                "--format",
                "sft",
                "--out",
                str(sft_out),
            ]
        )
        == 0
    )
    assert cast(dict[str, object], json.loads(capsys.readouterr().out))["count"] == 1

    # 8. board complete
    assert (
        main(["board", "--root", str(board_root), "complete", "010-e2e-run", "--by", "e2e-agent"])
        == 0
    )
    done_task = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert done_task["status"] == "completed"

    # 9. Tampering with a stored receipt causes replay to fail closed.
    receipt_files = sorted((ledger_dir / "receipts").glob("*.json"))
    assert receipt_files
    tampered = cast(dict[str, object], json.loads(receipt_files[0].read_text(encoding="utf-8")))
    tampered["metric_value"] = 0.0001
    receipt_files[0].write_text(json.dumps(tampered), encoding="utf-8")
    assert main(["replay", "--ledger", str(ledger_dir), "--problem-id", PROBLEM_ID]) == 1
    _ = capsys.readouterr()
