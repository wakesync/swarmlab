"""Unit tests for the Layer 3 thin CLI (swarmlab.cli)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cli import main
from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    VerifierSpec,
    compute_attempt_id,
)
from swarmlab.harness import TaskBoard


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_mini_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.invalid")
    _git(repo_dir, "config", "user.name", "SwarmLab Test")
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "val.txt").write_text("10\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial")
    base_sha = _git(repo_dir, "rev-parse", "HEAD")

    (repo_dir / "src" / "val.txt").write_text("20\n", encoding="utf-8")
    diff = _git(repo_dir, "diff")
    _git(repo_dir, "checkout", "--", "src/val.txt")
    return base_sha, diff + "\n"


def _make_problem(base_sha: str) -> ProblemSpec:
    verifier_cmd = (
        sys.executable,
        "-c",
        (
            "import json; from pathlib import Path; "
            "val = float(Path('src/val.txt').read_text().strip()); "
            "print(json.dumps({'score': val}))"
        ),
    )
    return ProblemSpec(
        problem_id="cli-unit-demo",
        title="CLI unit demo",
        description="Deterministic numeric score from src/val.txt.",
        repo_url="https://example.invalid/cli-unit-demo",
        base_sha=base_sha,
        allowed_paths=("src/**",),
        frozen_paths=("scripts/**",),
        verifier=VerifierSpec(
            command=verifier_cmd,
            timeout_seconds=10,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=10.0,
    )


def test_doctor_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    assert "swarmlab " in capsys.readouterr().out

    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_invalid_inputs_return_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Missing ledger / unknown problem
    assert main(["frontier", "--ledger", str(tmp_path / "missing"), "--problem-id", "x"]) != 0
    assert main(["replay", "--ledger", str(tmp_path / "missing"), "--problem-id", "x"]) != 0
    assert (
        main(
            [
                "export-trajectories",
                "--ledger",
                str(tmp_path / "missing"),
                "--format",
                "grpo",
                "--out",
                str(tmp_path / "out.jsonl"),
            ]
        )
        != 0
    )
    assert (
        main(
            [
                "import-flashprove",
                "--results-yaml",
                str(tmp_path / "nope.yaml"),
                "--base-sha",
                "a" * 40,
            ]
        )
        != 0
    )

    # Malformed JSON input for step verbs
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    assert main(["step", "propose", "--input", str(bad_json)]) != 0
    assert main(["step", "guard", "--input", str(bad_json)]) != 0
    assert main(["step", "record", "--ledger", str(tmp_path), "--input", str(bad_json)]) != 0

    # Clear captured stderr
    _ = capsys.readouterr()


def test_verify_and_step_witness_fail_closed_without_allow_unsandboxed_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "repo"
    base_sha, patch_diff = _init_mini_repo(repo_dir)
    problem = _make_problem(base_sha)

    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(problem.model_dump(mode="json")), encoding="utf-8")

    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="unit", inference_mode="unknown"),
        hypothesis="increase val to 20",
        patch_diff=patch_diff,
        changed_paths=("src/val.txt",),
        created_at=datetime.now(UTC),
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    attempt_path = tmp_path / "attempt.json"
    attempt_path.write_text(json.dumps(attempt.model_dump(mode="json")), encoding="utf-8")

    # Local backend without reason must fail closed.
    rc = main(
        [
            "verify",
            "--problem",
            str(problem_path),
            "--attempt",
            str(attempt_path),
            "--repo",
            str(repo_dir),
            "--backend",
            "local",
        ]
    )
    assert rc == 1
    assert "allow-unsandboxed-reason" in capsys.readouterr().err

    # Docker backend without image fails closed.
    rc_docker = main(
        [
            "verify",
            "--problem",
            str(problem_path),
            "--attempt",
            str(attempt_path),
            "--repo",
            str(repo_dir),
            "--backend",
            "docker",
        ]
    )
    assert rc_docker == 1
    assert "docker-image" in capsys.readouterr().err

    # With explicit reason, verify succeeds and persists to ledger.
    ledger_dir = tmp_path / "ledger"
    rc_ok = main(
        [
            "verify",
            "--problem",
            str(problem_path),
            "--attempt",
            str(attempt_path),
            "--repo",
            str(repo_dir),
            "--backend",
            "local",
            "--allow-unsandboxed-reason",
            "cli unit test",
            "--ledger",
            str(ledger_dir),
            "--require-pass",
        ]
    )
    assert rc_ok == 0
    receipt_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert receipt_out["verdict"] == "pass"
    assert receipt_out["metric_value"] == 20.0
    assert receipt_out["security_acceptance"] is False

    store = LedgerStore(ledger_dir, verify_content_ids=True)
    assert len(store.list_receipts(problem.problem_id)) == 1

    # step witness without reason also fails closed.
    witness_in = tmp_path / "witness_in.json"
    witness_in.write_text(
        json.dumps(
            {
                "problem_id": problem.problem_id,
                "base_sha": base_sha,
                "patch_diff": patch_diff,
                "sandbox_kind": "local",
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
                str(witness_in),
                "--problem",
                str(problem_path),
                "--repo",
                str(repo_dir),
            ]
        )
        == 1
    )
    _ = capsys.readouterr()


def test_board_cli_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    board = TaskBoard(tmp_path)
    board.create_task(
        task_id="001-demo",
        problem_id="cli-unit-demo",
        title="First task",
        description="Do first task.",
    )
    board.create_task(
        task_id="002-dependent",
        problem_id="cli-unit-demo",
        title="Second task",
        description="Depends on 001.",
        depends_on=("001-demo",),
    )

    assert main(["board", "--root", str(tmp_path), "list", "--ready"]) == 0
    ready = cast(list[dict[str, object]], json.loads(capsys.readouterr().out))
    assert [item["task_id"] for item in ready] == ["001-demo"]

    # Claiming blocked task returns nonzero.
    assert main(["board", "--root", str(tmp_path), "claim", "002-dependent", "--by", "alice"]) == 1
    _ = capsys.readouterr()

    assert main(["board", "--root", str(tmp_path), "claim", "001-demo", "--by", "alice"]) == 0
    claimed = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert claimed["status"] == "claimed"
    assert claimed["claimed_by"] == "alice"

    assert main(["board", "--root", str(tmp_path), "release", "001-demo"]) == 0
    released = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert released["status"] == "open"
    assert released["claimed_by"] is None

    assert main(["board", "--root", str(tmp_path), "claim", "001-demo", "--by", "bob"]) == 0
    _ = capsys.readouterr()
    assert main(["board", "--root", str(tmp_path), "complete", "001-demo", "--by", "bob"]) == 0
    done = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert done["status"] == "completed"

    assert main(["board", "--root", str(tmp_path), "list", "--ready"]) == 0
    ready_after = cast(list[dict[str, object]], json.loads(capsys.readouterr().out))
    assert [item["task_id"] for item in ready_after] == ["002-dependent"]
