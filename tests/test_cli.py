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
    sha256_text,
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


def _make_signed_witness_pair(
    problem: ProblemSpec,
    *,
    patch_diff: str,
    metric: float = 20.0,
    problem_id: str | None = None,
    base_sha: str | None = None,
) -> tuple[Attempt, VerificationReceipt]:
    pid = problem.problem_id if problem_id is None else problem_id
    bsha = problem.base_sha if base_sha is None else base_sha
    draft_attempt = Attempt(
        attempt_id="0" * 64,
        problem_id=pid,
        base_sha=bsha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="unit", inference_mode="unknown"),
        hypothesis="signed pair",
        patch_diff=patch_diff,
        changed_paths=("src/val.py",),
        created_at=datetime.now(UTC),
    )
    attempt = draft_attempt.model_copy(update={"attempt_id": compute_attempt_id(draft_attempt)})
    draft_receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=pid,
        verdict=Verdict.PASS,
        metric_value=metric,
        metrics={problem.verifier.metric_key: metric},
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="unit test",
        stdout_sha256=sha256_text(""),
        stderr_sha256=sha256_text(""),
        duration_seconds=0.05,
        environment_digest="a" * 64,
        replayed_from_base_sha=bsha,
        verified_at=datetime.now(UTC),
    )
    receipt = draft_receipt.model_copy(update={"receipt_id": compute_receipt_id(draft_receipt)})
    return attempt, receipt


def test_step_record_fail_closed_bindings_and_witness_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "repo"
    base_sha, good_patch = _init_mini_repo(repo_dir)
    problem = _make_problem(base_sha)
    problem_path = tmp_path / "problem.json"
    problem_path.write_text(json.dumps(problem.model_dump(mode="json")), encoding="utf-8")
    ledger_dir = tmp_path / "ledger"

    def _run_record(payload: dict[str, object], name: str) -> tuple[int, str, str]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        rc = main(
            [
                "step",
                "record",
                "--input",
                str(path),
                "--problem",
                str(problem_path),
                "--ledger",
                str(ledger_dir),
            ]
        )
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    attempt, receipt = _make_signed_witness_pair(problem, patch_diff=good_patch)
    base_propose: dict[str, object] = {
        "ok": True,
        "problem_id": problem.problem_id,
        "base_sha": base_sha,
        "hypothesis": "real proposal",
        "patch_diff": good_patch,
        "patch_diff_sha256": sha256_text(good_patch),
        "model": {"family": "test", "model_name": "unit", "inference_mode": "unknown"},
        "steps": [],
        "prompt_text": "prompt",
    }

    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": {**base_propose, "parent_attempt_id": "f" * 64},
            "guard_output": {"allowed": False},
        },
        "missing_parent",
    )
    assert rc == 1 and "missing parent" in err
    assert not LedgerStore(ledger_dir).list_attempts(problem.problem_id)
    assert main(["frontier", "--ledger", str(ledger_dir), "--problem-id", problem.problem_id]) == 0
    capsys.readouterr()

    # B1a: forged witness attempt swaps patch_diff -> refused.
    swapped_attempt, swapped_receipt = _make_signed_witness_pair(
        problem, patch_diff=good_patch + "\n# tampered\n"
    )
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": True, "violations": []},
            "witness_output": {
                "ok": True,
                "attempt": swapped_attempt.model_dump(mode="json"),
                "receipt": swapped_receipt.model_dump(mode="json"),
            },
        },
        "b1_patch_swap",
    )
    assert rc == 1
    assert "patch_diff" in err

    # B1b: witness receipt submitted when guard_output.allowed is False -> refused.
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": False, "violations": ["frozen"]},
            "witness_output": {
                "ok": True,
                "attempt": attempt.model_dump(mode="json"),
                "receipt": receipt.model_dump(mode="json"),
            },
        },
        "b1_guard_denied",
    )
    assert rc == 1
    assert "guard_output" in err

    # B1c: mismatched propose_output.patch_diff_sha256 -> refused.
    bad_hash_propose = dict(base_propose)
    bad_hash_propose["patch_diff_sha256"] = "0" * 64
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": bad_hash_propose,
            "guard_output": {"ok": True, "allowed": True, "violations": []},
            "witness_output": {
                "ok": True,
                "attempt": attempt.model_dump(mode="json"),
                "receipt": receipt.model_dump(mode="json"),
            },
        },
        "b1_bad_sha",
    )
    assert rc == 1
    assert "patch_diff_sha256" in err

    # B1d: witness attempt/receipt wrong base_sha or tampered receipt_id -> refused.
    wrong_sha_attempt, wrong_sha_receipt = _make_signed_witness_pair(
        problem, patch_diff=good_patch, base_sha="b" * 40
    )
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": True, "violations": []},
            "witness_output": {
                "ok": True,
                "attempt": wrong_sha_attempt.model_dump(mode="json"),
                "receipt": wrong_sha_receipt.model_dump(mode="json"),
            },
        },
        "b1_wrong_base_sha",
    )
    assert rc == 1
    assert "base_sha" in err

    tampered_receipt = receipt.model_copy(update={"receipt_id": "f" * 64})
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": True, "violations": []},
            "witness_output": {
                "ok": True,
                "attempt": attempt.model_dump(mode="json"),
                "receipt": tampered_receipt.model_dump(mode="json"),
            },
        },
        "b1_bad_receipt_id",
    )
    assert rc == 1
    assert "integrity" in err

    # B2a: missing or malformed guard_output fails closed (exit 1).
    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "witness_output": None,
        },
        "b2_missing_guard",
    )
    assert rc == 1
    assert "guard_output" in err

    rc, _, err = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": "yes"},
            "witness_output": None,
        },
        "b2_nonbool_guard",
    )
    assert rc == 1
    assert "allowed" in err

    # B2b: guard allowed=True + witness_output=None records ERROR (-0.5), NOT REJECTED_HOSTILE (-1.0).
    rc, out, _ = _run_record(
        {
            "problem_id": problem.problem_id,
            "propose_output": base_propose,
            "guard_output": {"ok": True, "allowed": True, "violations": []},
            "witness_output": None,
        },
        "b2_witness_infra_null",
    )
    assert rc == 0
    err_rec = cast(dict[str, object], json.loads(out))
    assert err_rec["verdict"] == "error"
    assert err_rec["reward_scalar"] == -0.5

    for allowed in (False, True):
        failure: dict[str, object] = {
            "propose_output": base_propose,
            "guard_output": {"allowed": allowed},
            "witness_output": None,
        }
        rc, out, _ = _run_record(failure, "failure")
        assert rc == 0
        first_failure = json.loads(out)
        assert not first_failure["idempotent_replay"]
        snapshot = {p: p.read_bytes() for p in ledger_dir.rglob("*.json*")}
        rc, out, _ = _run_record(failure, "failure_retry")
        assert rc == 0
        assert json.loads(out) == {**first_failure, "idempotent_replay": True}
        assert snapshot == {p: p.read_bytes() for p in ledger_dir.rglob("*.json*")}

    # N2: replaying valid record payload twice does not duplicate trajectory.
    valid_payload: dict[str, object] = {
        "problem_id": problem.problem_id,
        "propose_output": base_propose,
        "guard_output": {"ok": True, "allowed": True, "violations": []},
        "witness_output": {
            "ok": True,
            "attempt": attempt.model_dump(mode="json"),
            "receipt": receipt.model_dump(mode="json"),
        },
    }
    rc1, out1, _ = _run_record(valid_payload, "n2_valid_1")
    assert rc1 == 0
    first = cast(dict[str, object], json.loads(out1))
    assert first["idempotent_replay"] is False
    rc2, out2, _ = _run_record(valid_payload, "n2_valid_2")
    assert rc2 == 0
    second = cast(dict[str, object], json.loads(out2))
    assert second["idempotent_replay"] is True
    assert second["trajectory_id"] == first["trajectory_id"]

    store = LedgerStore(ledger_dir, verify_content_ids=True)
    pass_trajs = [
        t for t in store.list_trajectories(problem.problem_id) if t.verdict is Verdict.PASS
    ]
    assert len(pass_trajs) == 1

    # N3: step witness --backend disagrees with payload sandbox_kind -> refused.
    w_in = tmp_path / "n3_mismatch.json"
    w_in.write_text(
        json.dumps(
            {
                "problem_id": problem.problem_id,
                "base_sha": base_sha,
                "patch_diff": good_patch,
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
                str(w_in),
                "--problem",
                str(problem_path),
                "--repo",
                str(repo_dir),
                "--backend",
                "docker",
                "--docker-image",
                "demo:latest",
            ]
        )
        == 1
    )
    assert "disagrees" in capsys.readouterr().err

    # N4: payload problem_id disagrees with --problem -> refused.
    g_in = tmp_path / "n4_mismatch.json"
    g_in.write_text(
        json.dumps({"problem_id": "other-problem", "patch_diff": good_patch}),
        encoding="utf-8",
    )
    assert main(["step", "guard", "--input", str(g_in), "--problem", str(problem_path)]) == 1
    assert "problem_id mismatch" in capsys.readouterr().err

    # N5: missing problem in frontier prints clear error.
    assert main(["frontier", "--ledger", str(ledger_dir), "--problem-id", "does-not-exist"]) == 1
    assert "not found in ledger" in capsys.readouterr().err
