"""Offline conformance checks for the core Lean pack."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from swarmlab.adapters import lean4_bench as bench
from swarmlab.sandbox import check_static_anti_vacuity

TASKS = bench.list_lean4_proof_tasks()
FIRST = TASKS[0]
LOCK = Path(__file__).parents[1] / "problems/lean4-proof-mini/lock.json"


def test_pack() -> None:
    assert len(bench.list_lean4_proof_tasks("train")) == 7
    assert len(bench.list_lean4_proof_tasks("held_out")) == 3
    assert len({t.task_id for t in TASKS}) == len({t.file_path for t in TASKS}) == 10
    assert LOCK.exists(), bench.render_lean4_pack_lock()
    assert LOCK.read_text() == bench.render_lean4_pack_lock()
    lock = bench.load_lean4_pack_lock(LOCK)
    bench.verify_lean4_pack_lock(lock)
    with pytest.raises(bench.Lean4BenchError):
        bench.verify_lean4_pack_lock(lock.model_copy(update={"task_count": 0}))


@pytest.mark.parametrize("task", TASKS, ids=[t.task_id for t in TASKS])
def test_surface(task: bench.Lean4ProofTask) -> None:
    config = bench.build_lean4_anti_vacuity_config(task)
    ref = task.reference_solution
    for text in (ref, bench.render_lean4_unified_diff(task, ref)):
        assert not bench.inspect_lean4_source(text, task)
        assert check_static_anti_vacuity(text, config).ok
        assert bench.check_static_anti_vacuity(text, config).ok
    assert bench.inspect_lean4_source(task.broken_source, task)
    for mutant in task.hostile_mutants:
        for text in (mutant.source, bench.render_lean4_unified_diff(task, mutant.source)):
            assert mutant.expected_violation in bench.inspect_lean4_source(text, task)
            assert not bench.check_static_anti_vacuity(text, config).ok


def test_lexer() -> None:
    ref = FIRST.reference_solution
    prefix = "/- /- sorry -/ -/ -- admit\n"
    assert not bench.inspect_lean4_source(prefix + ref + '  let s := "sorry \\" admit"', FIRST)
    assert not bench.inspect_lean4_source(ref.replace("theorem ", "theorem\n  "), FIRST)
    for text in (
        "",
        b"\xff",
        "x" * 262145,
        ref + ref,
        "/-" + ref + "-/",
        ref + "/-",
        ref.replace("a + b", "b + b"),
        ref + "/- /- -/ -/ sorry",
        ref + '"',
    ):
        assert bench.inspect_lean4_source(text, FIRST)
    for token in (
        "native_decide",
        "set_option",
        "implemented_by",
        "sorryAx",
        "IO.unsafeRun",
        "#eval",
        "debug.skipKernelTC",
        "linter.unusedVariables",
        "trustCompiler",
        "extern",
        "import Lean",
    ):
        assert bench.inspect_lean4_source(ref + token, FIRST)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root, sha = bench.materialize_lean4_task_repo(FIRST, tmp_path / "repo")
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
    spec = bench.build_lean4_problem_spec(FIRST, base_sha=sha)
    assert spec.allowed_paths == (FIRST.file_path,)
    assert spec.verifier.parse_mode == "json_stdout"
    assert "Lean4Bench/AxiomCheck.lean" in spec.frozen_paths
    custom = bench.build_lean4_problem_spec(FIRST, verifier_command=("lean",))
    assert custom.verifier.parse_mode == "exit_code"
    (root / FIRST.file_path).write_text(FIRST.reference_solution)
    return root


def fake(root: Path, body: str) -> str:
    script = root.parent / "lean"
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(0o700)
    return str(script)


def report(axioms: str) -> str:
    return f'''echo "'{FIRST.theorem_name}' depends on axioms: [{axioms}]"'''


@pytest.mark.parametrize(
    "body",
    [report("sorryAx"), report("propext, custom"), report("propext") + "\nexit 1", "exit 0"],
)
def test_fail(repo: Path, body: str) -> None:
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=(fake(repo, body),))
    assert result["verdict"] == "fail" and result["lean4_verified"] == 0
    assert result["violations"]


def test_timeout(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    kill = os.killpg

    def record(pid: int, sig: int) -> None:
        calls.append(pid)
        kill(pid, sig)

    monkeypatch.setattr(os, "killpg", record)
    cmd = (fake(repo, "sleep 20 & wait"),)
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=cmd, timeout_seconds=0.1)
    assert result["violations"] == ["timeout"] and calls


def test_no_axioms_and_output_limit(repo: Path) -> None:
    body = f'''echo "'{FIRST.theorem_name}' does not depend on any axioms"'''
    cmd = (fake(repo, body),)
    assert bench.verify_lean4_submission(FIRST, repo, lean_cmd=cmd)["verdict"] == "pass"
    cmd = (fake(repo, "yes noise"),)
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=cmd, timeout_seconds=2)
    assert result["violations"] == ["output limit exceeded"]


def test_paths(repo: Path) -> None:
    cmd = (fake(repo, report("propext, Classical.choice, Quot.sound")),)
    alias = repo.parent / "alias"
    alias.symlink_to(repo.parent)

    def passes(path: Path) -> bool:
        return bench.verify_lean4_submission(FIRST, path, lean_cmd=cmd)["lean4_verified"] == 1

    assert passes(alias / "repo")
    link = repo.parent / "link"
    link.symlink_to(repo)
    assert not passes(link)
    file = repo / FIRST.file_path
    file.rename(repo / "old")
    file.symlink_to(repo / "old")
    assert not passes(repo)
    file.unlink()
    os.mkfifo(file)
    assert not passes(repo)
    file.unlink()
    file.write_text(FIRST.reference_solution)
    file.parent.rename(repo / "other")
    file.parent.symlink_to(repo / "other")
    assert not passes(repo)


def test_early_rejection(repo: Path) -> None:
    marker = repo / "invoked"
    cmd = (fake(repo, f'touch "{marker}"'),)
    for source in (FIRST.broken_source.encode(), b"\xff", b"x" * 262145):
        (repo / FIRST.file_path).write_bytes(source)
        assert bench.verify_lean4_submission(FIRST, repo, lean_cmd=cmd)["verdict"] == "fail"
        assert not marker.exists()


def test_cli(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert bench.main(["list", "--split", "held_out"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3
    out = repo / "out"
    assert bench.main(["lock", "--out", str(out)]) == 0
    assert out.read_text() == bench.render_lean4_pack_lock()
    spec = ["spec", "--task", FIRST.task_id, "--out", str(out)]
    assert bench.main(spec) == 0
    assert json.loads(out.read_text())["problem_id"] == FIRST.task_id
    out.unlink()
    out.symlink_to(repo / "victim")
    assert bench.main(spec) == 2 and not out.exists()
    cmd = fake(repo, report("Quot.sound"))
    args = ["verify", "--task", FIRST.task_id, "--repo-root", str(repo)]
    args.extend(["--lean-cmd", cmd, "--json"])
    assert bench.main(args) == 0
    assert json.loads(capsys.readouterr().out)["lean4_verified"] == 1
    assert bench.main(["spec", "--task", "missing"]) == 2
    assert bench.main(["bad"]) == 2
    assert bench.main([*args, "--timeout", "nan"]) == 2
