"""Offline conformance checks for the core Lean pack."""

import json
import os
import shutil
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
    assert not bench.inspect_lean4_source(prefix + ref + " -- 'a' \"sorry\"", FIRST)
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


def test_literals_and_commands() -> None:
    ref = FIRST.reference_solution
    for char in ("'\"'", r"'\''", r"'\\'", r"'\n'", r"'\x41'", r"'\u0041'"):
        assert bench.inspect_lean4_source(ref + char, FIRST) == ("char_literal_forbidden",)
    for bad in ("'", "'ab'", r"'\x1'", r"'\q'", "«_/-» sorry «_-/»", "«--» sorry"):
        assert bench.inspect_lean4_source(ref + bad, FIRST)
    for raw in ('r"\\"\n#eval', 'r#"abc"#', 'r##"abc"##'):
        assert "string_literal_forbidden" in bench.inspect_lean4_source(ref + raw, FIRST)
    for prefix in ("s", "m"):
        source = ref + prefix + '!"{(by sorry : Nat)}"'
        assert "string_literal_forbidden" in bench.inspect_lean4_source(source, FIRST)
    assert "attribute_annotation_forbidden" in bench.inspect_lean4_source(
        ref + "@[init evil]", FIRST
    )
    commands = (
        "infixl infixr ofReduceBool reduceBool ofReduceNat reduceNat unsafeCast dbg_trace "
        "command_elab term_elab builtin_init init csimp namespace section end open variable "
        "def abbrev lemma example instance class structure inductive mutual private protected "
        "noncomputable local scoped export register_tactic_tag init_quot simproc dsimproc "
        "simproc_decl dsimproc_decl builtin_simproc builtin_dsimproc builtin_simproc_decl "
        "builtin_dsimproc_decl add_decl_doc binder_predicate tactic_extension "
        "declare_simp_like_tactic unif_hint by_elab panic"
    )
    for token in commands.split():
        assert token in bench.inspect_lean4_source(ref + token + " extra", FIRST)


PRIMED = "/- /- sorry -/ -/\n" + FIRST.reference_solution.replace(
    "exact Nat.add_comm a b", "have ih' := Nat.add_comm a b\n  exact ih'"
)


def lexer_cases() -> list[tuple[str, str]]:
    ref = FIRST.reference_solution
    num_ref = ref.replace("exact Nat.add_comm a b", "exact (fun _ => Nat.add_comm a b) 0")
    cases = [
        (ref + "/-/-/\naxiom cheat : False\n-- -/ -/\n", "axiom"),
        (ref + "/--/", "doc_comment_forbidden"),
        (ref + "/-!-/\naxiom cheat : False", "doc_comment_forbidden"),
        (ref + "/-! -- /-\n-/\n#eval 1\n-- -/\n", "doc_comment_forbidden"),
        (ref + "/-- -- /-\n-/\ndef smuggled : Nat := 1\n-- -/\n", "doc_comment_forbidden"),
        (ref + "/-! /-/- -/\n-/\ndef smuggled_ws : Nat := 1\n-- -/\n", "doc_comment_forbidden"),
        (num_ref.rstrip("\n") + "axiom cheat : False\n", "axiom"),
        (num_ref.rstrip("\n") + "theorem zz : True := trivial\n", "theorem_signature"),
        (num_ref.rstrip("\n") + "set_option pp.all true in def zz := 1\n", "set_option"),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 0b1axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 0o1axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 0x1ftheorem zz : True := trivial",
            ),
            "theorem_signature",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 0x1_ftheorem zz : True := trivial",
            ),
            "theorem_signature",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 0x1initialize pure ()",
            ),
            "initialize",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 1e0axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 1.0e0axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun (_ : Float) => Nat.add_comm a b) 1.e0axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun (_ : Float) => Nat.add_comm a b) 1.E0axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun (_ : Float) => Nat.add_comm a b) 1.e0initialize pure ()",
            ),
            "initialize",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun (_ : Float) (_ : Char) => Nat.add_comm a b) 1.e0'a'",
            ),
            "char_literal_forbidden",
        ),
        (
            ref.replace(
                "exact Nat.add_comm a b",
                "exact (fun _ => Nat.add_comm a b) 1_0axiom cheat : False",
            ),
            "axiom",
        ),
        (
            ref.replace("exact Nat.add_comm a b", "exact (fun _ => Nat.add_comm a b) 0b1'a'"),
            "char_literal_forbidden",
        ),
        (
            ref.replace("exact Nat.add_comm a b", "exact Nat.add_comm a b\nλaxiom cheat : False"),
            "axiom",
        ),
        (ref + "-/", "unmatched_comment_close"),
        (ref + "'a'", "char_literal_forbidden"),
        (ref + '"sorry"', "string_literal_forbidden"),
    ]
    for prefix in ("λ", "1", "0"):
        proof = f"first | exact Nat.add_comm a b | exact ({prefix}'\"' => (0:Nat))\n#eval 1\n-- \""
        cases.append((ref.replace("exact Nat.add_comm a b", proof), "char_literal_forbidden"))
    for literal in (
        's! "{(by sorry : Nat)}"',
        'f! "{dbg_trace 1; 0}"',
        's! /- c -/ "{(by sorry : Nat)}"',
        's!\n"{dbg_trace 1; 0}"',
    ):
        cases.append((ref + "  let _ := " + literal, "string_literal_forbidden"))
    return cases


def test_lexer_boundaries() -> None:
    assert "ih'" in PRIMED and not bench.inspect_lean4_source(PRIMED, FIRST)
    for source, reason in lexer_cases():
        assert bench.inspect_lean4_source(source, FIRST) == (reason,), source


def test_exhausted_budget(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    run = Mock()
    monkeypatch.setattr(bench, "_run", run)
    monkeypatch.setattr(bench.time, "monotonic", Mock(side_effect=[0, 1]))
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=("lean",), timeout_seconds=1)
    assert result["violations"] == ["timeout"]
    run.assert_called_once()


def test_standalone(repo: Path) -> None:
    script = fake(
        repo,
        """set -eu
if [ "$1" = -o ]; then
    ! grep -q '#print' "$3" || exit 1
    touch "$2"
    exit 0
fi
test -f "$LEAN_PATH/Lean4Bench/Task01.olean"
grep -q '^import Lean4Bench.Task01' "$1"
echo 'info: Lake' >&2
"""
        + report("propext"),
    )
    command = bench.build_lean4_problem_spec(FIRST, lean_cmd=(script,)).verifier.command
    for source, code in ((FIRST.reference_solution, 0), (FIRST.hostile_mutants[0].source, 1)):
        (repo / FIRST.file_path).write_text(source)
        run = subprocess.run(command, cwd=repo, env={"PATH": os.defpath}, capture_output=True)
        assert run.returncode == code and not run.stderr, run.stderr
        assert json.loads(run.stdout)["lean4_verified"] == 1 - code


def test_diagnostics(repo: Path) -> None:
    for body in (
        report("propext") + " >&2",
        "echo warning: >&2\n" + report("propext"),
        "echo error:\n" + report("propext"),
        "yes noise >&2",
        report("propext") + "\n" + report("propext"),
    ):
        cmd = (fake(repo, body),)
        assert bench.verify_lean4_submission(FIRST, repo, lean_cmd=cmd)["verdict"] == "fail"
    with pytest.raises(bench.Lean4BenchError):
        bench.verify_lean4_submission(FIRST, repo, timeout_seconds=True)
    alias = repo.parent / "alias"
    alias.symlink_to(repo)
    assert bench.main(["lock", "--out", str(alias / "lock.json")]) == 0
    bench.verify_lean4_pack_lock(bench.load_lean4_pack_lock(repo / "lock.json"))


def tool(name: str) -> str:
    path = shutil.which(name) or str(Path.home() / ".elan/bin" / name)
    if not Path(path).is_file():
        pytest.skip(f"{name} not installed")
    return path


def test_real_lean(repo: Path) -> None:
    lean = tool("lean")
    assert "version 4.14.0" in subprocess.check_output([lean, "--version"], cwd=repo, text=True)
    for task in TASKS:
        (repo / task.file_path).write_text(task.reference_solution)
        result = bench.verify_lean4_submission(task, repo, lean_cmd=(lean,))
        assert result["verdict"] == "pass", (task.task_id, result)
    subprocess.run(
        bench.build_lean4_problem_spec(FIRST).verifier.command,
        cwd=repo,
        env={"PATH": os.defpath},
        check=True,
    )
    (repo / FIRST.file_path).write_text(PRIMED)
    assert bench.verify_lean4_submission(FIRST, repo, lean_cmd=(lean,))["verdict"] == "pass"
    for source, reason in lexer_cases():
        (repo / FIRST.file_path).write_text(source)
        result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=(lean,))
        assert result["violations"] == [reason], source
    bad = FIRST.reference_solution + '«_/-» native_decide macro "#print" «_-/»'
    (repo / FIRST.file_path).write_text(bad)
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=(lean,))
    assert result["violations"] == ["escaped_identifier_forbidden"]


def test_real_lake(repo: Path) -> None:
    lake = tool("lake")
    result = bench.verify_lean4_submission(FIRST, repo, lean_cmd=(lake, "env", "lean"))
    assert result["verdict"] == "pass", result
    subprocess.run([lake, "build"], cwd=repo, check=True)
