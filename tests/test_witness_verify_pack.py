"""Pack replay of the performance packs. Every submission here is a trusted fixture."""

import difflib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import rust_perf_pack as rust
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.rlvr import distill as d
from test_algo_opt_pack import _OPT_INVERSION_RANK

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/witness_verify_pack.py"
ALGO, RUST = "algo-opt-pack-v1", "rust-perf-pack-v1"
ATTEMPT = "a" * 20


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("witness_verify_pack", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


w = _load()


def diff(name: str, old: str, new: str) -> str:
    lines = (old.splitlines(keepends=True), new.splitlines(keepends=True))
    return "".join(difflib.unified_diff(*lines, f"a/{name}", f"b/{name}"))


def target(pack: str, task: str, name: str) -> str:
    return (ROOT / "problems" / pack / task / name).read_text()


def rust_diff(task: str) -> str:
    return diff("target.rs", target(RUST, task, "target.rs"), target(RUST, task, "reference.rs"))


def guest(tmp_path: Path, pack: str, task: str, submission: str, path: str) -> Any:
    """Run the guest program as ``local`` does, but with a chosen PATH."""
    return subprocess.run(
        [sys.executable, "-IBS", "-c", w._PERF_GUEST, str(ROOT / "src/swarmlab/adapters"), pack],
        cwd=tmp_path,
        env={"PATH": path},
        input=json.dumps([task, submission]),
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )


def row(problem: str, change: str) -> dict[str, Any]:
    return dict(
        problem_id=problem,
        attempt_id=ATTEMPT,
        diff=change,
        messages=[dict(role="assistant", content=f"```diff\n{change}```")],
    )


def cli(tmp_path: Path, rows: list[dict[str, Any]], *extra: str) -> Any:
    source = tmp_path / "attempts.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(source), "--out", str(tmp_path / "out"), *extra],
        text=True,
        capture_output=True,
        check=False,
    )


DEV = ("--allow-local-dev-sandbox-reason", "trusted fixture")


def test_algo_replay_from_the_command_line(tmp_path: Path) -> None:
    base = target(ALGO, "suffix_match", "target.py")
    comment = diff("target.py", base, base + "# same code\n")
    broken = diff("target.py", base, base + "def solve(*args):\n    return []\n")
    rows = [row(f"{ALGO}:suffix_match", change) for change in (comment, broken)]
    done = cli(tmp_path, rows, *DEV)
    assert done.returncode == 0, done.stderr
    same, wrong = (json.loads(line) for line in (tmp_path / "out").read_text().splitlines())
    # Correct but not faster is no improvement, whatever the clock said.
    assert (same["verdict"], wrong["verdict"]) == ("fail", "fail")
    assert same["metrics"]["speedup"] > 0 and wrong["metrics"] == {}
    assert same["security_acceptance"] is False and same["patch_sha256"] == sha256_text(comment)


@pytest.mark.parametrize("pack", [ALGO, RUST])
@pytest.mark.parametrize("kind", ["held_out", "unknown"])
def test_only_train_tasks_are_replayed(tmp_path: Path, pack: str, kind: str) -> None:
    tasks = json.loads((ROOT / "problems" / pack / "manifest.json").read_text())["tasks"]
    held = next(t["task_id"] for t in tasks if t["never_train"])
    name = "target.py" if pack == ALGO else "target.rs"
    task = held if kind == "held_out" else "no_such_task"
    done = cli(tmp_path, [row(f"{pack}:{task}", f"--- a/{name}\n+++ b/{name}\n")], *DEV)
    assert done.returncode == 2 and not (tmp_path / "out").exists()
    # The guest itself refuses, not only a missing compiler on this host.
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("rustc", "cc"):
        (tools / tool).write_text("#!/bin/sh\n")
        (tools / tool).chmod(0o755)
    direct = guest(tmp_path, w.PACKS[pack][0], task, "x", str(tools))
    assert direct.returncode == 1 and direct.stdout == ""
    assert "ValueError: " in direct.stderr


def test_rust_without_a_toolchain_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "bin"
    empty.mkdir()
    done = guest(tmp_path, "rust", "dot", target(RUST, "dot", "target.rs"), str(empty))
    assert (done.returncode, done.stdout) == (w.NO_TOOLCHAIN, "")
    with patch("subprocess.run", return_value=done), pytest.raises(w.MissingToolchain):
        w.local(f"{RUST}:dot", ATTEMPT, rust_diff("dot"), None)
    with patch("subprocess.run", return_value=done), pytest.raises(SystemExit) as error:
        source = tmp_path / "rows"
        source.write_text(json.dumps(row(f"{RUST}:dot", rust_diff("dot"))) + "\n")
        with patch.object(sys, "argv", ["x", str(source), "--out", str(tmp_path / "out")]):
            w.main()
    assert error.value.code == 2 and not (tmp_path / "out").exists()


@pytest.mark.skipif(not (shutil.which("rustc") and shutil.which("cc")), reason="needs rustc")
def test_rust_guest_grades_the_patched_file(tmp_path: Path) -> None:
    path = os.environ["PATH"]
    seeds: set[int] = set()
    for i, (code, passed) in enumerate(
        (
            (w.rust_source("dot", rust_diff("dot")), True),
            (target(RUST, "dot", "target.rs"), False),
            ("pub fn solve(a: &[u32]) -> Vec<u32> { vec![0; a.len()] }\n", False),
            ("", False),
        )
    ):
        work = tmp_path / str(i)
        work.mkdir()
        done = guest(work, "rust", "dot", code, path)
        assert done.returncode == 0, done.stderr
        verdict, measured = map(json.loads, done.stdout.splitlines())
        assert verdict is passed
        seeds.add(measured["seed"])
        assert ("speedup" in measured) is (i < 2)
    assert len(seeds) == 4
    # rustc exits with 1 for a bad program and for a full disk, so this proves nothing.
    work = tmp_path / "compile"
    work.mkdir()
    done = guest(work, "rust", "dot", "pub fn solve(a: &[u32]) -> Vec<u32> { a }", path)
    assert (done.returncode, done.stdout) == (w.NO_GRADE, "")


def test_rust_source_is_the_patched_target() -> None:
    change = rust_diff("dot")
    assert w.rust_source("dot", change) == target(RUST, "dot", "reference.rs")
    for bad in (
        change.replace("target.rs", "bench.rs"),
        change.replace("@@ -", "@@ -9", 1),
        change[: len(change) // 2],
        change + change,
    ):
        assert w.rust_source("dot", bad) == ""


def stub_guest(tmp_path: Path, pack: str, *results: dict[str, Any]) -> Any:
    """Run the guest program over an adapter that returns ``results`` in turn."""
    stub = (
        "from types import SimpleNamespace\n"
        f"results = iter({results!r})\n"
        "def materialize_task(task, repo):\n"
        "    repo.mkdir()\n"
        "    for name in ('target.py', 'target.rs'): (repo / name).write_text('base')\n"
        "    return repo\n"
        "def verify_candidate(repo, source, **options):\n"
        "    return SimpleNamespace(seed=options.get('seed'), **next(results))\n"
    )
    for name in ("algo_opt_pack", "rust_perf_pack"):
        (tmp_path / f"{name}.py").write_text(stub)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("rustc", "cc"):
        (tools / name).write_text("#!/bin/sh\n")
        (tools / name).chmod(0o755)
    return subprocess.run(
        [sys.executable, "-IBS", "-c", w._PERF_GUEST, str(tmp_path), pack],
        cwd=tmp_path,
        env={"PATH": str(tools)},
        input=json.dumps(["task", "submission"]),
        text=True,
        capture_output=True,
        check=False,
    )


def result(
    verdict: str, hidden: bool, conclusive: bool, error: str = "", public: bool = True
) -> dict[str, Any]:
    speed = 1.0 if verdict == "pass" else None
    return dict(
        verdict=verdict,
        public_passed=public,
        hidden_passed=hidden,
        conclusive=conclusive,
        error=error,
        improved=False,
        speedup=speed,
    )


COMPLETED = result("pass", True, True)
WRONG = result("fail", False, True, "wrong")
BROKEN = result("fail", True, False, "worker failure")
# How the algo worker reports both a wrong answer and a failed launch in the public tests.
PUBLIC = result("fail", False, True, public=False)


@pytest.mark.parametrize("pack", ["algo", "rust"])
@pytest.mark.parametrize(
    "results",
    [
        pytest.param((BROKEN, BROKEN), id="both-timing-workers-failed"),
        pytest.param((BROKEN, COMPLETED), id="only-the-baseline-recovered"),
        pytest.param((WRONG, BROKEN), id="baseline-not-measured"),
        pytest.param((WRONG, WRONG), id="baseline-fails"),
    ],
)
def test_inconclusive_runs_give_no_grade(
    tmp_path: Path, pack: str, results: tuple[dict[str, Any], ...]
) -> None:
    done = stub_guest(tmp_path, pack, *results)
    assert (done.returncode, done.stdout) == (w.NO_GRADE, "")
    assert done.stderr.strip()


@pytest.mark.parametrize("pack", ["algo", "rust"])
def test_conclusive_runs_are_graded(tmp_path: Path, pack: str) -> None:
    """A wrong answer beside a good baseline, and a completed run without the speedup."""
    for i, results in enumerate(((WRONG, COMPLETED), (COMPLETED,))):
        work = tmp_path / str(i)
        work.mkdir()
        done = stub_guest(work, pack, *results)
        assert done.returncode == 0 and done.stdout.startswith("false\n"), done.stderr


@pytest.mark.parametrize(
    ("results", "code"),
    [
        ((PUBLIC, PUBLIC, COMPLETED), 0),
        ((PUBLIC, COMPLETED), w.NO_GRADE),
        # The public tests pass on the repeat, whatever happens after them.
        ((PUBLIC, WRONG), w.NO_GRADE),
        ((PUBLIC, BROKEN), w.NO_GRADE),
        ((PUBLIC, result("fail", False, False, "worker failure", public=False)), w.NO_GRADE),
        ((PUBLIC, PUBLIC, BROKEN), w.NO_GRADE),
    ],
)
def test_algo_public_failure_must_repeat(
    tmp_path: Path, results: tuple[dict[str, Any], ...], code: int
) -> None:
    done = stub_guest(tmp_path, "algo", *results)
    assert (done.returncode, done.stdout) == (code, "" if code else "false\n{}\n"), done.stderr


# Fails the first process launch of the real worker, which is in the public tests.
FAILED_LAUNCH = """
import runpy, subprocess, sys
sys.argv = sys.argv[1:]
real = subprocess.Popen
def fail_once(*args, **kwargs):
    subprocess.Popen = real
    raise BlockingIOError(11, 'Resource temporarily unavailable')
subprocess.Popen = fail_once
runpy.run_path(sys.argv[0], run_name='__main__')
"""


@pytest.mark.parametrize(
    ("correct", "faults", "code", "stdout"),
    [
        (True, 0, 0, "true"),
        (True, 1, w.NO_GRADE, ""),
        # The accepted limit: two failed launches in a row look like a wrong answer.
        (True, 2, 0, "false"),
        (False, 0, 0, "false"),
        (False, 1, 0, "false"),
    ],
)
def test_failed_launch_in_the_public_tests(
    tmp_path: Path, correct: bool, faults: int, code: int, stdout: str
) -> None:
    task = "inversion_rank"
    base = target(ALGO, task, "target.py")
    answer = _OPT_INVERSION_RANK if correct else base + "def solve(*args):\n    return [-1]\n"
    inject = (
        "    import algo_opt_pack as pack\n"
        f"    faults, real = [None] * {faults}, pack._run_bench\n"
        "    def run_bench(cmd, *args, **kwargs):\n"
        f"        if faults: faults.pop(); cmd = cmd[:2] + ['-c', {FAILED_LAUNCH!r}] + cmd[2:]\n"
        "        return real(cmd, *args, **kwargs)\n"
        "    pack._run_bench = run_bench\n"
    )
    script = w._PERF_GUEST.replace("    import algo_opt_pack as pack\n", inject)
    assert script != w._PERF_GUEST
    with patch.object(w, "_PERF_GUEST", script):
        done = guest(tmp_path, "algo", task, diff("target.py", base, answer), os.defpath)
    assert (done.returncode, done.stdout.partition("\n")[0]) == (code, stdout), done.stderr


@pytest.mark.parametrize(
    ("public", "hidden", "error", "conclusive"),
    [
        (False, False, "", True),
        (True, False, "", True),
        (False, False, "worker failure", False),
        # A crash in a hidden case, of the submission or of the worker.
        (True, False, "worker failure", False),
        # Wrong output on a timed workload, or a baseline too fast to time.
        (True, True, "", False),
        (True, True, "worker failure", False),
    ],
)
def test_algo_worker_states(
    tmp_path: Path, public: bool, hidden: bool, error: str, conclusive: bool
) -> None:
    repo = algo.materialize_task("suffix_match", tmp_path / "repo")
    report = dict(
        verdict="fail",
        public_passed=public,
        hidden_passed=hidden,
        improved=False,
        abba_ns=[],
        seeds=[],
        speedup=None,
        error=error,
    )
    with patch.object(algo, "_run_bench", return_value=json.dumps(report)):
        assert algo.verify_candidate(repo, "x = 1").conclusive is conclusive


def test_algo_adapter_states(tmp_path: Path) -> None:
    repo = algo.materialize_task("suffix_match", tmp_path / "repo")
    bad_patch = "--- a/target.py\n+++ b/target.py\n@@ -1 +1 @@\n-no such line\n+x\n"
    for refused in (bad_patch, " ", "#" * (algo.MAX_CANDIDATE_BYTES + 1)):
        assert algo.verify_candidate(repo, refused).conclusive
    with patch.object(algo, "_run_bench", side_effect=subprocess.TimeoutExpired("x", 1)):
        assert not algo.verify_candidate(repo, "x = 1").conclusive
    with patch.object(algo, "_run_bench", return_value="{}"):
        assert not algo.verify_candidate(repo, "x = 1").conclusive


def test_rust_adapter_states(tmp_path: Path) -> None:
    repo = rust.materialize_task("dot", tmp_path / "repo")
    code = target(RUST, "dot", "target.rs")

    def grade(source: str) -> bool:
        return rust.verify_candidate(repo, source, 1, expected_task_id="dot", seed=5).conclusive

    assert grade("use core::mem;") and grade("")
    for output, conclusive in (
        ("public", True),
        ("hidden", True),
        ("workload", True),
        ("9\n9\n9\n9", True),
        ("9\n9", False),
        ("", False),
    ):
        with patch.object(rust, "_run", return_value=output):
            assert grade(code) is conclusive
    for broken in (
        rust._ToolchainError("missing rustc"),
        OSError(),
        subprocess.TimeoutExpired("x", 1),
        subprocess.CalledProcessError(1, "x"),
    ):
        with patch.object(rust, "_run", side_effect=broken):
            assert not grade(code)


def test_one_row_without_a_grade_keeps_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    problem = f"{ALGO}:suffix_match"
    base = target(ALGO, "suffix_match", "target.py")
    outcomes: list[Any] = [
        (0, 'true\n{"speedup": 2.0}\n', ""),
        (w.NO_GRADE, "", "worker failure\n"),
        (0, "false\n{}\n", ""),
        subprocess.TimeoutExpired("guest", 120),
        # What the guest of the two older packs does with infra_error.
        (1, "", "Traceback\nRuntimeError: OSError: the pinned baseline fails as well\n"),
        # bwrap reports a guest killed by SIGKILL as 128 + 9.
        (137, "", ""),
        (0, 'true\n{"speedup": 2.0}\n', ""),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(len(outcomes)):
        rows.append(row(problem, diff("target.py", base, base + f"# {i}\n")))
        rows[i]["attempt_id"] = f"attempt-{i}-" + "x" * 16
    rows[4]["problem_id"] = "cpu-perf-regression-v1:postings"
    outcomes = [
        o if isinstance(o, Exception) else subprocess.CompletedProcess("guest", *o)
        for o in outcomes
    ]
    source, out = tmp_path / "rows", tmp_path / "out"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with (
        patch("subprocess.run", side_effect=outcomes),
        patch.object(sys, "argv", ["x", str(source), "--out", str(out)]),
    ):
        assert w.main() == 1
    receipts = d.read_rows(out)
    ids = [r["attempt_id"] for r in rows]
    assert [(r["attempt_id"], r["verdict"]) for r in receipts] == [
        (ids[0], "pass"),
        (ids[2], "fail"),
        (ids[6], "pass"),
    ]
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 4 and all(line.startswith("NO GRADE: ") for line in lines)
    assert all(ids[i] in line for i, line in zip((1, 3, 4, 5), lines, strict=True))
    # The reader takes a missing receipt as not verified, even if the row claims otherwise.
    claimed = [{**r, "witness_verified": True} for r in rows]
    attested = d.attest_witness_receipts(claimed, out)
    assert [r["witness_verified"] for r in attested] == [True] + [False] * 5 + [True]


@pytest.mark.parametrize("stderr", ["bwrap: No permissions\n", "ValueError: held out\n"])
def test_a_refusal_still_stops_the_whole_file(tmp_path: Path, stderr: str) -> None:
    source = tmp_path / "rows"
    source.write_text(json.dumps(row(f"{ALGO}:suffix_match", "--- a/target.py\n")) + "\n")
    done = subprocess.CompletedProcess("guest", 1, "", stderr)
    with (
        patch("subprocess.run", return_value=done),
        patch.object(sys, "argv", ["x", str(source), "--out", str(tmp_path / "out")]),
        pytest.raises(SystemExit) as error,
    ):
        w.main()
    assert error.value.code == 2 and not (tmp_path / "out").exists()


@pytest.mark.parametrize(("pack", "module"), [(ALGO, "algo_opt_pack"), (RUST, "rust_perf_pack")])
def test_jail_layout_and_receipt(pack: str, module: str) -> None:
    task = "suffix_match" if pack == ALGO else "dot"
    change = rust_diff("dot") if pack == RUST else "--- a/target.py\n+++ b/target.py\n"
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = 'true\n{"speedup": 2.5}\n'
        run.return_value.stderr = ""
        receipt = w.local(f"{pack}:{task}", ATTEMPT, change, None)
        cmd = run.call_args.args[0]
        sent = json.loads(run.call_args.kwargs["input"])
        for bad in ("true\n", "maybe\n{}\n"):
            run.return_value.stdout = bad
            with pytest.raises(ValueError, match="invalid pack result"):
                w.local(f"{pack}:{task}", ATTEMPT, change, None)
    assert cmd[0] == "/usr/bin/bwrap" and "--unshare-all" in cmd
    assert f"/app/src/swarmlab/adapters/{module}.py" in cmd
    assert ("/proc" in cmd) is ("/etc/alternatives" in cmd) is (pack == RUST)
    assert sent == [task, w.rust_source("dot", change) if pack == RUST else change]
    assert receipt.verdict == "pass" and receipt.metrics == {"speedup": 2.5}
    assert receipt.sandbox_kind == "bwrap" and receipt_id_matches_content(receipt)
    # The receipt names the diff in the row, not the file made from it.
    assert receipt.patch_sha256 == sha256_text(change)


@pytest.mark.parametrize("index", ["", "index abc1234..def5678 100644\n", "index abc..def\n"])
def test_git_rust_header(index: str) -> None:
    header = "diff --git a/target.rs b/target.rs\n"
    change = rust_diff("dot")
    full = header + index + change
    with patch(
        "subprocess.run", return_value=subprocess.CompletedProcess("guest", 0, "true\n{}\n", "")
    ) as run:
        receipt = w.local(f"{RUST}:dot", ATTEMPT, full, None)
        assert json.loads(run.call_args.kwargs["input"])[1] == target(RUST, "dot", "reference.rs")
        assert receipt.patch_sha256 == sha256_text(full)
    for bad in (
        full.replace("a/target.rs", "a/other.rs", 1),
        header + "rename from other.rs\n" + change,
        header + "old mode 100644\nnew mode 100755\n" + change,
        full + full,
        full + change,
    ):
        assert w.rust_source("dot", bad) == ""


@pytest.mark.parametrize("verdict", ["timeout", "error", "rejected_hostile", "rejected_vacuous"])
def test_remote_verdict(verdict: str) -> None:
    problem, change = f"{RUST}:dot", rust_diff("dot")
    with patch(
        "subprocess.run", return_value=subprocess.CompletedProcess("guest", 0, "false\n{}\n", "")
    ):
        draft = w.local(problem, ATTEMPT, change, None).model_copy(
            update=dict(
                verdict=w.Verdict(verdict),
                sandbox_kind=w.SandboxKind.OPENSWARM_FIRECRACKER,
                security_acceptance=True,
            )
        )
    receipt = draft.model_copy(update=dict(receipt_id=w.compute_receipt_id(draft)))
    with patch("http.client.HTTPSConnection") as conn:
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = receipt.model_dump_json().encode()
        url = "https://example.invalid"
        with pytest.raises(ValueError, match="untrusted"):
            w.remote(url, problem, ATTEMPT, change + "\n")
        if verdict in ("timeout", "error"):
            with pytest.raises(w.NoGrade):
                w.remote(url, problem, ATTEMPT, change)
        else:
            assert w.remote(url, problem, ATTEMPT, change) == receipt


@pytest.mark.parametrize("fault", ["space", "exception", "existing", "symlink"])
def test_atomic_receipts(tmp_path: Path, fault: str) -> None:
    source, out = tmp_path / "rows", tmp_path / "out"
    source.write_text(json.dumps(row(f"{RUST}:dot", rust_diff("dot"))) + "\n")
    if fault == "existing":
        out.write_text("keep")
    if fault == "symlink":
        out.symlink_to(tmp_path / "missing")
    before = set(tmp_path.iterdir())
    with (
        patch.object(sys, "argv", ["x", str(source), "--out", str(out)]),
        patch(
            "subprocess.run", return_value=subprocess.CompletedProcess("guest", 0, "true\n{}\n", "")
        ),
        patch(
            "os.fsync",
            side_effect={"space": OSError(28, "full"), "exception": RuntimeError()}.get(fault),
        ),
        pytest.raises(RuntimeError if fault == "exception" else SystemExit),
    ):
        w.main()
    assert set(tmp_path.iterdir()) == before
    if fault == "existing":
        assert out.read_text() == "keep"
    if fault == "symlink":
        assert out.is_symlink()


@pytest.mark.parametrize(("mask", "mode"), [(0o002, 0o664), (0o022, 0o644)])
def test_receipt_umask(tmp_path: Path, mask: int, mode: int) -> None:
    source, out = tmp_path / "rows", tmp_path / "out"
    source.write_text(json.dumps(row(f"{RUST}:dot", rust_diff("dot"))) + "\n")
    with (
        patch.object(sys, "argv", ["x", str(source), "--out", str(out)]),
        patch(
            "subprocess.run", return_value=subprocess.CompletedProcess("guest", 0, "true\n{}\n", "")
        ),
    ):
        old = os.umask(mask)
        try:
            assert w.main() == 0
        finally:
            os.umask(old)
    assert out.stat().st_mode & 0o777 == mode
