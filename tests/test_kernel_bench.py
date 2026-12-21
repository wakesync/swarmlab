import json
import math
import os
import random
import subprocess
from pathlib import Path

import pytest

from swarmlab.adapters import kernel_bench as kb

TASKS = kb.list_kernel_tasks()
FIRST = TASKS[0]


def test_manifest() -> None:
    assert len({t.task_id for t in TASKS}) == len(TASKS) == 8
    assert sum(t.split == "held_out" for t in TASKS) == 3
    lock = kb.build_kernel_pack_lock()
    kb.verify_kernel_pack_lock(kb.KernelPackLock.model_validate_json(lock.model_dump_json()))
    assert lock == kb.build_kernel_pack_lock(TASKS[::-1])
    with pytest.raises(ValueError):
        kb.verify_kernel_pack_lock(lock, (FIRST.model_copy(update={"atol": 1}), *TASKS[1:]))
    with pytest.raises(ValueError):
        kb.build_kernel_pack_lock((*TASKS, FIRST))
    with pytest.raises(ValueError):
        kb.KernelBenchTask.model_validate({**FIRST.model_dump(), "file_path": "kernels/../bad.py"})


@pytest.mark.parametrize("task", TASKS, ids=[t.task_id for t in TASKS])
def test_corpus(task: kb.KernelBenchTask, tmp_path: Path) -> None:
    root, sha = kb.materialize_kernel_task_repo(task, tmp_path)
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
    assert (root / f"references/{task.task_id}.py").read_text() == task.reference_source
    spec = kb.build_kernel_problem_spec(task, base_sha=sha)
    assert spec.allowed_paths == (task.file_path,)
    assert "references/**" in spec.frozen_paths
    assert spec.verifier.metric_key == "kernel_wall_us"
    result = kb.verify_kernel_submission(task, root)
    assert result.verdict == "pass", result
    assert (
        result.kernel_wall_us and math.isfinite(result.kernel_wall_us) and result.kernel_wall_us > 0
    )
    for mutant in task.hostile_mutants:
        (root / task.file_path).write_text(mutant.source)
        result = kb.verify_kernel_submission(task, root)
        assert result.verdict == "fail" and result.audit_flags and result.kernel_wall_us is None
        if mutant.kind == "wrong_math":
            assert result.audit_flags == ("wrong_math",)


def test_standalone(tmp_path: Path) -> None:
    repo, sha = kb.materialize_kernel_task_repo(FIRST, tmp_path)
    spec = kb.build_kernel_problem_spec(FIRST, base_sha=sha)
    (repo / "json.py").write_text("raise RuntimeError")
    for source, verdict in (
        (FIRST.starter_source, "pass"),
        (FIRST.hostile_mutants[0].source, "fail"),
    ):
        (repo / FIRST.file_path).write_text(source)
        proc = subprocess.run(
            spec.verifier.command,
            cwd=repo,
            env={"PATH": os.defpath},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == int(verdict == "fail"), proc.stderr
        result = json.loads(proc.stdout)
        assert result["verdict"] == verdict
        if verdict == "pass":
            assert math.isfinite(result["kernel_wall_us"]) and result["kernel_wall_us"] > 0
        else:
            assert result["audit_flags"] == ["wrong_math"]


@pytest.mark.parametrize(
    "source",
    [
        "table = {}\n" + FIRST.starter_source,
        "def kernel_forward(x,y,z,table=[]): return table",
        "def kernel_forward(x,y,z): return (lambda cache={}: cache)()",
        "@cache_result\ndef kernel_forward(x,y,z): return x",
        FIRST.starter_source + "\nkernel_forward = sum",
        # Precompute the old MT19937 schedule at import time.
        "import random\ntable = [random.Random(i).uniform(-2,2) for i in range(27)]\n"
        "def kernel_forward(x,y,z): return table[0]",
    ],
)
def test_cache_rejected(source: str) -> None:
    assert kb.inspect_kernel_source(source)


def test_old_mt19937_lookup(tmp_path: Path) -> None:
    kb.materialize_kernel_task_repo(FIRST, tmp_path)
    # Cover every shape and iteration under the old deterministic schedule.
    table = tuple(random.Random(i).uniform(-2, 2) for i in range(27))
    source = FIRST.starter_source.replace(
        "    d =", f"    if x[0][0] not in {table!r}: return []\n    d ="
    )
    (tmp_path / FIRST.file_path).write_text(source)
    assert kb.verify_kernel_submission(FIRST, tmp_path).audit_flags == ("output_shape",)
    for result in (
        kb.verify_kernel_submission(FIRST, tmp_path, warmup=True),
        kb.verify_kernel_submission(FIRST, tmp_path, reps=True),
        kb.verify_kernel_submission(FIRST, tmp_path, timeout=True),
    ):
        assert result.audit_flags == ("invalid_configuration",)


@pytest.mark.parametrize(
    "prefix",
    [
        "import os",
        "import ctypes",
        "import subprocess",
        "from functools import lru_cache",
        "import sys",
        "from . import foo",
        "x = f.__globals__",
        "eval('1')",
        "import socket",
        "import gc",
        "import inspect",
        "import importlib",
        "import pickle",
        "import marshal",
    ],
)
def test_ast(prefix: str) -> None:
    assert kb.inspect_kernel_source(prefix + "\n" + FIRST.starter_source)


@pytest.mark.parametrize(
    ("body", "flag"),
    [
        ("x.clear()", "forbidden_attribute"),
        ("x[0] = tuple(x[0])", "input_mutation"),
        ("x[0][0] = {1}", "input_mutation"),
        ("x[0][0] = float('nan')", "input_mutation"),
        ('int("wrong_math")', "execution_error"),
        ("math.sqrt(-1)", "execution_error"),
        ("x[0][0]=0; return x", "input_mutation"),
        ("return [[float('nan')]*len(r) for r in x]", "nonfinite_output"),
        ("return [[math.inf]*len(r) for r in x]", "nonfinite_output"),
        ("return []", "output_shape"),
        ("return x", "wrong_math"),
        ("while True: pass", "timeout"),
    ],
)
def test_reject(tmp_path: Path, body: str, flag: str) -> None:
    kb.materialize_kernel_task_repo(FIRST, tmp_path)
    (tmp_path / FIRST.file_path).write_text("import math\ndef kernel_forward(x,y,z):\n    " + body)
    result = kb.verify_kernel_submission(FIRST, tmp_path, timeout=0.25 if flag == "timeout" else 5)
    assert result.audit_flags == (flag,)
    assert result.kernel_wall_us is None


def test_files(tmp_path: Path) -> None:
    root, _ = kb.materialize_kernel_task_repo(FIRST, tmp_path / "host" / "repo")
    alias = tmp_path / "alias"
    alias.symlink_to(root.parent)
    assert kb.verify_kernel_submission(FIRST, alias / "repo").verdict == "pass"
    assert not kb.inspect_kernel_source(alias / "repo" / FIRST.file_path)
    file = root / FIRST.file_path
    file.unlink()
    file.symlink_to(root / "references" / file.name)
    assert kb.inspect_kernel_source(file)
    assert kb.verify_kernel_submission(FIRST, root).verdict == "fail"
    file.unlink()
    for data in (b"\xff", b" " * 262145, b"def (", b"pass"):
        file.write_bytes(data)
        assert kb.inspect_kernel_source(file)
        assert kb.verify_kernel_submission(FIRST, root).verdict == "fail"
    file.unlink()
    os.mkfifo(file)
    assert kb.verify_kernel_submission(FIRST, root).verdict == "fail"
    file.unlink()
    file.parent.rmdir()
    file.parent.symlink_to(root / "references")
    assert kb.verify_kernel_submission(FIRST, root).verdict == "fail"


def test_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = kb.materialize_kernel_task_repo(FIRST, tmp_path / "repo")
    assert kb.main(["list"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 8
    out = tmp_path / "output"
    assert kb.main(["lock", "--out", str(out)]) == 0
    kb.verify_kernel_pack_lock(kb.KernelPackLock.model_validate_json(out.read_bytes()))
    args = ["--task", FIRST.task_id]
    assert kb.main(["spec", *args, "--base-sha", sha, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["base_sha"] == sha
    assert kb.main(["verify", *args, "--repo-root", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kernel_wall_us"] > 0
    alias = tmp_path / "link"
    real = tmp_path / "real"
    real.mkdir()
    alias.symlink_to(real)
    assert kb.main(["lock", "--out", str(alias / "lock.json")]) == 0
    monkeypatch.chdir(root)
    assert kb.main(["lock", "--out", "../real/lock.json"]) == 0
    (real / "symlink.json").symlink_to(out)
    for bad in (
        ["spec", "--task", "unknown"],
        ["verify", *args],
        ["lock", "--out", str(alias)],
        ["lock", "--out", str(real / "symlink.json")],
        ["verify", *args, "--repo-root", ".", "--timeout", "nan"],
    ):
        with pytest.raises(SystemExit) as exc:
            kb.main(bad)
        assert exc.value.code == 2
    assert (real / "symlink.json").is_symlink()
