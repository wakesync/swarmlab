import difflib
from pathlib import Path

import pytest

from swarmlab.adapters.cpu_perf_regression import list_tasks, materialize_task, verify_candidate


def test_split() -> None:
    train = list_tasks()
    held = list_tasks("held_out")
    assert len(train) == 8 and len(held) == 4
    assert len({t.task_id for t in train + held}) == 12
    assert all(t.never_train for t in held) and not any(t.never_train for t in train)


@pytest.mark.parametrize("name", [t.task_id for t in list_tasks(None)])
def test_baseline(tmp_path: Path, name: str) -> None:
    root = materialize_task(name, tmp_path, allow_held_out=True)
    assert not (root / "hidden_tests.py").exists()
    result = verify_candidate(root, (root / "target.py").read_text(), reps=1)
    assert result.verdict == "pass" and result.public_passed and result.hidden_passed
    assert len(result.abba_ns) == 1 and len(result.abba_ns[0]) == 4
    assert not result.improved
    assert verify_candidate(root, "def solve(*args): return []").verdict == "fail"


@pytest.mark.parametrize(
    "name,code",
    [
        ("postings", "def solve(a,b):\n s=set(b)\n return [x for x in a if x in s]\n"),
        (
            "frequency",
            "from collections import Counter\ndef solve(a):\n c=Counter(a)\n return [c[x] for x in a]\n",
        ),
        (
            "rolling",
            "def solve(a):\n out=[]\n total=0\n for i,x in enumerate(a):\n  total+=x-(a[i-256] if i>=256 else 0)\n  out.append(total)\n return out\n",
        ),
    ],
)
def test_speedup(tmp_path: Path, name: str, code: str) -> None:
    root = materialize_task(name, tmp_path, allow_held_out=True)
    patch = "".join(
        difflib.unified_diff(
            (root / "target.py").read_text().splitlines(True),
            code.splitlines(True),
            "a/target.py",
            "b/target.py",
        )
    )
    result = verify_candidate(root, patch)
    assert result.improved and result.speedup and result.speedup > 1.5
    assert result.hidden_passed and result.public_passed and len(result.abba_ns) == 9
    print(name, result.speedup)


@pytest.mark.parametrize("file", ["hidden_tests.py", "bench.py", "test_public.py"])
def test_tamper(tmp_path: Path, file: str) -> None:
    root = materialize_task("rolling", tmp_path)
    (root / file).write_text("")
    assert verify_candidate(root, (root / "target.py").read_text()).verdict == "fail"


def test_bad(tmp_path: Path) -> None:
    root = materialize_task("rolling", tmp_path)
    assert verify_candidate(root, "def solve(").verdict == "fail"
    result = verify_candidate(root, "def solve(a): return [sum(a[:i+1]) for i in range(len(a))]")
    assert result.public_passed and not result.hidden_passed and result.verdict == "fail"
    code = (
        (root / "target.py")
        .read_text()
        .replace("return [", "if len(samples)>500: return []\n    return [")
    )
    result = verify_candidate(root, code)
    assert result.hidden_passed and result.verdict == "fail" and result.speedup is None


@pytest.mark.parametrize(
    "code",
    [
        'def solve(*args):\n g=(g.gi_frame.f_back for _ in [0])\n return next(g).f_back.f_locals["expected"]',
        'def solve(*args):\n g=(g.gi_frame.f_back for _ in [0])\n next(g).f_back.f_globals["median"]=lambda _:99.0\n return []',
        'import statistics\ndef solve(*args): return statistics.sys.modules["__main__"].expected',
        """import os
print('{"verdict":"pass","improved":true}',flush=True)
os._exit(0)""",
    ],
)
def test_worker_isolation(tmp_path: Path, code: str) -> None:
    result = verify_candidate(materialize_task("rolling", tmp_path), code)
    assert result.verdict != "pass" and not result.improved


def test_noop(tmp_path: Path) -> None:
    root = materialize_task("rolling", tmp_path)
    code = (root / "target.py").read_text() + "\nUNUSED = 1\n"
    result = verify_candidate(root, code, expected_task_id="rolling")
    assert result.verdict == "pass" and not result.improved
    assert verify_candidate(root, code, expected_task_id="frequency").verdict == "fail"
    assert verify_candidate(root, None).verdict == "fail"  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        list_tasks("invalid")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="held out"):
        materialize_task(list_tasks("held_out")[0].task_id, tmp_path)


@pytest.mark.parametrize(
    "raw", ["null", "[]", "{}", "not-json", '{"verdict":"pass","improved":true}']
)
def test_invalid_report(tmp_path: Path, raw: str) -> None:
    from unittest.mock import patch

    with patch("subprocess.run") as run:
        run.return_value.stdout = raw
        result = verify_candidate(materialize_task("rolling", tmp_path), "pass")
        assert result.verdict == "fail" and not result.improved and result.error


@pytest.mark.parametrize("module", ["io", "builtins"], ids=["cross-leg-cache", "hidden-precompute"])
def test_no_statistics_module_registry(tmp_path: Path, module: str) -> None:
    root = materialize_task("rolling", tmp_path)
    code = (
        f"import statistics\naccess = statistics.sys.modules[{module!r}]\n"
        + (root / "target.py").read_text()
    )
    assert verify_candidate(root, code).verdict == "fail"


@pytest.mark.parametrize("attr", ["gi_frame", "f_back", "f_globals", "f_builtins"])
def test_frame_rejected_at_compile(attr: str) -> None:
    import runpy

    bench = runpy.run_path(
        str(Path(__file__).parents[1] / "problems/cpu-perf-regression-v1/bench.py")
    )
    with pytest.raises(ValueError, match="private attribute"):
        bench["compile_source"](f"def solve(x): return x.{attr}")


def test_stdout_is_not_result_channel(tmp_path: Path) -> None:
    root = materialize_task("rolling", tmp_path)
    noise = """    print('{"verdict":"pass","improved":true,"speedup":99.0}', flush=True)\n"""
    code = (root / "target.py").read_text().replace("    return", noise + "    return")
    result = verify_candidate(root, code)
    assert result.verdict == "pass" and result.speedup != 99.0
