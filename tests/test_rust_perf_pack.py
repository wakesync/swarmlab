"""Offline integration: real rustc, independent implementations and ABBA rows."""

import copy
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.adapters import rust_perf_pack as pack

PACK = Path(__file__).resolve().parents[1] / "problems" / "rust-perf-pack-v1"
_NULL_RUNS = 5


def _why(result: pack.Result) -> str:
    """Say why a grade is not the expected one, without any task source."""
    text = (
        f"verdict={result.verdict} conclusive={result.conclusive} public={result.public_passed} "
        f"hidden={result.hidden_passed} improved={result.improved} speedup={result.speedup} "
        f"error={result.error!r} detail={result.detail!r}"
    )
    return text[:600]


def _sealed[**P, R](call: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Make a call that gets held-out source. A traceback would print its arguments."""
    try:
        return call(*args, **kwargs)
    except Exception as exc:
        message = pack._describe(exc)
    # Outside the handler, because pytest also prints the text of an exception in the context.
    pytest.fail(f"unexpected {message}", pytrace=False)


# Edits of the kernels: the task, the file and each text with its replacement. A failing test shows
# its decorators, its arguments and its own code, so tests may name only the key of an edit.
_WRONG_EDITS = {
    "quotients-1": (
        "quotients",
        "target",
        [
            (
                "a[1..].iter().map(|x| x / d)",
                "let inv=1.0/d as f64; a[1..].iter().map(|&x| (x as f64*inv) as u32)",
            )
        ],
    ),
    "quotients-2": (
        "quotients",
        "target",
        [("a[0] | 1", "if a[0]>4000000000 {a[0]} else {a[0]|1}")],
    ),
    "runs": ("runs", "reference", [("(i - s) as u32;", "(i - s) as u8 as u32;")]),
    "dot": (
        "dot",
        "target",
        [
            (
                "s = (s + x as u64 * y as u64) % 2013265921;",
                "s += (x as u64*y as u64)%2013265921; if s>2013265921 {s-=2013265921;}",
            )
        ],
    ),
    "frames-wrong": ("frames", "reference", [("carry += 8;", "carry=(carry+8)&255;")]),
    "scan": (
        "scan",
        "target",
        [
            (
                "s = (s + x as u64) % 2013265921;",
                "s += x as u64; while s>2013265921 {s-=2013265921;}",
            )
        ],
    ),
    "dense_rank": (
        "dense_rank",
        "reference",
        [("pair as u32 as usize", "pair as u32 as usize & 32767")],
    ),
    "records-wrong": ("records", "target", [("i + n > a.len()", "i + n >= a.len()")]),
    "buckets": (
        "buckets",
        "target",
        [("occupied[i] = 1;", "occupied[i] = (i<256 || buckets[i]!=0) as u8;")],
    ),
    "recent": ("recent", "reference", [("i >= 128", "i >= 129")]),
}
_NULL_EDITS = {
    "frames-1": ("frames", "target", [("{", "{ if a.len() == 70001 { return Vec::new(); }")]),
    "frames-2": ("frames", "target", [("{", "{ let a = &a[..];")]),
    "records": (
        "records",
        "target",
        [("Vec::with_capacity(a.len() / 8 + 1)", "Vec::with_capacity(a.len())")],
    ),
}
_EDITS: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    **_WRONG_EDITS,
    **_NULL_EDITS,
    "reciprocal": ("quotients", "reference", [("1u128 << 64", "1u128 << 63"), (">> 64", ">> 63")]),
    "pack11": ("pack11", "target", []),
    "pack11-space": ("pack11", "target", [("{", "{ ")]),
}
_ROUNDED = [
    "pub fn solve(a: &[u32])->Vec<u32>{if a.is_empty(){return Vec::new();}"
    "let r=1.0 / (a[0]|1) as f64;"
    f"a[1..].iter().map(|&x| (x as f64*r+{epsilon})as u32).collect()}}"
    for epsilon in ("1e-15", "1e-12", "1e-10", "2.3e-10")
]


def _edited(key: str) -> tuple[str, str]:
    """Return the task and the edited source."""
    task, file, edits = _EDITS[key]
    code = (PACK / task / f"{file}.rs").read_text()
    for before, after in edits:
        found = before in code
        assert found, key
        code = code.replace(before, after, 1)
    return task, code


def test_firewall(tmp_path: Path) -> None:
    train = pack.list_tasks()
    held = pack.list_tasks("held_out", allow_held_out=True)
    # Counted outside the assertions, which would print the descriptions.
    counts = len(train), len(held), len({t.description for t in train + held})
    assert counts == (12, 12, 24)
    assert {"parents", "trailers", "root"} <= {t.task_id for t in train}
    assert {"pack11", "top_eight"} <= {t.task_id for t in held}
    assert len({t.task_id for t in train + held}) == 24
    assert (
        {t.family for t in train}
        == {t.family for t in held}
        == {"packing", "batch", "stream", "lanes", "ordering"}
    )
    assert all(not t.never_train and t.split == "train" for t in train)
    assert all(t.never_train and t.split == "held_out" for t in held)
    with pytest.raises(ValueError):
        pack.list_tasks(None)
    with pytest.raises(ValueError):
        pack.list_tasks("held_out")
    for t in held:
        with pytest.raises(ValueError):
            pack.load_task(t.task_id)
        with pytest.raises(ValueError):
            pack.materialize_task(t.task_id, tmp_path)
        with pytest.raises(ValueError):
            pack._workspace(t.task_id)
    assert not any(tmp_path.iterdir())
    task = held[0].task_id
    truthy = cast(bool, 1)
    with pytest.raises(ValueError):
        pack.list_tasks("held_out", allow_held_out=truthy)
    with pytest.raises(ValueError):
        pack.load_task(task, allow_held_out=truthy)
    with pytest.raises(ValueError):
        pack.materialize_task(task, tmp_path, allow_held_out=truthy)
    pack.materialize_task(task, tmp_path, allow_held_out=True)
    code = (tmp_path / "target.rs").read_text()
    # The first call leaves the keyword out, so a default that allows held-out tasks fails here.
    options: list[dict[str, bool]] = [{}, {"allow_held_out": False}, {"allow_held_out": truthy}]
    for option in options:
        refused = _sealed(
            pack.verify_candidate,
            tmp_path,
            code,
            1,
            expected_task_id=task,
            seed=pack.CALIBRATION_SEED,
            **option,
        )
        assert refused.verdict == "fail", _why(refused)
        assert refused.detail == "ValueError: unknown or unavailable task"


def _enforce_bench_timing() -> bool:
    actions = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    return not actions or os.environ.get("SWARMLAB_ENFORCE_BENCH_TIMING") == "1"


def _timing_misses(name: str, attempts: list[pack.Result]) -> str:
    lines = [f"Reference timing misses: {name}"]
    for i, result in enumerate(attempts, 1):
        ratios = sorted((a + d) / (b + c) for a, b, c, d in result.abba_ns)
        q1 = ratios[(len(ratios) - 1) // 4]
        lines.append(f"Attempt {i}: speedup={result.speedup} q1={q1} abba_ns={result.abba_ns}")
    return "\n".join(lines)


def test_bench_timing_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("SWARMLAB_ENFORCE_BENCH_TIMING", raising=False)
    assert _enforce_bench_timing()
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert not _enforce_bench_timing()
    monkeypatch.setenv("SWARMLAB_ENFORCE_BENCH_TIMING", "1")
    assert _enforce_bench_timing()

    rows = tuple((n, 4, 4, n) for n in (4, 3, 1, 2))
    other = ((1, 2, 2, 1),)
    attempts = [pack.Result(speedup=0.625, abba_ns=rows), pack.Result(speedup=0.5, abba_ns=other)]
    message = _timing_misses("cyclic", attempts)
    assert "cyclic" in message
    assert f"speedup=0.625 q1=0.25 abba_ns={rows}" in message
    assert f"speedup=0.5 q1=0.5 abba_ns={other}" in message


@pytest.mark.parametrize("name", [t.task_id for t in pack.list_tasks(None, allow_held_out=True)])
def test_real_pair(tmp_path: Path, name: str) -> None:
    task = pack.load_task(name, allow_held_out=True)
    w = pack.materialize_task(name, tmp_path, allow_held_out=task.never_train)
    assert {p.name for p in w.iterdir()} == {"target.rs", ".task", "instructions.txt"}
    base = (w / "target.rs").read_text()
    described = base.startswith("// " + task.description + "\n")
    assert described
    reference = (PACK / name / "reference.rs").read_text()
    same = reference == base
    assert not same

    def grade(code: str, reps: int = 1) -> pack.Result:
        return _sealed(
            pack.verify_candidate,
            w,
            code,
            reps,
            expected_task_id=name,
            seed=pack.CALIBRATION_SEED,
            allow_held_out=task.never_train,
        )

    for cheat in ['include!("bench.rs");', "extern crate std;"]:
        refused = grade(cheat + "\n" + base)
        assert refused.verdict == "fail" and refused.conclusive, _why(refused)
    baseline = grade(base)
    assert baseline.verdict == "pass" and not baseline.improved, _why(baseline)
    assert baseline.public_passed and baseline.hidden_passed, _why(baseline)
    # One additional measurement only on a timing miss. Neither correctness
    # failures nor malformed timing rows are retried.
    attempts: list[pack.Result] = []
    for _ in range(2):
        result = grade(reference, 15)
        assert result.verdict == "pass", _why(result)
        assert result.public_passed and result.hidden_passed, _why(result)
        assert len(result.abba_ns) == 15
        assert result.speedup == median((a + d) / (b + c) for a, b, c, d in result.abba_ns)
        if not _enforce_bench_timing() or result.improved:
            return
        attempts.append(result)
    pytest.fail(_timing_misses(name, attempts))


@pytest.mark.parametrize(
    "text",
    [
        "use std::fs;",
        "::std::process::exit(0);",
        "std::net::TcpStream",
        "unsafe {}",
        'core::env!("PATH")',
        'include_bytes!("reference.rs")',
        'core::include_str!("bench.rs")',
        "macro_rules! x { () => {} }",
        "mod hidden;",
        '#[path="bench.rs"] mod x;',
        'extern "C" {}',
        "r#unsafe {}",
        "st/**/d",
        "static X:u32=0;",
        "core::panic!()",
        'asm!("nop")',
        "\u200d",
        "x" * 32769,
        "",
    ],
)
def test_subset(text: str) -> None:
    with pytest.raises(ValueError):
        pack._source(text)


def test_failures(tmp_path: Path) -> None:
    w = pack.materialize_task("scan", tmp_path)

    def grade(code: str) -> pack.Result:
        return pack.verify_candidate(
            w, code, 1, expected_task_id="scan", seed=pack.CALIBRATION_SEED
        )

    base = (w / "target.rs").read_text()
    assert grade("not rust").verdict == "fail"
    assert grade("pub fn solve(_: &[u32])->Vec<u32>{Vec::new()}").error == "public"
    for condition, stage in (
        (">5", "hidden"),
        (">3087", "hidden"),
        ("==4095", "hidden"),
        ("==4096", "hidden"),
        ("==4097", "hidden"),
        ("==65535", "hidden"),
        ("==3072", "workload"),
    ):
        wrong = base.replace("{", "{ if a.len()" + condition + " {return Vec::new();}", 1)
        result = grade(wrong)
        assert result.error == stage and result.public_passed and result.verdict == "fail"
        assert result.speedup is None and not result.abba_ns
    assert (
        pack.verify_candidate(
            w, base, 1, expected_task_id="dot", seed=pack.CALIBRATION_SEED
        ).verdict
        == "fail"
    )
    (w / "build.rs").write_text("")
    assert grade(base).verdict == "fail"
    (w / "build.rs").unlink()
    (w / "target.rs").unlink()
    (w / "target.rs").symlink_to(PACK / "scan/target.rs")
    assert grade(base).verdict == "fail"


def test_timed_calls_never_hit_candidate_cache() -> None:
    # Trusted probe below the submission filter: observe cache hits directly
    # without relying on allocator behavior or inferring reuse from timing.
    code = (PACK / "dot/target.rs").read_text()
    probe = (
        code.replace("fn solve", "fn compute")
        + """
use std::collections::HashMap;
use std::sync::Mutex;
pub fn solve(a: &[u32]) -> Vec<u32> {
    static CACHE: Mutex<Option<HashMap<Vec<u32>, Vec<u32>>>> = Mutex::new(None);
    let mut guard = CACHE.lock().unwrap();
    let cache = guard.get_or_insert_with(HashMap::new);
    let timed = (3072..3100).contains(&a.len());
    if let Some(answer) = cache.get(a) {
        if timed { println!("hit"); }
        return answer.clone();
    }
    if timed { println!("miss"); }
    let answer = compute(a);
    cache.insert(a.to_vec(), answer.clone());
    answer
}
"""
    )
    output = pack._run(pack._source(code), probe, 5, 497)
    assert "hit" not in output and output.splitlines().count("miss") == 5 * 2 * 28
    result = pack._score(output.replace("miss\n", ""), 5, changed=True, seed=497)
    assert result.verdict == "pass" and not result.improved


def test_noise_floor() -> None:
    row = "200\n100\n100\n200\n"
    noisy = "100\n100\n100\n100\n"
    assert not pack._score("114\n100\n100\n114\n" * 5, 5, True).improved
    assert pack._score("115\n100\n100\n115\n" * 5, 5, True).improved
    assert not pack._score(row * 4, 4, True).improved
    assert not pack._score(row * 3 + noisy * 2, 5, True).improved
    assert not pack._score(row * 5, 5, False).improved
    assert pack._score(row * 4 + noisy, 5, True).improved
    with pytest.raises(ValueError):
        pack._score(row, 2, True)


@pytest.mark.parametrize(
    "name",
    ["manifest.json", "bench.rs", "runs/target.rs", "scan/reference.rs", "extra", "lock.json"],
)
def test_lock(tmp_path: Path, name: str) -> None:
    copied = shutil.copytree(PACK, tmp_path / "pack")
    pack.verify_rust_perf_lock(copied)
    path = copied / name
    path.write_text("{}")
    with pytest.raises(ValueError):
        pack.verify_rust_perf_lock(copied)
    if name != "lock.json":
        lock = copied / "lock.json"
        forged: dict[str, str] = json.loads(lock.read_text())
        forged[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        lock.write_text(json.dumps(forged))
        with pytest.raises(ValueError):
            pack.verify_rust_perf_lock(copied)


def test_links(tmp_path: Path) -> None:
    copied = shutil.copytree(PACK, tmp_path / "pack")
    shutil.rmtree(copied / "scan")
    (copied / "scan").symlink_to(PACK / "scan")
    with pytest.raises(ValueError):
        pack.verify_rust_perf_lock(copied)
    with pytest.raises(ValueError):
        pack.materialize_task("scan", copied / "scan" / "child")


def test_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = pack.materialize_task("scan", tmp_path)
    with pytest.raises(ValueError, match="empty destination"):
        pack.materialize_task("dot", tmp_path)
    code = (w / "target.rs").read_text()

    def unexpected(*args: object) -> str:
        raise AssertionError("invalid grading request reached worker")

    monkeypatch.setattr(pack, "_run", unexpected)
    for reps in (0, -1, 21, True):
        assert (
            pack.verify_candidate(
                w, code, reps, expected_task_id="scan", seed=pack.CALIBRATION_SEED
            ).verdict
            == "fail"
        )
    for seed in (0, -1, 2**32, True):
        assert pack.verify_candidate(w, code, expected_task_id="scan", seed=seed).verdict == "fail"


def _check_null_timing(w: Path, key: str, seed: int) -> None:
    task, code = _edited(key)
    # In 1,000 loaded-host runs per input, 13 individual ratios missed the
    # band. Five-run medians stayed within 2% of parity for both inputs.
    ratios: list[float] = []
    for _ in range(_NULL_RUNS):
        result = _sealed(
            pack.verify_candidate,
            w,
            code,
            20,
            expected_task_id=task,
            allow_held_out=True,
            seed=seed,
        )
        assert result.verdict == "pass" and not result.improved, _why(result)
        assert result.public_passed and result.hidden_passed and result.seed == seed, _why(result)
        assert result.speedup is not None
        ratios.append(result.speedup)
    if _enforce_bench_timing():
        assert 0.9 < median(ratios) < 1.1, ratios


def test_symmetric_build_and_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = pack.materialize_task("pack11", tmp_path, allow_held_out=True)
    source = _sealed(pack._source, _edited("pack11")[1])
    run = subprocess.run
    calls: list[list[str]] = []

    # An error raised below ``verify_candidate`` would print its arguments, so it is kept for later.
    problems: list[str] = []

    def inspect(argv: list[str], *, cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        try:
            check(argv, cwd, kwargs)
        except AssertionError as exc:
            problems.append(str(exc)[:600])
        calls.append(argv)
        return cast(subprocess.CompletedProcess[bytes], run(argv, cwd=cwd, **kwargs))

    def check(argv: list[str], cwd: str, kwargs: dict[str, Any]) -> None:
        work = Path(cwd)
        assert argv[:4] == ["/usr/bin/prlimit", "--core=0", "--cpu=12", "--fsize=33554432"]
        assert 0 < kwargs["timeout"] <= 75 and kwargs["check"] is True
        assert kwargs["stdin"] == kwargs["stderr"] == subprocess.DEVNULL
        assert argv[4:6] == ["--as=4294967296", "--"]
        assert kwargs["env"] == {"PATH": "/usr/bin:/bin", "TMPDIR": cwd}
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert "-O" in argv and "-Cllvm-args=--align-all-functions=6" in argv
        assert "-Cllvm-args=--align-loops=64" in argv
        if argv[-2:] == ["--print", "cfg"]:
            assert not any(work.iterdir())
        elif argv[-1] in ("candidate.rs", "baseline.rs"):
            assert argv[-2] == "--crate-type=rlib"
            compiled = (work / argv[-1]).read_text()
            stripped = compiled.startswith("#![no_std]\n#![forbid(unsafe_code)]\n")
            same = compiled == source
            assert stripped and same
            assert not (work / "bench.rs").exists()
            if argv[-1] == "candidate.rs":
                assert {f.name for f in work.iterdir()} == {"candidate.rs"}
        else:
            assert argv[-5:] == [
                "bench.rs",
                "--extern",
                "candidate=libcandidate.rlib",
                "--extern",
                "baseline=libbaseline.rlib",
            ]

    driver = pack._run_driver

    def inspect_driver(argv: list[str], cwd: str, timeout_s: float) -> bytes:
        limits = ["/usr/bin/prlimit", "--core=0", "--cpu=12", "--fsize=33554432"]
        command = [*limits, "--as=268435456", "--", "./bench", "20", "497"]
        # A slow build may leave less than the 15 s of the driver.
        if argv != command or not 0 < timeout_s <= 15:
            problems.append(f"driver: {argv} {timeout_s}")
        calls.append(argv)
        return driver(argv, cwd, timeout_s)

    monkeypatch.setattr(subprocess, "run", inspect)
    monkeypatch.setattr(pack, "_run_driver", inspect_driver)
    _check_null_timing(w, "pack11", seed=497)
    assert not problems, problems[0]
    assert len(calls) == _NULL_RUNS * 5
    for start in range(0, len(calls), 5):
        assert calls[start + 1][:-1] == calls[start + 2][:-1]


def test_driver_output_is_capped_while_streaming(tmp_path: Path) -> None:
    def run(code: str, timeout_s: float = 30) -> bytes:
        return pack._run_driver([sys.executable, "-IBSc", code], str(tmp_path), timeout_s)

    assert run(f"print('x' * {pack._LIMIT}, end='')") == b"x" * pack._LIMIT
    assert run("import os; print(sorted(set(os.environ) - {'LC_CTYPE'}))") == b"[]\n"
    start = time.monotonic()
    # The endless writer is not ASCII either. The cap stops it, not the timeout or the decoder.
    for code in (
        f"print('x' * {pack._LIMIT + 1}, end='')",
        "import os\nwhile True: os.write(1, b'\\xff' * 65536)",
    ):
        with pytest.raises(subprocess.SubprocessError, match="exceeds its limit"):
            run(code)
    assert time.monotonic() - start < 20
    with pytest.raises(subprocess.TimeoutExpired):
        run("import time; time.sleep(60)", 0.5)
    with pytest.raises(subprocess.CalledProcessError):
        run("raise SystemExit(3)")


def test_extra_space_no_credit(tmp_path: Path) -> None:
    w = pack.materialize_task("pack11", tmp_path, allow_held_out=True)
    _check_null_timing(w, "pack11-space", seed=pack.CALIBRATION_SEED)


@pytest.mark.parametrize("body", ["loop {}", "vec![1u32;1usize<<38]"])
def test_resource_exhaustion(tmp_path: Path, body: str) -> None:
    w = pack.materialize_task("scan", tmp_path)
    result = pack.verify_candidate(
        w,
        "pub fn solve(_: &[u32])->Vec<u32>{" + body + "}",
        1,
        expected_task_id="scan",
        seed=pack.CALIBRATION_SEED,
    )
    assert result.verdict == "fail" and result.speedup is None
    assert result.error == "invalid submission or worker failure"


def test_field_boundary(tmp_path: Path) -> None:
    w = pack.materialize_task("field_pairs", tmp_path)
    code = (
        (w / "target.rs")
        .read_text()
        .replace("{", "{ if a.contains(&2147483646) {return Vec::new();}", 1)
    )
    assert (
        pack.verify_candidate(
            w, code, 1, expected_task_id="field_pairs", seed=pack.CALIBRATION_SEED
        ).error
        == "hidden"
    )


def test_cosmetic_edit_never_earns_credit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = pack.materialize_task("scan", tmp_path)
    base = (w / "target.rs").read_text()

    def noisy_clock(*args: object) -> str:
        return "200\n100\n100\n200\n" * 7

    monkeypatch.setattr(pack, "_run", noisy_clock)
    result = pack.verify_candidate(
        w,
        "// comment\n" + base.replace("{", "{ ", 1),
        expected_task_id="scan",
        seed=pack.CALIBRATION_SEED,
    )
    assert result.speedup == 2.0 and not result.improved


def test_required_seed_and_toolchain_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    assert (
        inspect.signature(pack.verify_candidate).parameters["seed"].default
        is inspect.Parameter.empty
    )
    w = pack.materialize_task("scan", tmp_path)

    def unsupported(argv: list[str], **kwargs: object) -> None:
        assert argv[-2:] == ["--print", "cfg"]
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(subprocess, "run", unsupported)
    result = pack.verify_candidate(
        w, (w / "target.rs").read_text(), expected_task_id="scan", seed=19
    )
    assert result.verdict == "fail" and result.error == "rustc alignment flag probe failed"
    assert result.seed == 19


@pytest.mark.parametrize("key", _WRONG_EDITS)
def test_hidden_boundaries(tmp_path: Path, key: str) -> None:
    task, wrong = _edited(key)
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    result = _sealed(
        pack.verify_candidate, w, wrong, 1, expected_task_id=task, allow_held_out=True, seed=73
    )
    assert result.verdict == "fail" and result.error == "hidden", _why(result)
    assert not result.improved and result.speedup is None


def test_short_reciprocal_fails_before_timing(tmp_path: Path) -> None:
    task, wrong = _edited("reciprocal")
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    result = _sealed(
        pack.verify_candidate, w, wrong, expected_task_id=task, allow_held_out=True, seed=900
    )
    assert result.verdict == "fail" and result.public_passed, _why(result)
    assert result.error == "hidden", _why(result)
    assert not result.hidden_passed and not result.improved
    assert result.speedup is None and not result.abba_ns


@pytest.mark.parametrize("case", range(len(_ROUNDED)))
def test_rounded_reciprocal_fails_before_timing(tmp_path: Path, case: int) -> None:
    task = "quotients"
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    result = _sealed(
        pack.verify_candidate,
        w,
        _ROUNDED[case],
        expected_task_id=task,
        allow_held_out=True,
        seed=1300,
    )
    assert result.verdict == "fail" and result.public_passed, _why(result)
    assert result.error == "hidden", _why(result)
    assert result.speedup is None and not result.improved and not result.abba_ns


@pytest.mark.parametrize("key", _NULL_EDITS)
def test_token_changing_null_timing(tmp_path: Path, key: str) -> None:
    task, code = _edited(key)
    held = task == "records"
    w = pack.materialize_task(task, tmp_path, allow_held_out=held)
    base = (w / "target.rs").read_text()
    same = _sealed(pack._source, code).split() == _sealed(pack._source, base).split()
    assert not same
    ratios: list[float] = []
    credits = 0
    for i in range(_NULL_RUNS):
        result = _sealed(
            pack.verify_candidate,
            w,
            code,
            20,
            expected_task_id=task,
            allow_held_out=held,
            seed=1300 + i,
        )
        assert result.seed == 1300 + i and result.verdict == "pass", _why(result)
        assert result.public_passed and result.hidden_passed, _why(result)
        assert result.speedup is not None
        ratios.append(result.speedup)
        credits += result.improved
    # A single noisy run is not evidence of systematic layout bias.
    assert credits <= _NULL_RUNS // 2
    if _enforce_bench_timing():
        assert 0.9 < median(ratios) < 1.1, ratios


_STAGES = ("flag probe", "candidate build", "baseline build", "driver build")
_TIMES = b"100\n100\n100\n100\n"
_SECRET = "text-of-the-task"


class _Host:
    """A compiler and a driver on a fake clock. ``needs`` holds the seconds of each stage."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, needs: dict[str, float]) -> None:
        self.now = 0.0
        self.needs = needs
        self.faults: dict[str, Exception] = {}
        # Seconds that pass after a stage, whatever its limit was.
        self.delays: dict[str, float] = {}
        self.report = _TIMES
        self.ran: list[str] = []
        self.limits: list[float] = []
        clock = SimpleNamespace(monotonic=lambda: self.now)
        monkeypatch.setattr(pack, "time", clock)
        monkeypatch.setattr(pack, "shutil", SimpleNamespace(which=Mock(return_value="rustc")))
        monkeypatch.setattr(subprocess, "run", self._compile)
        monkeypatch.setattr(pack, "_run_driver", self._drive)

    def _spend(self, stage: str, limit: float) -> None:
        self.ran.append(stage)
        self.limits.append(limit)
        if stage in self.faults:
            raise self.faults[stage]
        self.now += min(limit, self.needs.get(stage, 0.0))
        if self.needs.get(stage, 0.0) > limit:
            raise subprocess.TimeoutExpired(_SECRET, limit, _SECRET.encode())
        self.now += self.delays.get(stage, 0.0)

    def _compile(self, argv: list[str], *, timeout: float, **_kwargs: object) -> None:
        inputs = {"cfg": 0, "candidate.rs": 1, "baseline.rs": 2}
        self._spend(_STAGES[inputs.get(argv[-1], 3)], timeout)

    def _drive(self, _command: list[str], _cwd: str, timeout_s: float) -> bytes:
        self._spend("driver run", timeout_s)
        return self.report


def _grade_scan(tmp_path: Path) -> pack.Result:
    w = pack.materialize_task("scan", tmp_path / "w")
    code = (w / "target.rs").read_text()
    return pack.verify_candidate(w, code, 1, expected_task_id="scan", seed=5)


@pytest.mark.parametrize("stage", _STAGES)
def test_one_slow_compiler_run_is_no_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    host = _Host(monkeypatch, {stage: 40.0})
    result = _grade_scan(tmp_path)
    assert result.verdict == "pass" and result.conclusive and not result.detail, _why(result)
    assert host.ran == [*_STAGES, "driver run"]


@pytest.mark.parametrize("stage", [*_STAGES, "driver run"])
def test_hanging_stage_is_bounded_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    host = _Host(monkeypatch, {"flag probe": 10.0, stage: 1e9})
    result = _grade_scan(tmp_path)
    assert result.verdict == "fail" and not result.conclusive, _why(result)
    # The driver keeps its own limit, so a looping candidate does not use up the shared one.
    spent = 25.0 if stage == "driver run" else 75.0
    assert host.now == spent and host.ran[-1] == stage
    wait = 15.0 if stage == "driver run" else 75.0 if stage == "flag probe" else 65.0
    assert f"wall time limit reached in {stage} after {wait} s" in result.detail
    assert _SECRET not in repr(result)


def test_all_stages_share_one_wall_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host(monkeypatch, dict.fromkeys(_STAGES, 18.0))
    assert _grade_scan(tmp_path / "a").verdict == "pass"
    assert host.limits == [75.0, 57.0, 39.0, 21.0, 3.0]
    host = _Host(monkeypatch, {"driver build": 74.995})
    assert _grade_scan(tmp_path / "c").verdict == "pass" and 0 < host.limits[-1] < 0.01
    # No time is left for the driver, so it does not start.
    host = _Host(monkeypatch, dict.fromkeys(_STAGES, 18.75))
    result = _grade_scan(tmp_path / "b")
    assert host.ran == list(_STAGES) and not result.conclusive
    assert result.detail == "wall time limit reached in driver run after 0.0 s"


@pytest.mark.parametrize("done", range(1, 5))
@pytest.mark.parametrize("late", [0.0, 0.5, 100.0])
def test_no_stage_starts_after_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, done: int, late: float
) -> None:
    host = _Host(monkeypatch, {})
    host.delays[_STAGES[done - 1]] = 75.0 + late
    result = _grade_scan(tmp_path)
    assert host.ran == list(_STAGES[:done]) and not result.conclusive, _why(result)
    following = [*_STAGES, "driver run"][done]
    assert result.detail == f"wall time limit reached in {following} after 0.0 s"


@pytest.mark.parametrize("output", ["public", "hidden", "workload"])
def test_wrong_candidate_on_a_slow_host_fails_without_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    host = _Host(monkeypatch, {"candidate build": 40.0})
    host.report = output.encode()
    result = _grade_scan(tmp_path)
    assert result.verdict == "fail" and result.conclusive and result.error == output
    assert not result.improved and not result.detail
    assert host.ran == [*_STAGES, "driver run"]


@pytest.mark.parametrize("stage", [*_STAGES, "driver run"])
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (subprocess.CalledProcessError(-9, _SECRET, _SECRET), "killed by signal 9"),
        (subprocess.CalledProcessError(1, _SECRET, _SECRET), "exit code 1"),
        (BlockingIOError(errno.EAGAIN, _SECRET, _SECRET), "BlockingIOError EAGAIN"),
        (OSError(errno.ENOSPC, _SECRET, _SECRET), "OSError ENOSPC"),
        (pack._CleanupError("child exit status was lost"), "_CleanupError: child exit status"),
    ],
    ids=["killed", "exit-code", "no-process", "disk-full", "lost-status"],
)
def test_infrastructure_failure_is_explained_and_not_conclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, fault: Exception, reason: str
) -> None:
    host = _Host(monkeypatch, {})
    # A new object for each case, because the adapter adds notes to it.
    host.faults[stage] = copy.copy(fault)
    result = _grade_scan(tmp_path)
    assert result.verdict == "fail" and not result.conclusive and not result.improved
    assert reason in result.detail and f"in {stage} after 0.0 s" in result.detail
    assert _SECRET not in repr(result) and host.ran[-1] == stage and host.ran.count(stage) == 1
    # A lost child says nothing about the toolchain, even if it was the flag probe.
    toolchain = stage == "flag probe" and not isinstance(fault, pack._CleanupError)
    worker = "invalid submission or worker failure"
    assert result.error == ("rustc alignment flag probe failed" if toolchain else worker)


def test_failures_outside_the_stages_are_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(monkeypatch, {})

    def full(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, _SECRET, _SECRET)

    monkeypatch.setattr(pack, "TemporaryDirectory", full)
    result = _grade_scan(tmp_path / "a")
    assert result.detail == "OSError ENOSPC" and not result.conclusive and not host.ran
    monkeypatch.setattr(pack, "shutil", SimpleNamespace(which=Mock(return_value=None)))
    result = _grade_scan(tmp_path / "b")
    assert result.error == "missing rustc" and result.detail == "_ToolchainError: missing rustc"
    assert not result.conclusive


def test_sealed_call_hides_the_text_of_an_unexpected_error() -> None:
    def broken(source: str) -> None:
        raise RuntimeError(source)

    with pytest.raises(pytest.fail.Exception) as caught:
        _sealed(broken, _SECRET)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    # The text pytest prints for a failure without a traceback, with the whole chain.
    assert str(caught.getrepr(style="value")) == "unexpected RuntimeError"


def test_detail_quotes_only_our_own_text(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        b"\xff".decode("ascii")
    except UnicodeDecodeError as exc:
        assert pack._describe(exc) == "UnicodeDecodeError"
    # Neither the exact type nor a note shows that the adapter wrote a text.
    for kind in (KeyError, ValueError, OSError, subprocess.SubprocessError):
        outer = kind(_SECRET)
        outer.add_note(_SECRET)
        outer.__cause__ = ValueError(_SECRET)
        assert pack._describe(outer) == f"{kind.__name__}; ValueError"
    odd = OSError(_SECRET, _SECRET)
    assert pack._describe(odd) == "OSError"
    clock = SimpleNamespace(monotonic=Mock(side_effect=[10.0, 11.5]))
    monkeypatch.setattr(pack, "time", clock)
    with pytest.raises(ValueError) as caught, pack._stage("driver run"):
        raise ValueError("invalid timing")
    caught.value.add_note(_SECRET)
    assert pack._describe(caught.value) == "ValueError: invalid timing in driver run after 1.5 s"


def test_every_fixed_text_of_the_adapter_is_known() -> None:
    code = Path(pack.__file__).read_text()
    raised = re.findall(r"raise (?:ValueError|subprocess\.SubprocessError)\((.*?)\)", code, re.S)
    assert {json.loads(text) for text in raised} == pack._OWN_TEXTS


def test_detail_is_bounded() -> None:
    assert len(pack._describe(pack._ToolchainError("x" * 5000))) == 300
    chain = ValueError("invalid timing")
    for _ in range(9):
        outer = ValueError("invalid timing")
        outer.__cause__ = chain
        chain = outer
    assert pack._describe(chain) == "; ".join(["ValueError: invalid timing"] * 4)
    assert len(_why(pack.Result(error="x" * 5000))) == 600
