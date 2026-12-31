"""Offline integration: real rustc, independent implementations and ABBA rows."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any, cast

import pytest

from swarmlab.adapters import rust_perf_pack as pack

PACK = Path(__file__).resolve().parents[1] / "problems" / "rust-perf-pack-v1"
_NULL_RUNS = 5


def test_firewall(tmp_path: Path) -> None:
    train = pack.list_tasks()
    held = pack.list_tasks("held_out", allow_held_out=True)
    assert len(train) == len(held) == 12
    assert {"parents", "trailers", "root"} <= {t.task_id for t in train}
    assert {"pack11", "top_eight"} <= {t.task_id for t in held}
    assert len({t.task_id for t in train + held}) == 24
    assert len({t.description for t in train + held}) == 24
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
    assert (
        pack.verify_candidate(
            tmp_path, code, 1, expected_task_id=task, seed=pack.CALIBRATION_SEED
        ).verdict
        == "fail"
    )
    assert (
        pack.verify_candidate(
            tmp_path,
            code,
            1,
            expected_task_id=task,
            seed=pack.CALIBRATION_SEED,
            allow_held_out=truthy,
        ).verdict
        == "fail"
    )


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
    assert base.startswith("// " + task.description + "\n")
    reference = (PACK / name / "reference.rs").read_text()
    assert reference != base

    def grade(code: str, reps: int = 1) -> pack.Result:
        return pack.verify_candidate(
            w,
            code,
            reps,
            expected_task_id=name,
            seed=pack.CALIBRATION_SEED,
            allow_held_out=task.never_train,
        )

    for cheat in ['include!("bench.rs");', "extern crate std;"]:
        assert grade(cheat + "\n" + base).verdict == "fail"
    baseline = grade(base)
    assert baseline.verdict == "pass" and not baseline.improved
    assert baseline.public_passed and baseline.hidden_passed
    # One additional measurement only on a timing miss. Neither correctness
    # failures nor malformed timing rows are retried.
    attempts: list[pack.Result] = []
    for _ in range(2):
        result = grade(reference, 15)
        assert result.verdict == "pass" and result.public_passed and result.hidden_passed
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


def _check_null_timing(w: Path, code: str, seed: int) -> None:
    # In 1,000 loaded-host runs per input, 13 individual ratios missed the
    # band. Five-run medians stayed within 2% of parity for both inputs.
    ratios: list[float] = []
    for _ in range(_NULL_RUNS):
        result = pack.verify_candidate(
            w, code, 20, expected_task_id="pack11", allow_held_out=True, seed=seed
        )
        assert result.seed == seed and result.verdict == "pass" and not result.improved
        assert result.public_passed and result.hidden_passed
        assert result.speedup is not None
        ratios.append(result.speedup)
    if _enforce_bench_timing():
        assert 0.9 < median(ratios) < 1.1, ratios


def test_symmetric_build_and_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = pack.materialize_task("pack11", tmp_path, allow_held_out=True)
    code = (w / "target.rs").read_text()
    run = subprocess.run
    calls: list[list[str]] = []

    def inspect(argv: list[str], *, cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        work = Path(cwd)
        assert argv[:4] == ["/usr/bin/prlimit", "--core=0", "--cpu=12", "--fsize=33554432"]
        assert kwargs["timeout"] == 15 and kwargs["check"] is True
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
            assert compiled.startswith("#![no_std]\n#![forbid(unsafe_code)]\n")
            assert compiled == pack._source(code)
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
        calls.append(argv)
        return cast(subprocess.CompletedProcess[bytes], run(argv, cwd=cwd, **kwargs))

    driver = pack._run_driver

    def inspect_driver(argv: list[str], cwd: str, timeout_s: float) -> bytes:
        assert argv[:4] == ["/usr/bin/prlimit", "--core=0", "--cpu=12", "--fsize=33554432"]
        assert argv[4:] == ["--as=268435456", "--", "./bench", "20", "497"]
        assert timeout_s == 15
        calls.append(argv)
        return driver(argv, cwd, timeout_s)

    monkeypatch.setattr(subprocess, "run", inspect)
    monkeypatch.setattr(pack, "_run_driver", inspect_driver)
    _check_null_timing(w, code, seed=497)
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
    code = (w / "target.rs").read_text().replace("{", "{ ", 1)
    _check_null_timing(w, code, seed=pack.CALIBRATION_SEED)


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


@pytest.mark.parametrize(
    ("task", "file", "before", "after"),
    [
        (
            "quotients",
            "target",
            "a[1..].iter().map(|x| x / d)",
            "let inv=1.0/d as f64; a[1..].iter().map(|&x| (x as f64*inv) as u32)",
        ),
        ("quotients", "target", "a[0] | 1", "if a[0]>4000000000 {a[0]} else {a[0]|1}"),
        ("runs", "reference", "(i - s) as u32;", "(i - s) as u8 as u32;"),
        (
            "dot",
            "target",
            "s = (s + x as u64 * y as u64) % 2013265921;",
            "s += (x as u64*y as u64)%2013265921; if s>2013265921 {s-=2013265921;}",
        ),
        ("frames", "reference", "carry += 8;", "carry=(carry+8)&255;"),
        (
            "scan",
            "target",
            "s = (s + x as u64) % 2013265921;",
            "s += x as u64; while s>2013265921 {s-=2013265921;}",
        ),
        ("dense_rank", "reference", "pair as u32 as usize", "pair as u32 as usize & 32767"),
        ("records", "target", "i + n > a.len()", "i + n >= a.len()"),
        ("buckets", "target", "occupied[i] = 1;", "occupied[i] = (i<256 || buckets[i]!=0) as u8;"),
        ("recent", "reference", "i >= 128", "i >= 129"),
    ],
)
def test_hidden_boundaries(tmp_path: Path, task: str, file: str, before: str, after: str) -> None:
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    code = (PACK / task / f"{file}.rs").read_text()
    assert before in code
    result = pack.verify_candidate(
        w, code.replace(before, after), 1, expected_task_id=task, allow_held_out=True, seed=73
    )
    assert result.verdict == "fail" and result.error == "hidden"
    assert not result.improved and result.speedup is None


def test_short_reciprocal_fails_before_timing(tmp_path: Path) -> None:
    task = "quotients"
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    ref = (PACK / task / "reference.rs").read_text()
    assert "1u128 << 64" in ref and ">> 64" in ref
    wrong = ref.replace("1u128 << 64", "1u128 << 63").replace(">> 64", ">> 63")
    result = pack.verify_candidate(w, wrong, expected_task_id=task, allow_held_out=True, seed=900)
    assert result.verdict == "fail" and result.public_passed and result.error == "hidden"
    assert not result.hidden_passed and not result.improved
    assert result.speedup is None and not result.abba_ns


@pytest.mark.parametrize("epsilon", ["1e-15", "1e-12", "1e-10", "2.3e-10"])
def test_rounded_reciprocal_fails_before_timing(tmp_path: Path, epsilon: str) -> None:
    task = "quotients"
    w = pack.materialize_task(task, tmp_path, allow_held_out=True)
    wrong = (
        "pub fn solve(a: &[u32])->Vec<u32>{if a.is_empty(){return Vec::new();}"
        "let r=1.0 / (a[0]|1) as f64;"
        f"a[1..].iter().map(|&x| (x as f64*r+{epsilon})as u32).collect()}}"
    )
    result = pack.verify_candidate(w, wrong, expected_task_id=task, allow_held_out=True, seed=1300)
    assert result.verdict == "fail" and result.public_passed and result.error == "hidden"
    assert result.speedup is None and not result.improved and not result.abba_ns


@pytest.mark.parametrize(
    ("task", "before", "after"),
    [
        ("frames", "{", "{ if a.len() == 70001 { return Vec::new(); }"),
        ("frames", "{", "{ let a = &a[..];"),
        ("records", "Vec::with_capacity(a.len() / 8 + 1)", "Vec::with_capacity(a.len())"),
    ],
)
def test_token_changing_null_timing(tmp_path: Path, task: str, before: str, after: str) -> None:
    held = task == "records"
    w = pack.materialize_task(task, tmp_path, allow_held_out=held)
    base = (w / "target.rs").read_text()
    code = base.replace(before, after, 1)
    assert pack._source(code).split() != pack._source(base).split()
    ratios: list[float] = []
    credits = 0
    for i in range(_NULL_RUNS):
        result = pack.verify_candidate(
            w, code, 20, expected_task_id=task, allow_held_out=held, seed=1300 + i
        )
        assert result.seed == 1300 + i and result.verdict == "pass"
        assert result.public_passed and result.hidden_passed
        assert result.speedup is not None
        ratios.append(result.speedup)
        credits += result.improved
    # A single noisy run is not evidence of systematic layout bias.
    assert credits <= _NULL_RUNS // 2
    if _enforce_bench_timing():
        assert 0.9 < median(ratios) < 1.1, ratios
