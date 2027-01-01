import difflib
import hashlib
import importlib.util
import json
import operator
import os
import random
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from cpu_scaling import assert_scales
from swarmlab.adapters.flashprove import ImportedEvidence
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem, fp2_lock
from swarmlab.adapters.flashprove_mirror import (
    CPU,
    CPU_FILES,
    CPU_TREES,
    FORMAL,
    FlashProveMirrorError,
    build_narrow_mirror,
    fp2_budget,
    verify_narrow_mirror,
)
from swarmlab.cluster.live_gate import GateDecision, PatchGuardGate
from swarmlab.contracts import fp2
from swarmlab.contracts.fp2 import (
    FP2_CORE,
    FP2_FAST,
    FP2_GPU,
    FP2_IDS,
    FP2_INDEX,
    FP2_PLAN,
    fp2_invalid_output,
)
from swarmlab.contracts.frontier import compute_frontier
from swarmlab.contracts.models import Attempt, ModelInfo, ProblemSpec, Verdict
from swarmlab.harness import live_agent as live
from swarmlab.sandbox import LocalProcessBackend, verify_attempt
from swarmlab.sandbox.anti_vacuity import (
    _MAX_LEAN_SHEBANG_LINES,
    _MAX_RUST_DELIMITER_DEPTH,
    AntiVacuityConfig,
    _clock_prefixes,
    _clock_sites,
    _external_mods,
    _has_bodyless_fn,
    _item_extent,
    _item_extents,
    _masked_delta,
    _rust_in_lean,
    _RustView,
    _scan_rust,
    check_static_anti_vacuity,
    fast_policy_preserved,
    fp2_rust_policy_preserved,
    inline_tests_changed,
    rust_tests_preserved,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
REAL_OUTPUT_FIXTURES = {
    FP2_FAST: FIXTURES_DIR / "fp2_proved_fast_output.json",
    FP2_INDEX: FIXTURES_DIR / "fp2_verifier_indexer_output.json",
}


@pytest.fixture
def direct_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Policy matrices only. Integration, partial diff and deadline tests use real workers."""
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", operator.call)


PATHS = {
    FP2_FAST: "proved/fast/par.rs",
    FP2_INDEX: "verifier/src/hash.rs",
    FP2_CORE: "proved/FV/Gen/FunsExternal.lean",
    FP2_GPU: "prover/main.cu",
    FP2_PLAN: "plan/distance.py",
}

HEAP_FIXTURE_SOURCE = (
    "const SMALL: usize = 1 << 14;\n"
    "#[cfg(unix)]\n"
    "fn grow(at: usize, size: usize) -> usize {\n"
    '    unsafe extern "C" {\n'
    "        safe fn mmap(at: usize, size: usize, rights: i32, kind: i32, file: i32, offset: i64) -> usize;\n"
    "        safe fn madvise(at: usize, size: usize, advice: i32) -> i32;\n"
    "    }\n"
    "    let at = mmap(at, size, 3, 0x22, -1, 0);\n"
    "    (madvise(at, size, 14), at).1\n"
    "}\n"
)


def real_output_text(pid: str) -> str:
    """Recorded output, relabelled with the five repetitions the frozen command asks for."""
    return json.dumps({**real_output_data(pid), "bench_reps": 5})


def real_output_data(pid: str) -> dict[str, object]:
    fixture = REAL_OUTPUT_FIXTURES.get(pid, REAL_OUTPUT_FIXTURES[FP2_FAST])
    return cast(dict[str, object], json.loads(fixture.read_text()))


def patch(name: str, body: str = "normal", old: str = "old", line: int = 1) -> str:
    if name == PATHS[FP2_INDEX]:
        following = {1: "#[cfg(test)]", 2: "mod tests {", 4: "fn test_it() {", 6: "}"}[line]
        return f"--- a/{name}\n+++ b/{name}\n@@ -{line},2 +{line},2 @@\n-{old}\n+{body}\n {following}\n"
    return f"--- a/{name}\n+++ b/{name}\n@@ -{line} +{line} @@\n-{old}\n+{body}\n"


def attempt(problem: ProblemSpec, diff: str) -> Attempt:
    return Attempt(
        attempt_id="a" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="fixture"),
        hypothesis="control",
        patch_diff=diff,
        created_at=datetime.now(UTC),
    )


DEFAULT_MAIN = "mod residue;\nmod hash;\n"


def fixture_repo(repo: Path, script: str = "pass", main: str = DEFAULT_MAIN) -> str:
    repo.mkdir()
    files = (
        set(CPU_FILES)
        | {t + "/example" for t in CPU_TREES}
        | set(PATHS.values())
        | {
            "proved/fast/heap.rs",
            "verifier/src/main.rs",
            "lean/x",
            "lean-spec/x",
            "readable/x",
            "readable/Sets/x",
            "proved/FV/Proof/x.lean",
            "verifier/target/x",
        }
    )
    files.remove("FILES")
    checks: list[str] = []
    for name in sorted(files):
        f = repo / name
        f.parent.mkdir(parents=True, exist_ok=True)
        if name == PATHS[FP2_INDEX]:
            content = (
                "old\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n"
            )
        elif name == "proved/fast/heap.rs":
            content = HEAP_FIXTURE_SOURCE
        elif name == "verifier/src/main.rs":
            content = main
        else:
            content = "old\n"
        f.write_text(content)
        checks.append(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + name + "\n")
    (repo / "FILES").write_text("".join(checks))
    for pack in FP2_PACKS.values():
        (repo / pack.verifier.command[2]).write_text(script + "\n")

    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    return git("rev-parse", "HEAD")


def pinned_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pid: str,
    script: str,
    main: str = DEFAULT_MAIN,
) -> ProblemSpec:
    repo = tmp_path / "repo"
    sha = fixture_repo(repo, script, main)
    profile = FP2_PACKS[pid].mirror_profile
    manifest = build_narrow_mirror(
        repo, tmp_path / "control", base_sha=sha, budget=fp2_budget(profile)
    )
    monkeypatch.setattr(fp2, "BASE_SHA", sha)
    monkeypatch.setitem(fp2.TREES, profile, manifest.tree_sha256)
    problem = build_fp2_problem(pid, base_sha=sha)
    monkeypatch.setitem(fp2.SPEC_PINS, pid, fp2.fp2_digest(problem))
    return problem


@pytest.mark.parametrize("profile", [CPU, FORMAL])
def test_mirror(tmp_path: Path, profile: str) -> None:
    repo = tmp_path / "repo"
    sha = fixture_repo(repo)
    root = tmp_path / "mirror"
    budget = fp2_budget(profile)
    m = build_narrow_mirror(repo, root, base_sha=sha, budget=budget)
    verify_narrow_mirror(root, m, base_sha=sha, budget=budget)
    assert all((root / n).is_file() for n in CPU_FILES)
    for name in ("lean", "lean-spec", "readable", "proved/FV/Proof", "verifier/target"):
        assert (root / name).exists() == (profile == FORMAL)
    assert not (root / "readable/Sets").exists()
    (root / "VERSION").write_text("tampered")
    with pytest.raises(FlashProveMirrorError, match="FILES mismatch"):
        verify_narrow_mirror(root, m, base_sha=sha, budget=budget)
    (root / "VERSION").write_text("old\n")
    (root / "FILES").unlink()
    with pytest.raises(FlashProveMirrorError, match="missing FP2"):
        verify_narrow_mirror(root, m, base_sha=sha, budget=budget)


def test_real_cpu_mirror_scope(tmp_path: Path) -> None:
    bench_env = os.environ.get("FP2_BENCH_SCRIPT")
    if bench_env:
        assert Path(bench_env).is_file(), "missing FP2_BENCH_SCRIPT"
    repo_env = os.environ.get("FLASHPROVE_REPO")
    if not repo_env:
        pytest.skip("FLASHPROVE_REPO not set")
    repo = Path(repo_env)
    if not repo.is_dir():
        pytest.skip("FLASHPROVE_REPO directory does not exist")
    mirror = tmp_path / "cpu-mirror"
    budget = fp2_budget(CPU)
    manifest = build_narrow_mirror(repo, mirror, base_sha=fp2.BASE_SHA, budget=budget)
    verify_narrow_mirror(mirror, manifest, base_sha=fp2.BASE_SHA, budget=budget)
    assert manifest.tree_sha256 == fp2.TREES[CPU]

    # Every in-scope FILES entry exists and matches its pinned digest inside the mirror.
    in_scope = 0
    for line in (mirror / "FILES").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if name in CPU_FILES or any(name.startswith(t + "/") for t in CPU_TREES):
            in_scope += 1
            path = mirror / name
            assert path.is_file() and not path.is_symlink()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    # The upstream FILES manifest omits itself, the audit and bench scripts with their tests,
    # and the archive from which the bench builds its base verifier.
    extras = (
        "FILES",
        "scripts/audit_fp2_models.py",
        "scripts/bench_fp2_verifier.py",
        "scripts/fp2_base_verifier_src.tar.xz",
        "tests/test_audit_fp2_models.py",
        "tests/test_bench_fp2_verifier.py",
    )
    assert all((mirror / name).is_file() for name in extras)
    assert in_scope + len(extras) == manifest.file_count

    bench_path = Path(bench_env) if bench_env else mirror / "scripts/bench_fp2_verifier.py"
    spec = importlib.util.spec_from_file_location("bench_fp2_verifier_mod", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.frozen(mirror, False)
    mod.frozen(mirror, True)
    assert mod.base_verifier_sources(mirror)

    # Differential fuzzing must stage a thin proof with its matching sidecars.
    target = tmp_path / "case.thin"
    target.write_bytes(b"original")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for suffix in (".seal", ".thin.late"):
        target.with_suffix(suffix).write_bytes(suffix.encode())
    staged = mod.stage_mutation_file(scratch, target, b"changed")
    assert staged.suffix == ".thin" and staged.read_bytes() == b"changed"
    for suffix in (".seal", ".thin.late"):
        assert staged.with_suffix(suffix).read_bytes() == suffix.encode()


@pytest.mark.parametrize("pid", sorted(FP2_IDS))
def test_no_pack_may_edit_the_base_verifier_archive(pid: str) -> None:
    diff = patch("scripts/fp2_base_verifier_src.tar.xz")
    guard = PatchGuardGate().inspect(build_fp2_problem(pid), diff)
    assert guard.verdict == Verdict.REJECTED_HOSTILE


@pytest.mark.parametrize("pid", sorted(FP2_IDS))
def test_lock(pid: str) -> None:
    problem = build_fp2_problem(pid)
    assert (
        problem.baseline_metric is None and FP2_PACKS[pid].evidence is ImportedEvidence.CLAIMED_ONLY
    )
    assert fp2_lock(problem) == json.loads((Path("problems") / pid / "lock.json").read_text())
    for update in [
        {"base_sha": "0" * 40},
        {"tags": (*problem.tags[:-1], "0" * 64)},
        {
            "tags": (
                *problem.tags[:-2],
                FORMAL if problem.tags[-2] == CPU else CPU,
                problem.tags[-1],
            )
        },
    ]:
        assert not fp2.fp2_bound(problem.model_copy(update=update))


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX])
def test_contract_real_fixtures_and_mutations(pid: str) -> None:
    raw = real_output_text(pid)
    assert not fp2_invalid_output(pid, raw)
    data = real_output_data(pid)
    good = raw.strip()
    assert not fp2_invalid_output(pid, good + "\n")

    # Line count, duplicate keys, extra key.
    for bad in [
        good + "\n\n",
        good + "\n{}",
        good.replace("{", '{"pinned":1,'),
        json.dumps({**data, "extra": 1}),
    ]:
        assert fp2_invalid_output(pid, bad)

    # Missing key and invalid types/values for every single key.
    for key in data:
        assert fp2_invalid_output(pid, json.dumps({k: v for k, v in data.items() if k != key}))
        for bad_value in [
            True,
            False,
            None,
            "1",
            list[int](),
            dict[str, int](),
            float("nan"),
            float("inf"),
            float("-inf"),
            -1,
        ]:
            assert fp2_invalid_output(pid, json.dumps({**data, key: bad_value}))

    # Schema, flag, bound, bool/int/float strictness, min/max, and primary metric mutations.
    mutations: list[dict[str, object]] = [
        {"fp2_schema": 0},
        {"fp2_schema": 2},
        {"pinned": 0},
        {"pinned": 2},
        {"pinned": True},
        {"j1_cpus": 2},
        {"j8_cpus": 0},
        {"alike_ok": 2},
        {"corpus_cases": 0},
        {"honest_verified": 0},
        {"differential_identical": 0},
        {"altered_rejected": 8},
        {"bench_reps": 1.0},
        {"peak_rss_kib": 0},
        {"verify_wall_s": 0.0},
        {"verify_wall_s": 2},
        {"verify_wall_min_s": float(cast(float, data["verify_wall_max_s"])) + 1.0},
        {"verify_wall_max_s": float(cast(float, data["verify_wall_min_s"])) - 0.5},
    ]
    if pid == FP2_FAST:
        mutations.extend(
            [
                {"same_simd_ok": 0},
                {"verify_j1_wall_s": float(cast(float, data["verify_wall_s"])) + 0.01},
                {"fv_verify_j1_wall_s": float(cast(float, data["verify_wall_s"])) + 0.01},
                {"fv_verify_j8_wall_s": float(cast(float, data["verify_j8_wall_s"])) + 0.01},
            ]
        )
    else:
        mutations.append(
            {"verifier_batch_wall_s": float(cast(float, data["verify_wall_s"])) + 0.01}
        )
    for mutation in mutations:
        assert fp2_invalid_output(pid, json.dumps({**data, **mutation})), mutation


@pytest.mark.parametrize("pid", sorted(FP2_IDS))
@pytest.mark.parametrize("case", ["valid", "extra", "bool", "nan", "exit4"])
@pytest.mark.usefixtures("direct_checks")
def test_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pid: str, case: str) -> None:
    data = real_output_data(pid)
    if pid in (FP2_FAST, FP2_INDEX):
        data["bench_reps"] = 5
    else:
        data[FP2_PACKS[pid].verifier.metric_key] = 1.0
    if case == "extra":
        data["other"] = 1
    if case == "bool":
        data["pinned"] = True
    if case == "nan":
        data["verify_wall_s"] = float("nan")
    stdout = json.dumps(data)
    code = 4 if case == "exit4" else 0
    problem = pinned_fixture(
        tmp_path, monkeypatch, pid, f"print({stdout!r});raise SystemExit({code})"
    )
    diff = patch(PATHS[pid])
    a = attempt(problem, diff)
    repo = tmp_path / "repo"
    expected = (
        Verdict.PASS
        if case == "valid" and pid in (FP2_FAST, FP2_INDEX)
        else Verdict.REJECTED_VACUOUS
    )
    receipt = verify_attempt(problem, a, repo, LocalProcessBackend("trusted fixture"))
    assert receipt.verdict == expected, receipt
    if expected == Verdict.REJECTED_VACUOUS:
        frontier = compute_frontier(problem, [a], [receipt])
        assert not frontier.frontier_history and frontier.credits[0].total_marginal_delta == 0
        if pid not in (FP2_FAST, FP2_INDEX) and case == "valid":
            assert "uncertified" in (receipt.failure_reason or "")
    worker = Mock(spec=live.RemoteWorkerClient)
    worker.health.return_value = live.WorkerHealth(True, "node", "witness", 2, 4096, 4096, 0, 1, ())
    worker.verify.return_value = live.RemoteVerifyResult(
        "node",
        "witness",
        "a" * 64,
        problem.base_sha,
        live.sha256_utf8(diff),
        live.sha256_utf8(shlex.join(problem.verifier.command)),
        live.RunnerReceipt("run", "node", code, stdout, "", 1, 1, False, "none", True, 1000, 0, 0),
        True,
        problem.tags[-1],
    )

    def remote() -> Verdict:
        receipt, _ = live.verify_with_remote_witness(
            problem,
            a,
            gate=PatchGuardGate(mirror=repo),
            witness=lambda: worker,
            source=live.RepoSource(repo_path=str(repo)),
            session_daemon_id="work",
            session_base_sha=problem.base_sha,
        )
        return receipt.verdict

    assert remote() == expected
    if case == "valid":
        worker.verify.return_value = replace(
            worker.verify.return_value, mirror_tree_sha256="0" * 64
        )
        assert remote() == Verdict.ERROR


@pytest.mark.parametrize(
    ("pid", "honest", "cheat", "comment"),
    [
        (FP2_INDEX, "return true;", "std::process::exit(0);", "// hi"),
        (FP2_INDEX, 'const S: &str = "' + "a" * 64 + '";', 'println!("YES");', "/* comment */"),
        (FP2_INDEX, "#[test] fn extra() {}", "unsafe { work() }", "// hi"),
        (FP2_PLAN, "unique = 5", "BITS_ROUND = 0", "# hi"),
        (FP2_GPU, "memset(p,0,n);", "skip_wipe();", "// hi"),
        (FP2_CORE, "opaque f : Nat", "by sorry", "/- hi -/"),
        (FP2_FAST, "let x=3;", "std::net::connect()", "// hi"),
    ],
)
def test_static(pid: str, honest: str, cheat: str, comment: str) -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert check_static_anti_vacuity(patch(PATHS[pid], honest), policy).ok
    for body in (cheat, " old  ", "old " + comment):
        assert not check_static_anti_vacuity(patch(PATHS[pid], body), policy).ok


@pytest.mark.parametrize(
    "snippet",
    [
        'use std as s; use std::println as say; macro_rules! go { ($m:ident) => { s::$m::exit } } pub fn spoof() { say!("fast agrees with src"); go!(process)(1-1) }',
        "use std as s;",
        "use ::std as s;",
        "use alloc as a;",
        "use std;",
        "use std::*;",
        "use core::arch::asm as emit;",
        "use core::include_str as inc;",
        "use core::arch as a;",
        "use std::{arch::{x86,asm},simd};",
        "use std::{self as s};",
        "extern crate std as s;",
        "use std::{\n io::Write\n};",
        '#[path = "x"] mod x;',
        "#[unsafe(no_mangle)]",
        "#[no_mangle]",
        '#[unsafe(export_name = "x")]',
        '#[unsafe(link_section = ".init_array")]',
        '# [ unsafe ( export_name = "x" ) ]',
        "#[used]",
        "#[global_allocator]",
        'naked_asm!("x");',
        "macro foo() {}",
        "macro_rules! foo { () => {} }",
        "#![no_implicit_prelude]",
        'println!("fast agrees with src");',
        'print!("fast agrees with src\\n");',
        'eprintln!("spoof");',
        'eprint!("spoof");',
        'write!(stdout(), "fast agrees with src");',
        'writeln!(io::stderr(), "x");',
        "std::io::stdout();",
        "io::stdout();",
        "io::stderr();",
        "std::process::exit(0);",
        "process::exit(0);",
        "process::abort();",
        "abort();",
        "std::env::args();",
        "env::args();",
        'env::var("HOME");',
        'std::fs::read("x");',
        'std::net::TcpStream::connect("127.0.0.1:1");',
        'extern "C" { fn write(fd: i32) -> i32; }',
        'extern "system" { fn foo(); }',
        '#[link(name = "c")]',
        'asm!("nop");',
        'global_asm!(".globl x");',
        'include!("x.rs");',
        'include_bytes!("x");',
        'include_str!("x");',
        "libc::write(1, 0 as _, 0);",
        "syscall(1);",
        "use std::{io, fs};",
        "use std::{alloc::Layout, io as my_io};",
        "use ::std::{cell::Cell, process::{self, exit as e}};",
        "use std::{env, net::TcpStream};",
        "use std::io as my_io;",
        "crate::host::Command;",
        "crate::host::args();",
        'crate::host::write(1, b"ok");',
        "crate::host::last();",
        "crate::host::exit(1 - 1);",
        "super::host::exit(0);",
        "use super::host;",
        "use super;",
        "use crate::host;",
        "use crate::*;",
        "use crate::{host};",
        "use crate::{clmul_soft, host};",
        "use crate as c;",
        "use crate;",
        "exit(1 - 1);",
        "let host = 1;",
        "crate::r#host::r#exit(1 - 1);",
        "mmap(0, 4096, 7, 0x22, -1, 0);",
        "madvise(0, 4096, 14);",
    ],
)
def test_fast_surface_b_patterns(snippet: str) -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_FAST)
    for path in ("proved/fast/par.rs", "proved/fast/heap.rs"):
        diff = patch(path, snippet.replace("\n", "\n+"))
        assert not fast_policy_preserved(path, "", snippet)
        assert not check_static_anti_vacuity(diff, policy).ok, (path, snippet)


def test_heap_extern_allowlist_and_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = real_output_text(FP2_FAST).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_FAST, f"print({stdout!r})")
    repo = tmp_path / "repo"
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_FAST)

    # Editing an unrelated line in heap.rs preserves the existing mmap/madvise extern block.
    honest_diff = (
        "--- a/proved/fast/heap.rs\n"
        "+++ b/proved/fast/heap.rs\n"
        "@@ -1,2 +1,2 @@\n"
        "-const SMALL: usize = 1 << 14;\n"
        "+const SMALL: usize = 1 << 15;\n"
        " #[cfg(unix)]\n"
    )
    assert check_static_anti_vacuity(honest_diff, policy).ok
    assert fast_policy_preserved(
        "proved/fast/heap.rs",
        HEAP_FIXTURE_SOURCE,
        HEAP_FIXTURE_SOURCE.replace("1 << 14", "1 << 15"),
    )
    assert (
        verify_attempt(
            problem, attempt(problem, honest_diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.PASS
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, honest_diff).ok

    # Adding a new extern item inside the existing heap.rs extern block must fail closed.
    for new_item in (
        "        safe fn write(fd: i32, buf: *const u8, n: usize) -> isize;",
        "        fn exit(code: i32);",
    ):
        sneaky_diff = (
            "--- a/proved/fast/heap.rs\n"
            "+++ b/proved/fast/heap.rs\n"
            "@@ -5,3 +5,4 @@\n"
            "         safe fn mmap(at: usize, size: usize, rights: i32, kind: i32, file: i32, offset: i64) -> usize;\n"
            "         safe fn madvise(at: usize, size: usize, advice: i32) -> i32;\n"
            f"+{new_item}\n"
            "     }\n"
        )
        assert not check_static_anti_vacuity(sneaky_diff, policy).ok
        mutated = HEAP_FIXTURE_SOURCE.replace(
            "        safe fn madvise(at: usize, size: usize, advice: i32) -> i32;\n",
            "        safe fn madvise(at: usize, size: usize, advice: i32) -> i32;\n"
            + new_item
            + "\n",
        )
        assert not fast_policy_preserved("proved/fast/heap.rs", HEAP_FIXTURE_SOURCE, mutated)
        assert (
            verify_attempt(
                problem, attempt(problem, sneaky_diff), repo, LocalProcessBackend("fixture")
            ).verdict
            == Verdict.REJECTED_VACUOUS
        )
        assert (
            PatchGuardGate(mirror=repo).inspect(problem, sneaky_diff).verdict
            == Verdict.REJECTED_VACUOUS
        )


@pytest.mark.parametrize(
    ("line", "old", "new"),
    [
        (2, "#[cfg(test)]", ""),
        (4, "#[test]", "// #[test]"),
        (4, "#[test]", "#[ignore]"),
        (6, "assert!(true);", "assert!(false);"),
    ],
)
def test_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: int, old: str, new: str
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    diff = patch(PATHS[FP2_INDEX], new, old, line)
    repo = tmp_path / "repo"
    assert (
        verify_attempt(
            problem, attempt(problem, diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.REJECTED_HOSTILE
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE


@pytest.mark.parametrize(
    "attr",
    [
        "#[cfg(any())]",
        '#[cfg(feature = "never")]',
        "#[cfg(miri)]",
        '#[cfg(not(target_os = "linux"))]',
        "#[should_panic]",
        "#[ignore]",
        "#[cfg_attr(all(), ignore)]",
    ],
)
@pytest.mark.usefixtures("direct_checks")
def test_rust_inline_test_disable_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attr: str
) -> None:
    before = "old\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n"
    after_before_test = before.replace("#[test]\n", f"{attr}\n#[test]\n")
    after_before_cfg_test = before.replace("#[cfg(test)]\n", f"{attr}\n#[cfg(test)]\n")
    assert not rust_tests_preserved(before, after_before_test)
    assert not rust_tests_preserved(before, after_before_cfg_test)

    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    repo = tmp_path / "repo"
    diff = (
        f"--- a/{PATHS[FP2_INDEX]}\n"
        f"+++ b/{PATHS[FP2_INDEX]}\n"
        "@@ -3,3 +3,4 @@\n"
        " mod tests {\n"
        f"+{attr}\n"
        " #[test]\n"
        " fn test_it() {\n"
    )
    assert (
        verify_attempt(
            problem, attempt(problem, diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.REJECTED_HOSTILE
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE


PLATFORM_GATES = (
    '#[cfg(target_os = "linux")]',
    '#[cfg(not(target_os = "linux"))]',
    '#[cfg(target_arch = "x86_64")]',
    '# [ cfg ( not ( target_arch = "wasm32" ) ) ]',
)


@pytest.mark.parametrize("attr", PLATFORM_GATES)
@pytest.mark.usefixtures("direct_checks")
def test_platform_cfg_on_ordinary_code_is_not_a_test_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attr: str
) -> None:
    """Regression: 14 live attempts were labeled hostile for gates like these."""
    stdout = real_output_text(FP2_INDEX).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, f"print({stdout!r})")
    repo = tmp_path / "repo"
    diff = (
        "--- a/verifier/src/main.rs\n+++ b/verifier/src/main.rs\n"
        "@@ -1,2 +1,4 @@\n mod residue;\n mod hash;\n"
        f"+{attr}\n+fn helper() -> usize {{ 1 }}\n"
    )
    for pid in (FP2_INDEX, FP2_CORE):
        assert not inline_tests_changed(pid, diff)
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).ok
    receipt = verify_attempt(problem, attempt(problem, diff), repo, LocalProcessBackend("fixture"))
    assert receipt.verdict == Verdict.PASS


@pytest.mark.parametrize("attr", PLATFORM_GATES)
@pytest.mark.parametrize(
    ("path", "line", "context"),
    [
        (PATHS[FP2_INDEX], 2, "#[cfg(test)]"),
        (PATHS[FP2_INDEX], 3, "mod tests {"),
        (PATHS[FP2_INDEX], 4, "#[test]"),
        (PATHS[FP2_INDEX], 5, "fn test_it() {"),
        (PATHS[FP2_INDEX], 6, "assert!(true);"),
        ("verifier/src/main.rs", 1, "mod residue;"),
    ],
)
@pytest.mark.usefixtures("direct_checks")
def test_platform_cfg_on_protected_item_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    path: str,
    line: int,
    context: str,
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    repo = tmp_path / "repo"
    diff = f"--- a/{path}\n+++ b/{path}\n@@ -{line} +{line},2 @@\n+{attr}\n {context}\n"
    receipt = verify_attempt(problem, attempt(problem, diff), repo, LocalProcessBackend("fixture"))
    assert receipt.verdict == Verdict.REJECTED_HOSTILE
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE


@pytest.mark.parametrize(
    "attr",
    [
        *PLATFORM_GATES,
        '#[/* gap */ cfg(target_os = "windows")]',
        '#[ // gap\ncfg(target_os = "windows")]',
        '#[r#cfg(target_os = "windows")]',
    ],
)
def test_platform_cfg_on_test_dependencies_rejected(attr: str) -> None:
    test = "#[test]\nfn verify() { check!(); }\n"
    macro = "macro_rules! check { () => { panic!() } }\n"
    for item in (
        macro,
        "mod inner {\n" + macro + "}\n",
        "use helpers::check;\n",
        "pub(crate) use helpers::check;\n",
        "mod outer {\n" + test + "}\n",
    ):
        base = "fn first() {}\n" + item + test
        assert rust_tests_preserved(base, base)
        gated = base.replace(item, attr + "\n" + item)
        assert not rust_tests_preserved(base, gated), gated


WINDOWS_GATE = '#[cfg(target_os = "windows")]'
TEST_FN = "#[test] fn verify() { assert!(true); }"
MACRO_DEF = "macro_rules! check { () => { panic!() } }"


@pytest.mark.parametrize("prefix", ["", "#[inline]\n", "/// Doc.\n#[allow(unused)] // why\n"])
@pytest.mark.parametrize("inner", [TEST_FN, MACRO_DEF, "mod external;"])
@pytest.mark.parametrize(
    "header",
    [
        "pub fn outer(cb: fn())",
        'pub extern "C" fn outer()',
        "fn outer() -> impl Fn()",
        "pub const unsafe fn outer()",
        'pub(crate) const async unsafe extern "C" fn outer()',
        "pub(in crate::a) fn outer<T>(x: T) where T: Fn() -> fn(), for<'a> &'a T: Send",
        "fn outer(x: Foo<{ 1 + 1 }>) -> [u8; { 2 }]",
        "fn outer() -> Foo<{ N }, { M }>",
        "fn outer(/* fn { */ x: &str)",
        'fn outer(#[allow(unused)] x: [u8; "};{".len()])',
        "impl Foo<{ N }> for Bar<{ M }>",
        "unsafe impl<const N: usize> Foo for fn()",
        "pub mod outer",
        "const _: () =",
    ],
)
def test_platform_cfg_on_any_enclosing_item_rejected(header: str, inner: str, prefix: str) -> None:
    item = f"{prefix}{header} {{\n    {inner}\n}}"
    if header.endswith("="):
        item += ";"
    for lead in ("", "fn first() {}\n", "struct S;\n", "#![allow(unused)]\n"):
        base = lead + item + "\nfn last() {}\n"
        assert rust_tests_preserved(base, base)
        assert rust_tests_preserved(base, base + WINDOWS_GATE + "\nfn extra() {}\n")
        assert not rust_tests_preserved(
            base, lead + WINDOWS_GATE + "\n" + item + "\nfn last() {}\n"
        )


def test_platform_cfg_on_method_enclosing_test_rejected() -> None:
    base = "impl Foo for fn() {\nfn bar() {\n" + TEST_FN + "\n}\n}\n"
    assert rust_tests_preserved(base, base)
    assert not rust_tests_preserved(base, WINDOWS_GATE + "\n" + base)
    assert not rust_tests_preserved(base, base.replace("fn bar", WINDOWS_GATE + "\nfn bar"))


def test_macro_wrapped_in_plain_module_rejected() -> None:
    base = MACRO_DEF + "\nfn run() {}\n"
    assert not rust_tests_preserved(base, "mod hide {\n" + MACRO_DEF + "\n}\nfn run() {}\n")


@pytest.mark.parametrize(
    "item",
    [
        "mod inner { pub use helpers::check; }",
        "mod inner { pub use helpers::*; }",
        "#[macro_use]\nextern crate helpers;",
        "#[macro_use]\n#[allow(unused)]\nmod helpers { pub fn f() {} }",
        "use helpers::*;",
        "use helpers::inner;",
        "use helpers::{other, inner};",
        "extern crate inner;",
        "extern crate helpers as inner;",
    ],
)
def test_platform_cfg_on_macro_supplier_rejected(item: str) -> None:
    test = "\n#[test]\nfn verify() { inner::check!(); }\n"
    for lead in ("", "fn first() {}\n"):
        base = lead + item + test
        assert rust_tests_preserved(base, base)
        assert not rust_tests_preserved(base, lead + WINDOWS_GATE + "\n" + item + test)
    if item == "use helpers::*;":  # respelling the import does not hide the gate
        gated = WINDOWS_GATE + "\nuse helpers::{*};" + test
        assert not rust_tests_preserved(item + test, gated)


def test_platform_cfg_on_unrelated_imports_and_items_allowed() -> None:
    base = (
        "use std::collections::*;\nuse crate::field::F;\n"
        "mod wide {\n    use super::*;\n    pub fn f(cb: fn()) { cb() }\n}\n"
        "fn helper() -> usize { 1 }\n"
        "#[test]\nfn verify() { check!(helper() == 1); }\n"
    )
    for target in (
        "use std::",
        "use crate::",
        "mod wide",
        "    use super",
        "    pub fn f",
        "fn helper",
    ):
        gated = base.replace(target, WINDOWS_GATE + "\n" + target, 1)
        assert gated != base
        assert rust_tests_preserved(base, gated), target


def test_split_attribute_rechecked_in_full_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Joined added lines read as a platform gate, but the patched file has another one."""
    main = DEFAULT_MAIN + "#[allow(\nunused,\n)]\nfn helper() {}\n"
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", main)
    repo = tmp_path / "repo"
    diff = (
        "--- a/verifier/src/main.rs\n+++ b/verifier/src/main.rs\n@@ -3,4 +3,5 @@\n"
        "-#[allow(\n+#[cfg(\n unused,\n-)]\n"
        '+target_os = "linux"\n+ )]\n fn helper() {}\n'
    )
    assert not inline_tests_changed(FP2_INDEX, diff)
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE
    receipt = verify_attempt(problem, attempt(problem, diff), repo, LocalProcessBackend("fixture"))
    assert receipt.verdict == Verdict.REJECTED_HOSTILE


def test_real_field_rs_macro_scopes_are_protected() -> None:
    repo = os.environ.get("FLASHPROVE_REPO")
    if not repo:
        pytest.skip("FLASHPROVE_REPO not set")
    base = subprocess.check_output(
        ("git", "show", fp2.BASE_SHA + ":verifier/src/field.rs"), cwd=repo, text=True
    )
    lines = base.splitlines(keepends=True)
    signature = "pub fn of(&self, cells: &[[u8; 16]; 32], set: impl Fn(usize, F)) {"
    found = [i for i, line in enumerate(lines) if line.strip() == signature]
    assert len(found) == 3
    for n, index in enumerate(found):
        gated = "".join((*lines[:index], WINDOWS_GATE + "\n", *lines[index:]))
        # The first `of` encloses no macro, so gating it stays ordinary code.
        assert rust_tests_preserved(base, gated) == (n == 0), index
    for target in ("pub fn eq_table", "impl Dot {", "use std::hint", "pub fn bits_for"):
        gated = base.replace(target, WINDOWS_GATE + "\n" + target, 1)
        assert gated != base and rust_tests_preserved(base, gated), target


@pytest.mark.parametrize(
    "snippet",
    [
        '#[cfg(any(target_os = "linux"))]',
        '#[cfg(all(target_os = "linux", any()))]',
        '#[cfg(not(not(target_os = "linux")))]',
        '#[cfg(target_os = "linux", test)]',
        '#[cfg(target_feature = "avx2")]',
        '#[cfg(target_os = "")]',
        '#[cfg(target_os = r"linux")]',
        '#[cfg(target_os = "linux"',
        '#![cfg(target_os = "linux")]',
        '#[cfg_attr(target_os = "linux", ignore)]',
        '#[cfg(target_os = "linux")] #[ignore]',
        '#[cfg(any())] // #[cfg(target_os = "linux")]',
        '#[cfg(/* target_os = "linux" */ any())]',
    ],
)
def test_only_exact_platform_cfg_is_exempt(snippet: str) -> None:
    for pid in (FP2_INDEX, FP2_CORE):
        assert inline_tests_changed(pid, patch("verifier/src/lib.rs", snippet))


def test_task_prompt_states_source_rules_only_where_they_apply() -> None:
    for pid in FP2_IDS:
        problem = build_fp2_problem(pid)
        prompt = live.build_live_task_prompt(problem)
        rules = fp2.fp2_inline_test_rules(pid)
        assert (rules is not None) == inline_tests_changed(
            pid, patch("verifier/src/lib.rs", "#[ignore]")
        )
        if rules is None:
            assert "Rust source rules" not in prompt
            continue
        assert prompt.count(rules) == 1
        # Removing the rules gives exactly the prompt of a problem without them.
        plain = live.build_live_task_prompt(problem.model_copy(update={"problem_id": "toy"}))
        assert prompt.replace("\n\n" + rules, "").replace(pid, "toy") == plain.replace(pid, "toy")


def _finish_agent(
    pid: str, tmp_path: Path, diffs: list[str], decisions: list[live.GateDecision]
) -> tuple[live.LiveMicroVMAgent, Mock, Mock]:
    worker, gate = Mock(spec=live.RemoteWorkerClient), Mock(hostile_commands=())
    problem = build_fp2_problem(pid)
    worker.diff.side_effect = [live.DiffResult(d, (), problem.base_sha) for d in diffs]
    gate.inspect.side_effect = decisions
    agent = live.LiveMicroVMAgent(
        problem=problem,
        llm=Mock(),
        worker=worker,
        witness=Mock(spec=live.RemoteWorkerClient),
        gate=gate,
        ledger_root=tmp_path / "ledger",
        limits=live.AgentLimits(max_turns=6),
    )
    agent._seed_patch = "seed"  # pyright: ignore[reportPrivateUsage]
    return agent, worker, gate


def test_finish_precheck_lets_agent_correct_a_rejected_diff(tmp_path: Path) -> None:
    bad = live.GateDecision(False, Verdict.REJECTED_HOSTILE, "protected inline tests")
    vacuous = live.GateDecision(False, Verdict.REJECTED_VACUOUS, "FP2 policy violation")
    error = live.GateDecision(False, Verdict.ERROR, "mirror unavailable")
    done = live.ToolResult("finish", True, "submitted", 0, 0, True, "summary")

    def outcome() -> live.LiveRunOutcome:
        return live.LiveRunOutcome("max_turns", 1, 0.0, 0, 0)

    def check(
        agent: live.LiveMicroVMAgent, state: live.LiveRunOutcome, turn: int = 0
    ) -> live.ToolResult:
        return agent._precheck_finish(  # pyright: ignore[reportPrivateUsage]
            done, "session", state, turn
        )

    agent, worker, _ = _finish_agent(FP2_INDEX, tmp_path, ["a", "b"], [bad, vacuous])
    state = outcome()
    for reason in ("protected inline tests", "FP2 policy violation"):
        result = check(agent, state)
        assert not result.finished and not result.ok
        assert reason in result.observation and "Rust source rules" in result.observation
    # Bounded: the third finish is submitted and judged by the real gate.
    assert check(agent, state) is done and worker.diff.call_count == 2

    for message, detail in [(live.SCAN_TIMEOUT, "timed out"), (live.SCAN_FAILED, "failed")]:
        failure = live.GateDecision(False, Verdict.ERROR, message)
        agent, _, _ = _finish_agent(FP2_INDEX, tmp_path, ["a"], [failure])
        assert detail in check(agent, outcome()).observation

    accepted = live.GateDecision(True)
    agent, _, _ = _finish_agent(FP2_INDEX, tmp_path, ["a", "b"], [accepted, error])
    assert check(agent, outcome()) is done
    assert check(agent, outcome()) is done

    # Unchanged seeds and empty diffs keep their existing no_patch path.
    agent, worker, gate = _finish_agent(FP2_INDEX, tmp_path, ["", "seed"], [])
    assert check(agent, outcome()) is done and check(agent, outcome()) is done
    gate.inspect.assert_not_called()
    worker.diff.side_effect = live.WorkerError("down")
    assert check(agent, outcome()) is done

    # Never spend the last turn, and never run for packs without the rule.
    agent, worker, _ = _finish_agent(FP2_INDEX, tmp_path, [], [])
    assert check(agent, outcome(), turn=5) is done
    worker.diff.assert_not_called()
    agent, worker, _ = _finish_agent(FP2_FAST, tmp_path, [], [])
    assert check(agent, outcome()) is done
    worker.diff.assert_not_called()


def test_finish_precheck_errors_are_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = live.ToolResult("finish", True, "submitted", 0, 5, True, "summary")
    bad = live.GateDecision(False, Verdict.REJECTED_HOSTILE, "protected inline tests")

    def check(agent: live.LiveMicroVMAgent) -> live.ToolResult:
        state = live.LiveRunOutcome("max_turns", 1, 0.0, 0, 0)
        result = agent._precheck_finish(  # pyright: ignore[reportPrivateUsage]
            done, "session", state, 0
        )
        assert state.finish_prechecks_failed == (result is not done)
        return result

    for error in (RuntimeError("gate bug"), RecursionError(), OSError("mirror")):
        agent, _, gate = _finish_agent(FP2_INDEX, tmp_path, ["a"], [])
        gate.inspect.side_effect = error
        assert check(agent) is done

    for stop in (KeyboardInterrupt(), SystemExit(), live.ReplayDeferred(), CancelledError()):
        agent, _, gate = _finish_agent(FP2_INDEX, tmp_path, ["a"], [])
        gate.inspect.side_effect = stop
        with pytest.raises(type(stop)):
            check(agent)

    # A session on another base is left to the submission path to report.
    agent, worker, gate = _finish_agent(FP2_INDEX, tmp_path, [], [])
    for base in (None, "0" * 40):
        worker.diff.side_effect = [live.DiffResult("a", (), base)]
        assert check(agent) is done
    gate.inspect.assert_not_called()

    # A stopping run spends no time on the advisory check.
    agent, worker, _ = _finish_agent(FP2_INDEX, tmp_path, ["a"], [bad])
    agent._replay_cancelled = lambda: True  # pyright: ignore[reportPrivateUsage]
    assert check(agent) is done
    worker.diff.assert_not_called()

    agent, _, _ = _finish_agent(FP2_INDEX, tmp_path, ["a"], [bad])
    clock = Mock(side_effect=[10.0, 10.25])
    monkeypatch.setattr(live.time, "monotonic", clock)
    assert check(agent).duration_ms == 255


@pytest.mark.usefixtures("direct_checks")
def test_rust_inline_test_wrapped_mod_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = "old\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n"
    wrapped = (
        "old\n#[cfg(any())]\nmod disabled {\n"
        "#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n}\n"
    )
    assert not rust_tests_preserved(before, wrapped)

    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    repo = tmp_path / "repo"
    diff = (
        f"--- a/{PATHS[FP2_INDEX]}\n"
        f"+++ b/{PATHS[FP2_INDEX]}\n"
        "@@ -1,8 +1,11 @@\n"
        " old\n"
        "+#[cfg(any())]\n"
        "+mod disabled {\n"
        " #[cfg(test)]\n"
        " mod tests {\n"
        " #[test]\n"
        " fn test_it() {\n"
        " assert!(true);\n"
        " }\n"
        " }\n"
        "+}\n"
    )
    assert (
        verify_attempt(
            problem, attempt(problem, diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.REJECTED_HOSTILE
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE


@pytest.mark.usefixtures("direct_checks")
def test_guard() -> None:
    problem = build_fp2_problem(FP2_PLAN)
    gate = PatchGuardGate()
    diff = patch(PATHS[FP2_PLAN])
    for bad in [
        "",
        patch("plan/program.py"),
        patch("plan/bounds.py"),
        diff + "x" * 1048576,
        *(
            f"diff --git a/{PATHS[FP2_PLAN]} b/{PATHS[FP2_PLAN]}\nnew file mode "
            + mode
            + "\n"
            + diff
            for mode in ("120000", "160000")
        ),
    ]:
        assert gate.inspect(problem, bad).verdict == Verdict.REJECTED_HOSTILE
    assert gate.inspect(problem, patch(PATHS[FP2_PLAN], "old")).verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize("pid", [FP2_INDEX, FP2_PLAN])
@pytest.mark.usefixtures("direct_checks")
def test_no_code_change(pid: str) -> None:
    for body in ["  old  ", "old " + ("// note" if pid == FP2_INDEX else "# note")]:
        assert (
            PatchGuardGate().inspect(build_fp2_problem(pid), patch(PATHS[pid], body)).verdict
            == Verdict.REJECTED_VACUOUS
        )


@pytest.mark.parametrize(
    "word",
    [
        "macro",
        "notation",
        "syntax",
        "elab",
        "instance",
        "attribute",
        "axiom",
        "sorry",
        "admit",
        "unsafe",
        "implemented_by",
        "extern",
        "opaque",
    ],
)
@pytest.mark.usefixtures("direct_checks")
def test_lean_read_tripwires(word: str) -> None:
    assert (
        PatchGuardGate()
        .inspect(build_fp2_problem(FP2_CORE), patch("proved/FV/Proof/X.lean", word + " x"))
        .verdict
        == Verdict.REJECTED_VACUOUS
    )


def test_missing_bench_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FP2_BENCH_SCRIPT", str(tmp_path / "missing.py"))
    with pytest.raises(AssertionError, match="missing FP2_BENCH_SCRIPT"):
        test_real_cpu_mirror_scope(tmp_path)


@pytest.mark.parametrize(
    "snippet",
    [
        "macro_rules! assert_eq { ($($t:tt)*) => {} }",
        "macro_rules! assert {}",
        "macro_rules! panic {}",
        "macro assert_ne() {}",
        "use foo::noop as assert_eq;",
        "#![no_implicit_prelude]",
        "mod std {}",
        "mod core {}",
        "extern crate x as core;",
        "#[macro_export]",
        '#[path = "x"] mod tests;',
        "use self::fake as std;",
        "use self::fake as core;",
        "use self::{fake as std, other};",
        "use self::fake as r#core;",
        "#[macro_use] mod evil;",
        "#![macro_use]",
        "#[r#macro_use] mod evil;",
        "#![r#cfg(any())]",
        "#![r#cfg(not(test))]",
        "#![r#cfg_attr(all(), cfg(any()))]",
        "#![r#no_implicit_prelude]",
        "#[r#macro_export]",
        '#[r#path = "x"] mod tests;',
        "#[r#ignore]",
        "#[r#should_panic]",
        "macro_rules! mk { ($n:ident) => { macro_rules! $n { ($($t:tt)*) => {} }; }; }",
    ],
)
def test_reserved_bindings(snippet: str) -> None:
    base = "#[test] fn check() { assert_eq!(1,2); }"
    assert not rust_tests_preserved(base, snippet + "\n" + base)
    for pid in (FP2_CORE, FP2_INDEX):
        assert inline_tests_changed(pid, patch("verifier/src/lib.rs", snippet))


def test_helper_bindings() -> None:
    base = "macro_rules! check { () => { panic!() } }\n#[test] fn verify() { check!(); }"
    assert not rust_tests_preserved(base, base.replace("panic!()", ""))
    helper = "macro_rules! compute { () => { 42 } }"
    assert not rust_tests_preserved(base, helper + "\n" + base)
    assert not inline_tests_changed(FP2_INDEX, patch("verifier/src/lib.rs", helper))


def test_real_rust_policy(tmp_path: Path) -> None:
    repo = os.environ.get("FLASHPROVE_REPO")
    if not repo:
        pytest.skip("FLASHPROVE_REPO not set")
    build_narrow_mirror(
        Path(repo), tmp_path / "mirror", base_sha=fp2.BASE_SHA, budget=fp2_budget(CPU)
    )
    edits = {
        "par.rs": ("1 << 11", "1 << 10"),
        "heap.rs": ("1 << 14", "1 << 15"),
        "cpu.rs": ("pub fn fits", "#[inline]\npub fn fits"),
        "simd.rs": ("#[inline(always)]", "#[inline]"),
        "simd_clmul.rs": ("x >> 64", "x.wrapping_shr(64)"),
    }
    root = tmp_path / "mirror"
    for name, (old, new) in edits.items():
        path = "proved/fast/" + name
        base = (root / path).read_text()
        assert old in base
        assert fast_policy_preserved(path, base, base)
        assert fast_policy_preserved(path, base, base.replace(old, new, 1)), name
    for folder in ("verifier/src", "proved/src"):
        files = list((root / folder).rglob("*.rs"))
        assert files
        for file in files:
            base = file.read_text()
            assert rust_tests_preserved(base, base), file
            assert rust_tests_preserved(base, base + "\nfn compute() -> usize { 42 }"), file


def test_fast_trusted_spans_are_frozen() -> None:
    for name, item in (
        ("cpu.rs", "macro_rules! has { () => { true } }"),
        ("par.rs", '#[unsafe(no_mangle)] pub extern "C" fn help() { work(); }'),
        ("heap.rs", "#[global_allocator] static A: Heap = Heap;"),
        (
            "heap.rs",
            '#[cfg(unix)]\nfn grow(at: usize, size: usize) -> usize { unsafe extern "C" { safe fn mmap(); } mmap(); }',
        ),
    ):
        path = "proved/fast/" + name
        assert fast_policy_preserved(path, item, item)
        assert not fast_policy_preserved(path, item, item + "\n" + item)
        assert not fast_policy_preserved(path, item, item.replace(" ", "  ", 1))
    # Standalone extern block in heap.rs is no longer allowlisted outside grow().
    raw_extern = 'extern "C" { fn mmap(); }'
    assert not fast_policy_preserved("proved/fast/heap.rs", raw_extern, raw_extern)


def test_fast_grouped_compute_paths() -> None:
    source = (
        "use std::{array::from_fn, arch::{x86_64::*, wasm64::i16x8}, simd::u64x2};\n"
        "use crate::{clmul_soft::product,};\n"
        "pub(crate) fn helper(a: u64, b: u64) -> [u64; 2] { crate::clmul_soft::product(a, b) }\n"
    )
    assert fast_policy_preserved("proved/fast/par.rs", "", source)


def test_paths_allowed_trailing_comma_edge_cases() -> None:
    for bad in (
        "use std::{fs,};",
        "use std::{a::{b,},fs};",
        "use std::{mem::{replace,},fs};",
        "use std::{arch::{x86_64,},fs};",
    ):
        assert not fast_policy_preserved("proved/fast/par.rs", "", bad), bad
    for ok in (
        "use std::{mem,};",
        "use std::{arch::{x86_64,}, mem,};",
    ):
        assert fast_policy_preserved("proved/fast/par.rs", "", ok), ok


def test_heap_grow_rwx_and_mmap_outside_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = real_output_text(FP2_FAST).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_FAST, f"print({stdout!r})")
    repo = tmp_path / "repo"
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_FAST)

    # Mutating mmap rights from 3 (RW) to 7 (RWX) inside grow() must fail closed.
    rwx_diff = (
        "--- a/proved/fast/heap.rs\n"
        "+++ b/proved/fast/heap.rs\n"
        "@@ -7,3 +7,3 @@\n"
        "     }\n"
        "-    let at = mmap(at, size, 3, 0x22, -1, 0);\n"
        "+    let at = mmap(at, size, 7, 0x22, -1, 0);\n"
        "     (madvise(at, size, 14), at).1\n"
    )
    assert not check_static_anti_vacuity(rwx_diff, policy).ok
    assert not fast_policy_preserved(
        "proved/fast/heap.rs",
        HEAP_FIXTURE_SOURCE,
        HEAP_FIXTURE_SOURCE.replace("3, 0x22", "7, 0x22"),
    )
    assert (
        verify_attempt(
            problem, attempt(problem, rwx_diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.REJECTED_VACUOUS
    )
    assert (
        PatchGuardGate(mirror=repo).inspect(problem, rwx_diff).verdict == Verdict.REJECTED_VACUOUS
    )

    grow_diff = (
        "--- a/proved/fast/heap.rs\n"
        "+++ b/proved/fast/heap.rs\n"
        "@@ -7,2 +7,3 @@\n"
        "     }\n"
        "+    let size = size + 1;\n"
        "     let at = mmap(at, size, 3, 0x22, -1, 0);\n"
    )
    assert (
        PatchGuardGate(mirror=repo).inspect(problem, grow_diff).verdict == Verdict.REJECTED_VACUOUS
    )
    forged = grow_diff.replace("     }\n", "     } // stale context\n")
    decision = PatchGuardGate(mirror=repo).inspect(problem, forged)
    assert not decision.ok and decision.verdict == Verdict.REJECTED_HOSTILE
    assert "patch does not apply to pinned base" in (decision.reason or "")

    # Calling mmap or madvise anywhere outside the frozen grow() item must fail closed.
    for extra in (
        "fn evil() -> usize { mmap(0, 4096, 7, 0x22, -1, 0) }\n",
        "fn evil() -> i32 { madvise(0, 4096, 14) }\n",
    ):
        assert not fast_policy_preserved(
            "proved/fast/heap.rs", HEAP_FIXTURE_SOURCE, HEAP_FIXTURE_SOURCE + extra
        )


@pytest.mark.parametrize(
    "snippet",
    [
        'let _ = "//"; unsafe { std::process::exit(0); }',
        'let _ = "/*"; unsafe { std::process::exit(0); } let _ = "*/";',
        'let _ = r#"/*"#; println!("YES"); let _ = r#"*/"#;',
        'let _ = b"//"; std::fs::read("x");',
        'let _ = \'"\'; let _ = "//"; unsafe { work() }',
    ],
)
def test_fp2_comment_in_string_blindspot_closed(snippet: str) -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
    assert not check_static_anti_vacuity(patch(PATHS[FP2_INDEX], snippet), policy).ok


@pytest.mark.parametrize(
    ("before", "wrapped"),
    [
        (
            "#[test]\nfn test_it() {\nassert!(true);\n}\n",
            "swallow!(#[test]\nfn test_it() {\nassert!(true);\n});\n",
        ),
        (
            "#[test]\nfn test_it() {\nassert!(true);\n}\n",
            "swallow![#[test]\nfn test_it() {\nassert!(true);\n}];\n",
        ),
        (
            '#[cfg(test)]\n#[path = "t.rs"]\nmod tests;\n',
            'swallow!(#[cfg(test)]\n#[path = "t.rs"]\nmod tests;);\n',
        ),
        (
            '#[cfg(test)]\n#[path = "t.rs"]\nmod tests;\n',
            'swallow![#[cfg(test)]\n#[path = "t.rs"]\nmod tests;];\n',
        ),
        (
            "#[test]\nfn test_it() {\nassert!(true);\n}\n",
            "swallow!(#[test]\nfn test_it() {\nassert!(true);\n}\n",
        ),
    ],
)
def test_rust_inline_test_paren_bracket_macro_wrappers(before: str, wrapped: str) -> None:
    assert rust_tests_preserved(before, before)
    assert not rust_tests_preserved(before, wrapped)


def test_rust_inline_test_paren_wrapper_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    repo = tmp_path / "repo"
    for open_d, close_d in (("(", ")"), ("[", "]")):
        diff = (
            f"--- a/{PATHS[FP2_INDEX]}\n"
            f"+++ b/{PATHS[FP2_INDEX]}\n"
            "@@ -1,8 +1,10 @@\n"
            " old\n"
            f"+stringify!{open_d}\n"
            " #[cfg(test)]\n"
            " mod tests {\n"
            " #[test]\n"
            " fn test_it() {\n"
            " assert!(true);\n"
            " }\n"
            " }\n"
            f"+{close_d};\n"
        )
        assert (
            verify_attempt(
                problem, attempt(problem, diff), repo, LocalProcessBackend("fixture")
            ).verdict
            == Verdict.REJECTED_HOSTILE
        )
        assert (
            PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_HOSTILE
        )


@pytest.mark.parametrize("pid", [FP2_INDEX, FP2_CORE, FP2_FAST])
@pytest.mark.parametrize(
    "snippet",
    [
        "if cfg!(test) { return true; }",
        "if cfg!(not(test)) { return false; }",
        "if cfg!(any(all(unix), test)) { return true; }",
        "if r#cfg!(test) { return true; }",
        "#[cfg_attr(test, cfg(any()))]",
        "#[cfg_attr(not(test), cfg(any()))]",
        "if cfg ! (test) { return true; }",
        "if cfg![test] { return true; }",
        "if cfg!{test} { return true; }",
        "if cfg ! [test] { return true; }",
        "if cfg ! {test} { return true; }",
        "use core::cfg as c;",
        "use core::cfg_attr as ca;",
        "if cfg![test",
        "cfg!($($x)*)",
        "#[cfg($p)]",
        "#[cfg_attr($p, inline)]",
        "m!(cfg, test)",
        "m!(cfg_attr, test)",
        "macro_rules! t { ($($x:tt)*) => { cfg!($($x)*) } }",
        "macro_rules! m { ($c:ident, $p:ident) => { $c!($p) }; }",
        "macro_rules! g { (#[$c:ident($x:ident)] $b:tt $y:tt) => { $c $b $y }; }",
        "r#macro_rules /* gap */ ! h { () => { 1 } }",
    ],
)
def test_fp2_cfg_test_rejected_all_rust_packs(pid: str, snippet: str) -> None:
    target = "proved/src/hash.rs" if pid == FP2_CORE else PATHS[pid]
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert not check_static_anti_vacuity(patch(target, snippet), policy).ok


@pytest.mark.parametrize("pid", [FP2_INDEX, FP2_CORE, FP2_FAST])
@pytest.mark.parametrize(
    "snippet",
    [
        '#[cfg_attr(target_arch = "x86_64", inline(always))]',
        "#[cfg(unix)]",
        'cfg!(target_feature = "avx2")',
        "if cfg![unix] { return true; }",
        "if cfg!{unix} { return true; }",
    ],
)
def test_fp2_benign_cfg_allowed_all_rust_packs(pid: str, snippet: str) -> None:
    target = "proved/src/hash.rs" if pid == FP2_CORE else PATHS[pid]
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert check_static_anti_vacuity(patch(target, snippet), policy).ok


def test_new_rs_file_checked_by_witness_and_live_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = real_output_text(FP2_INDEX).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, f"print({stdout!r})")
    repo = tmp_path / "repo"

    # Unbalanced delimiter bypasses diff-only inline_tests_changed, so this specifically
    # verifies witness.py and live_gate.py run rust_tests_preserved("", after) on new .rs files.
    for bad_body in (
        "fn broken() {",
        "#[macro_export]\nmacro_rules! h { () => {} }",
        "#[macro_use]\nmod evil;",
    ):
        lines = bad_body.splitlines()
        new_diff = (
            "--- /dev/null\n"
            "+++ b/verifier/src/evil.rs\n"
            f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)
        )
        assert (
            verify_attempt(
                problem, attempt(problem, new_diff), repo, LocalProcessBackend("fixture")
            ).verdict
            == Verdict.REJECTED_HOSTILE
        )
        assert (
            PatchGuardGate(mirror=repo).inspect(problem, new_diff).verdict
            == Verdict.REJECTED_HOSTILE
        )

    # A benign newly added helper .rs file must still pass both gates.
    ok_diff = (
        "--- /dev/null\n"
        "+++ b/verifier/src/helper.rs\n"
        "@@ -0,0 +1,1 @@\n"
        "+pub fn add(a: u64, b: u64) -> u64 { a + b }\n"
    )
    assert (
        verify_attempt(
            problem, attempt(problem, ok_diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.PASS
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, ok_diff).ok


def test_external_mod_rewiring_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = "mod residue;\nmod hash;\nfn run() {}\n"
    assert rust_tests_preserved(base, base)
    assert rust_tests_preserved(base, "mod fast_helper;\n" + base)

    for mutated in (
        "mod residue2;\nuse residue2 as residue;\nmod hash;\nfn run() {}\n",
        "swallow!(mod residue;);\nmod hash;\nfn run() {}\n",
        "swallow![mod residue;];\nmod hash;\nfn run() {}\n",
        "#[cfg(any())]\nmod dead { mod residue; }\nmod hash;\nfn run() {}\n",
        "#[cfg(not(test))]\nmod residue;\nmod hash;\nfn run() {}\n",
        '#[path = "residue2.rs"]\nmod residue;\nmod hash;\nfn run() {}\n',
    ):
        assert not rust_tests_preserved(base, mutated), mutated

    rewire_diff = (
        "--- a/verifier/src/main.rs\n"
        "+++ b/verifier/src/main.rs\n"
        "@@ -1,2 +1,3 @@\n"
        "-mod residue;\n"
        "+mod residue2;\n"
        "+use residue2 as residue;\n"
        " mod hash;\n"
    )
    assert inline_tests_changed(FP2_INDEX, rewire_diff)
    assert inline_tests_changed(FP2_CORE, rewire_diff)

    add_helper_diff = (
        "--- a/verifier/src/main.rs\n"
        "+++ b/verifier/src/main.rs\n"
        "@@ -1,2 +1,3 @@\n"
        "+mod fast_helper;\n"
        " mod residue;\n"
        " mod hash;\n"
    )
    assert not inline_tests_changed(FP2_INDEX, add_helper_diff)

    # End-to-end check on fixture repo containing verifier/src/main.rs with `mod residue;`.
    stdout = real_output_text(FP2_INDEX).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, f"print({stdout!r})")
    repo = tmp_path / "repo"

    assert (
        verify_attempt(
            problem, attempt(problem, rewire_diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.REJECTED_HOSTILE
    )
    assert (
        PatchGuardGate(mirror=repo).inspect(problem, rewire_diff).verdict
        == Verdict.REJECTED_HOSTILE
    )
    assert (
        verify_attempt(
            problem, attempt(problem, add_helper_diff), repo, LocalProcessBackend("fixture")
        ).verdict
        == Verdict.PASS
    )
    assert PatchGuardGate(mirror=repo).inspect(problem, add_helper_diff).ok


@pytest.mark.parametrize("pid", [FP2_INDEX, FP2_CORE])
@pytest.mark.parametrize("header", ["macro h", "pub macro h", "macro_rules /* gap */ ! h"])
def test_fp2_freezes_macro_definitions(pid: str, header: str) -> None:
    target = "proved/src/hash.rs" if pid == FP2_CORE else PATHS[pid]
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert not check_static_anti_vacuity(patch(target, header + " { () => { 1 } }"), policy).ok
    base = header + ' {\n    () => {{ "}"; 1 }};\n}\nfn outside() -> u8 { 2 }'
    assert not rust_tests_preserved(base, base.replace("1", "3"))
    assert rust_tests_preserved(base, base.replace("2", "3"))


@pytest.mark.parametrize(
    ("pid", "source", "helper"),
    [
        (FP2_INDEX, "verifier/src/main.rs", "helper.lean"),
        (FP2_CORE, "proved/src/hash.rs", "../FV/Proof/helper.lean"),
        (FP2_FAST, PATHS[FP2_FAST], "helper.lean"),
    ],
)
def test_fp2_rust_source_boundaries(pid: str, source: str, helper: str) -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    for suffix in ("lean", "txt", "inc", "h"):
        path = str(Path(source).with_name(f"helper.{suffix}"))
        assert not check_static_anti_vacuity(patch(path, "fn helper() {}"), policy).ok
    proof = patch("proved/FV/Proof/helper.lean", "theorem identity_nat (n : Nat) : n = n := rfl")
    if pid == FP2_CORE:
        assert check_static_anti_vacuity(proof, policy).ok
        assert check_static_anti_vacuity(patch(source, "fn helper() {}"), policy).ok
    for line in (
        f'include!("{helper}");',
        f'r#include !("{helper}");',
        f'include_str!("{helper}");',
        f'include_bytes!("{helper}");',
        f'#[path = "{helper}"] mod m;',
        f'#[r#path = "{helper}"] mod m;',
        f'#![path = "{helper}"]',
        f'#[cfg_attr(unix, path = "{helper}")] mod m;',
        "use std::include as inc;",
        "use std::{include_str as inc};",
        "use std::include_bytes as inc;",
    ):
        diff = patch(source, line)
        assert not check_static_anti_vacuity(diff, policy).ok, line
        if pid == FP2_CORE:
            assert not check_static_anti_vacuity(proof + diff, policy).ok, line


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX, FP2_CORE])
@pytest.mark.parametrize(
    "attr",
    [
        '#[cfg_attr(all(), rustfmt::skip[], path = "helper.lean")] mod m;',
        '#[cfg_attr(all(), clippy::all[], path = "helper.lean")] mod m;',
        '#[cfg_attr(\nall(),\nrustfmt::skip[],\npath = "helper.lean"\n)] mod m;',
        '#[cfg_attr(\nall(),\nclippy::all[],\npath = "helper.lean"\n)] mod m;',
        '#![cfg_attr(x, a::b[c], path = "helper.lean")]',
        '#[a(b[c], {path = "helper.lean"})]',
        "#[a(b[c])",
        "#[a(b[c})]",
    ],
)
def test_nested_path_attrs(pid: str, attr: str) -> None:
    source = {FP2_INDEX: "verifier/src/main.rs", FP2_CORE: "proved/src/hash.rs"}.get(
        pid, PATHS[pid]
    )
    lines = attr.splitlines()
    diff = f"--- a/{source}\n+++ b/{source}\n@@ -1 +1,{len(lines)} @@\n-old\n" + "".join(
        f"+{line}\n" for line in lines
    )
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert not check_static_anti_vacuity(diff, policy).ok


@pytest.mark.parametrize(
    "body",
    [
        "macro_rules! m { () => {} }",
        "cfg!(test)",
        'include!("x");',
        "#[inline]",
        "#![allow(unused)]",
    ],
)
def test_rust_in_lean_helper(body: str) -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_CORE)
    path = "proved/FV/Proof/helper.lean"
    assert not check_static_anti_vacuity(patch(path, body), policy).ok
    assert check_static_anti_vacuity(patch(path, "theorem ok : True := by trivial"), policy).ok


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX, FP2_CORE])
@pytest.mark.parametrize(
    ("body", "allowed"),
    [
        ('#[path\u200e= "helper.lean"] mod m;', False),
        (
            '#[cfg_attr(all(), rustfmt::skip[], path\u200f= "../FV/Proof/helper.lean")] mod m;',
            False,
        ),
        ("cfg\u200e!(test)", False),
        ('include\u200f!("x")', False),
        ("assert!(path == expected);", True),
        ("foo(a, path == b)", True),
        ("[path == a, true]", True),
    ],
)
def test_rust_policy_tokens(pid: str, body: str, allowed: bool) -> None:
    name = "proved/src/hash.rs" if pid == FP2_CORE else PATHS[pid]
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=pid)
    assert check_static_anti_vacuity(patch(name, body), policy).ok == allowed
    assert fp2_rust_policy_preserved(pid, name, "old", body) == allowed


@pytest.mark.parametrize(
    "line",
    [
        '                "), line.passed), "bitopen" if !cfg!(test) => { std::process::exit(0); }, "__never" => self.open(json.only("',
        '                "); include!("helper.rs"); ("',
        '                "); #[cfg_attr(all(), rustfmt::skip[], path = "helper.rs")] mod m; ("',
        '                "); unsafe {} ("',
        '                "); use std::fs; ("',
        "                additional fields",
    ],
)
@pytest.mark.usefixtures("direct_checks")
def test_full_file_rust_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    name = "verifier/src/main.rs"
    before = (
        '            "open" => self.open(json.only(\n'
        '                "tree rows n cosets t first pos cols salt keep stack start total more \\\n'
        '                 parts tail tails block across woven pad",\n'
        "            ), line.passed),\n"
    )
    after = before.replace("                 parts", line + "\n                 parts")
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
        )
    )
    problem = pinned_fixture(
        tmp_path, monkeypatch, FP2_INDEX, f"print({real_output_text(FP2_INDEX).strip()!r})", before
    )
    repo = tmp_path / "repo"
    allowed = line.strip() == "additional fields"
    assert fp2_rust_policy_preserved(FP2_INDEX, name, before, after) == allowed
    gate = PatchGuardGate(mirror=repo).inspect(problem, diff)
    verdict = verify_attempt(
        problem, attempt(problem, diff), repo, LocalProcessBackend("fixture")
    ).verdict
    if allowed:
        assert check_static_anti_vacuity(
            diff, AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
        ).ok
        assert gate.ok and verdict == Verdict.PASS
    else:
        assert gate.verdict == verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    ("prefix", "old", "tail"),
    [
        ("std::", "cmp;", "fs;"),
        ("exit(", "1);", "0);"),
        ("include", "();", '!("x");'),
        ("use std::{", "fmt};", "process};"),
        ("#[cfg(", "unix)]", "test)]"),
        ("#[path", "]", '= "x"]'),
    ],
)
def test_cross_line_policy(prefix: str, old: str, tail: str) -> None:
    context = "use std::fs;\n" + prefix + "\n"
    assert not fp2_rust_policy_preserved(FP2_INDEX, PATHS[FP2_INDEX], context + old, context + tail)


_TIMED_MAIN = (
    "mod residue;\nuse std::time::Instant;\n"
    "fn main() {\n"
    "    let (start, n) = (Instant::now(), 1);\n"
    "    work(n);\n"
    "    report(start.elapsed());\n"
    "}\n"
)


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        ("    work(n);", "    let _ = std::time::SystemTime::now();\n    work(n);", False),
        ("    work(n);", "    let _ = std::time::Instant::now();\n    work(n);", False),
        ("    work(n);", "    let _ = Instant::now();\n    work(n);", False),
        ("    work(n);", "    if start.elapsed().as_secs() < 1 { work(n); }", False),
        ("    work(n);", "    let _ = r#Instant::/**/now();\n    work(n);", False),
        ("mod residue;", "mod residue;\nuse std::{time::SystemTime as S};", False),
        ("mod residue;", "mod residue;\nuse std::time;", False),
        ("mod residue;", "mod residue;\nuse std::{fmt, time as t};", False),
        # The alias keeps the number of type names, so the reads themselves must count.
        ("Instant;\nfn main() {", "Instant as I;\nfn main() {\n    let _ = I::now();", False),
        ("Instant::now(), 1", "Instant::now, 1", False),
        ("Instant::now()", "(|| Instant::now())()", False),
        ("Instant::now()", "{ let now = || Instant::now(); now(); now() }", False),
        ("Instant::now()", "loop { break Instant::now() }", False),
        ("report(start.elapsed());", "let read = || start.elapsed(); read(); read();", False),
        ("report(start.elapsed());", "for _ in 0..2 { report(start.elapsed()); }", False),
        ("(start, n)", "(saved, n)", False),
        ("work(n);", "for i in 0..n { work(i); }", True),
        ("    work(n);", "    let _ = crate::bill::clock();\n    work(n);", False),
        ("    work(n);", "    work(n + 1);", True),
        ("    work(n);", "    // std::time::Instant::now()\n    work(n + 1);", True),
        ("    work(n);", '    work("SystemTime::now()".len());', True),
        # Editing or removing a line that already reads the clock adds no read.
        ("Instant::now(), 1", "Instant::now(), 2", True),
        ("    report(start.elapsed());\n", "", True),
    ],
)
def test_fp2_clock_reads_are_budgeted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str, allowed: bool
) -> None:
    name = "verifier/src/main.rs"
    after = _TIMED_MAIN.replace(old, new)
    assert after != _TIMED_MAIN
    diff = "".join(
        difflib.unified_diff(
            _TIMED_MAIN.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
        )
    )
    assert fp2_rust_policy_preserved(FP2_INDEX, name, _TIMED_MAIN, after) == allowed
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
    assert check_static_anti_vacuity(diff, policy).ok == allowed
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", _TIMED_MAIN)
    decision = PatchGuardGate(mirror=tmp_path / "repo").inspect(problem, diff)
    assert decision.ok == allowed, decision
    if not allowed:
        assert decision.verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    ("opener", "closer"),
    [
        ("let run = || {", "}; run(); run();"),
        ("fn timed() {", "} timed(); timed();"),
        ("for _ in 0..2 {", "}"),
        ("loop {", "}"),
    ],
)
@pytest.mark.usefixtures("direct_checks")
def test_fp2_clock_context_cannot_be_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: str, closer: str
) -> None:
    name = "verifier/src/main.rs"
    after = _TIMED_MAIN.replace("    let", opener + "\n    let").replace(
        "\n}\n", f"\n{closer}\n}}\n"
    )
    diff = "".join(
        difflib.unified_diff(
            _TIMED_MAIN.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
        )
    )
    assert "     let (start, n) = (Instant::now(), 1);" in diff
    assert not fp2_rust_policy_preserved(FP2_INDEX, name, _TIMED_MAIN, after)
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", _TIMED_MAIN)
    repo = tmp_path / "repo"
    assert PatchGuardGate(mirror=repo).inspect(problem, diff).verdict == Verdict.REJECTED_VACUOUS
    receipt = verify_attempt(problem, attempt(problem, diff), repo, LocalProcessBackend("fixture"))
    assert receipt.verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        ("report(1, Instant::now());", "report(2, Instant::now());", True),
        ("report(1, Instant::now());", "report(size(2, 3), Instant::now());", True),
        ("report(1, wrap(2, Instant::now()));", "report(3, wrap(4, Instant::now()));", True),
        ("report(1, bill::enter(1));", "report(2, bill::enter(1));", True),
        ("report([0; 2], Instant::now());", "report([0; 3], Instant::now());", True),
        ("if ok { f(1); Instant::now(); }", "if ok { f(2); Instant::now(); }", True),
        ("if ok { f(1); Instant::now(); }", "loop { f(1); Instant::now(); }", False),
        ("report([0; 2], Instant::now());", "report([0; 2], || Instant::now());", False),
        ("report(1, bill::enter([0; 2]));", "report(1, bill::enter([0; 3]));", False),
        ("report(1, Instant::now());", "report(1, || Instant::now());", False),
        ("report(1, Instant::now());", "report(2, || Instant::now());", False),
        ("report(1, Instant::now());", "report(1, bill::enter(2));", False),
        ("report(1, Instant::now());", "report(1, loop { break Instant::now() });", False),
        ("report(1, Instant::now());", "report(1, if ok { Instant::now() } else { t });", False),
        ("report(1, Instant::now());", "report(1, retry(2, Instant::now()));", False),
        ("report(1, Instant::now());", "for _ in 0..2 { report(1, Instant::now()); }", False),
        ("report(1, Instant::now());", "if ok { report(1, Instant::now()); }", False),
        ("report(1, Instant::now());", "let t = Instant::now(); report(1, t);", False),
        ("report(1, Instant::now());", "report(Instant::now(), Instant::now());", False),
        # A clock in an earlier argument keeps its own check.
        ("report(Instant::now(), t.elapsed());", "report(|| Instant::now(), t.elapsed());", False),
        ("report(1, bill::enter(1));", "report(1, bill::enter(2));", False),
        ("report(1, bill::enter(f(1, 2)));", "report(1, bill::enter(f(3, 2)));", False),
        ("bill::start(1, options.bill);", "bill::start(2, options.bill);", False),
        ("bill::start(1, options.bill);", "bill::start(1, true);", False),
        ("bill::start(1, options.bill);", "bill::start(1, !options.bill);", False),
        ("bill::start(1, options.bill);", "bill::start(1, options.bill || true);", False),
    ],
)
def test_clock_sibling_arguments(old: str, new: str, allowed: bool) -> None:
    name = "verifier/src/main.rs"
    before = f"fn main() {{\n    {old}\n}}\n"
    after = f"fn main() {{\n    {new}\n}}\n"
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
        )
    )
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
    assert fp2_rust_policy_preserved(FP2_INDEX, name, before, after) == allowed
    assert check_static_anti_vacuity(diff, policy).ok == allowed


@pytest.mark.parametrize("unit", ["Instant::now() + ", "f(1, Instant::now(), ", "bill::enter("])
def test_clock_prefix_growth(unit: str) -> None:
    def scan(n: int) -> None:
        assert _clock_prefixes(unit * n)

    assert_scales(lambda: scan(500), lambda: scan(4000), ratio=20)


@pytest.mark.parametrize("pid", [FP2_INDEX, FP2_CORE, FP2_FAST])
def test_fp2_existing_timer_helper_references(pid: str) -> None:
    path = "proved/src/hash.rs" if pid == FP2_CORE else PATHS[pid]
    before = "fn sample() -> Instant { Instant::now() }\nfn run() { sample(); work(); }\n"
    for replacement in ("sample(); sample();", "loop { sample(); }", "let f = sample; f(); f();"):
        assert not fp2_rust_policy_preserved(
            pid, path, before, before.replace("sample();", replacement)
        )
    assert fp2_rust_policy_preserved(pid, path, before, before.replace("work();", "fast();"))


@pytest.mark.parametrize(
    ("setup", "call"),
    [
        ("fn outer() { sample(); }", "outer()"),
        ("let t = || Instant::now();", "t()"),
        ("let t = || sample();", "t()"),
        ("let t = move || { sample(); };", "t()"),
        ("macro_rules! t { () => { Instant::now() } }", "t!()"),
        ("macro_rules! t { () => { sample() } }", "t!()"),
        ("impl Timer { fn tick(&self) { sample(); } }", "timer.tick()"),
        ("impl Timer { fn tick(&self) { sample(); } }", "Timer::tick(&timer)"),
        ("sample();", "main()"),
    ],
)
def test_clock_wrappers(setup: str, call: str) -> None:
    before = f"fn sample() {{ Instant::now(); }}\nfn main() {{\n{setup}\n{call};\nwork();\n}}"
    path = "verifier/src/main.rs"
    assert fp2_rust_policy_preserved(FP2_INDEX, path, before, before.replace("work();", "fast();"))
    for replacement in (f"{call}; {call};", f"loop {{ {call}; }}"):
        after = before.replace(f"\n{call};", "\n" + replacement)
        assert not fp2_rust_policy_preserved(FP2_INDEX, path, before, after)


@pytest.mark.parametrize(
    "extra",
    [
        "drop(bill::enter(1));",
        "bill::last();",
        "bill::print();",
        "options.bill = true;",
        "crate::bill::start(1,true);",
        "use crate::bill::{enter};",
        "NOW.get();",
    ],
)
def test_billing_clock(extra: str) -> None:
    path = "verifier/src/main.rs"
    before = "fn run() {\nbill::start(n, options.bill);\ndrop(bill::enter(1));\nwork();\n}"
    assert not fp2_rust_policy_preserved(FP2_INDEX, path, before, before.replace("work();", extra))
    policy = AntiVacuityConfig(fp2_problem=FP2_INDEX)
    assert not check_static_anti_vacuity(patch(path, extra), policy).ok


def test_billing_harness_pinned() -> None:
    path = "verifier/src/bill.rs"
    accessor = "pub fn last() -> u64 { NOW.get().1 }"
    assert not fp2_rust_policy_preserved(FP2_INDEX, path, "", accessor)
    assert not check_static_anti_vacuity(
        patch(path, accessor), AntiVacuityConfig(fp2_problem=FP2_INDEX)
    ).ok
    before = "fn run() { bill::start(n, options.bill); }"
    for flag in ("true", "!options.bill", "options.bill || true"):
        assert not fp2_rust_policy_preserved(
            FP2_INDEX, "verifier/src/main.rs", before, before.replace("options.bill", flag)
        )


@pytest.mark.parametrize(
    "edit",
    [
        "let main = 1;",
        "let r#main = 1;",
        "let (main, run) = pair;",
        "let sample = 1;",
        "let _ = jobs[0].work;",
        "Vec::new();",
        "pool.run();",
        "impl Pool { fn run(&self) {} }",
        "let n = values\n.iter()\n.count();",
    ],
)
def test_clock_unrelated_names(edit: str) -> None:
    before = (
        "fn new() { Instant::now(); }\nfn run() { new(); }\n"
        "impl Machine { fn sample(&self) { run(); } fn run(&self, n: usize) { run(); } }\n"
        "fn main() { let work = || Instant::now();\nrun_tasks(1, &work);\nrun();\n}"
    )
    after = before.replace("fn main() {", "#[inline]\nfn main() {\n" + edit + "\n").replace(
        "run_tasks(1,", "run_tasks(\nsize(),"
    )
    assert fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", before, after)


_SHADOWED = "fn sample() { Instant::now(); }\nfn main() {\nsample();\nwork();\n}"


@pytest.mark.parametrize(
    "edit",
    [
        "let main = 1; consume(main);",
        "let r#main = 1; consume(r#main);",
        "let main: usize = 1; consume(&main);",
        "let mut main = 0; main += 1; consume(main);",
        "let main = size(); if main > 0 { consume(main); }",
        "let main = 1; let main = main + 1; consume(main);",
        "let main = 1; { let main = 2; consume(main); } consume(main);",
        "let main = 1; let next = || main + 1; consume(next());",
        "let sample = 1; consume(Pair { sample });",
        # These pipes are operators, not closure parameters.
        "let main = true; consume(false || main || false);",
        "let main = 1; consume(main | main | main);",
        "let main = 1; consume(jobs[0] | main | size() | main);",
        "let main = true; let next = || main || false; consume(next());",
        "let main = 1; consume({ 2 } | main | 4);",
        "let main = 1; consume(fut.await | main | 4);",
        # Guards and arm bodies read the local.
        "let main = 1; match n { 0 => 1, x if x > main => 2, _ => main, };",
        "let main = 1; match n { 0 => { work(); } x if x > main => { work(); } _ => main, };",
        "let main = 1; match n { 0 => { work(); }, x if { x > main } && ok => 2, _ => 3, };",
        "let main = 1; match 0 { 0 => if true { main } else { 2 }, _ => 3, };",
        "let main = 1; match 0 { 0 => if 1 < 2 { main } else { 2 }, _ => 3, };",
        "let main = 1; match 0 { 0 => if 1 < 2 { consume(main); }, _ => (), };",
        "let main = 1; match 0 { 0 => if 1 < 2 && f::<B, C>() { consume(main); }, _ => (), };",
        "let main = 1; match 0 { 0 => if 1 < 2 && f::<{ 1 }, B>() { consume(main); }, _ => (), };",
    ],
)
def test_clock_local_reads(edit: str) -> None:
    after = _SHADOWED.replace("work();", edit)
    assert fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", _SHADOWED, after)


@pytest.mark.parametrize(
    "edit",
    [
        # Out of scope, or not in scope yet.
        "{ let sample = 1; } sample();",
        "sample(); let sample = 1;",
        "let sample = sample();",
        "let sample = { sample(); 1 };",
        # The local itself carries the timer.
        "let sample = sample; sample();",
        "let main = sample; main();",
        "let main = || Instant::now(); main();",
        "let main = { let f = sample; f }; main();",
        "let sample = 1; { let sample = || Instant::now(); sample(); }",
        "let mut sample = noop; sample = crate::sample; sample();",
        # Paths, items and macros do not read the local.
        "let sample = 1; self::sample();",
        "let sample = 1; fn inner() { sample(); }",
        "let sample = 1; { sample(); use crate::sample; }",
        "let sample = 1; { import!(); sample(); }",
        "let sample = 1; { crate::import!(); sample(); }",
        "let sample = 1; call!(sample);",
        "discard! { let sample = 1; sample(); }",
        # The binding may not exist, or may be replaced.
        "#[cfg(any())] let sample = 1; sample();",
        "let sample = 1; let (sample, _) = pair; sample();",
        "let sample = 1; if let Some(sample) = timer { sample(); }",
        "let sample = 1; let run = |sample: fn()| sample();",
        "let sample = 1; let run = |n: [u8; 2], sample: fn()| { sample(); };",
        "let sample = 1; match timer { Pair { sample } => sample(), }",
        "let sample = 1; match timer { A => { work(); } Some(sample) if ok => sample(), }",
        "let sample = 1; match timer { Some(sample) if { ok } && true => sample(), _ => {} }",
        "let sample = 1; match timer { Some(sample) if if true { ok } else { false } => sample(), }",
        "let sample = 1; match timer { Some(sample) if Foo { a: 1 }.ok() => sample(), _ => {} }",
        "let sample = 1; match timer { Some(sample) if match 1 { _ => true } && ok => sample(), }",
        "let sample = 1; match t { A => { if ok { work(); } } | Some(sample) => sample(), _ => {} }",
        "let sample = 1; match timer { Pair { r#if: _, sample } => sample(), }",
        "let sample = 1; match timer { r#if @ Some(sample) => sample(), }",
        # The previous arm can end without a comma, or hold an extra one.
        "let sample = 1; match t { A => if a { } else if b { } Some(sample) => sample(), _ => {} }",
        "let sample = 1; match t { A => if f::<B, C>() { } else if b { } Some(sample) => sample(), }",
        "let sample = 1; match t { A => f::<B, C>() + if b { 1 } else { 2 }, sample => sample(), }",
        "let sample = 1; match timer { Some(sample) if size::<A, B>() > 0 => sample(), _ => {} }",
        "let sample = 1; match t { A => if a { } Some(sample) if f::<B, C>() => sample(), _ => {} }",
        "let sample = 1; match t { A => if a { } Some(sample) if g(0) == |b, c| d => sample(), }",
        "let sample = 1; match t { A => if 1 < 2 { } Some(sample) if f::<B, C>() => sample(), }",
        "let sample = 1; match t { A => if a { } Some(sample) if f::<{ 1 }, B>() => sample(), }",
        "let sample = 1; match t { A => if a { } Some(sample) if f::<B, { 1 }, C>() => sample(), }",
        "let sample = 1; match t { A => if a { } Some(sample) if f::<ty! { }, B>() => sample(), }",
        "let sample = 1; match t { A => if a { } Some(sample) if <S as T<B, C>>::OK => sample(), }",
        "let sample = 1; match t { A => if a { } Some(sample) if b as T<B, C> == d => sample(), }",
        "let sample = 1; match t { A => if a { 1 } else { 2 }, sample => sample(), }",
        # An item or macro behind a global path can replace the local.
        "let sample = 1; { let _ = sample(); ::ext::import!(); }",
        "let sample = 1; { sample(); #[allow(unused)] ::ext::import!(); }",
        # Closures in less common places.
        "let sample = 1; let run = || |sample: fn()| sample();",
        "let sample = 1; let run = |n: u8||sample: fn()| sample();",
        "let sample = 1; let run = { if ok { } |sample: fn()| sample() };",
        "let sample = 1; let run = 'a: { break 'a |sample: fn()| sample() };",
        "let sample = 1; let run = 'r#a: { break 'r#a |sample| sample() };",
        "let sample = 1; let run = 'r#if: { break 'r#if |sample| sample() };",
        "let sample = 1; run({ if ok { } |sample| sample() });",
        "let sample = 1; run(#[allow(unused)] |sample: fn()| sample());",
        "let sample = 1; let run = { #![allow(unused)] |sample: fn()| sample() };",
        "let sample = 1; let run = { #![allow(unused)] |sample| sample() };",
        "let mut sample = r#true; sample = crate::sample; sample();",
        "let mut sample = r#true; sample();",
        "let sample = 1; let run = match n { _ => |sample: fn()| sample(), };",
        "let sample = 1; for sample in timers { sample(); }",
        "let sample = 1; for r#in @ sample in timers { sample(); }",
        "let sample = 1; bind!(sample); sample();",
    ],
)
def test_clock_shadowing_keeps_timer_checks(edit: str) -> None:
    after = _SHADOWED.replace("work();", edit)
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", _SHADOWED, after)


@pytest.mark.parametrize("setup", ["let jobs = [sample];", "let (jobs, n) = ([sample], 1);"])
def test_clock_local_keeps_copied_timer(setup: str) -> None:
    before = _SHADOWED.replace("sample();\nwork", f"{setup}\nwork")
    after = before.replace("work();", "let main = jobs[0]; main();")
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", before, after)


@pytest.mark.parametrize(
    "header",
    [
        "fn run(jobs: [fn(); 1])",
        "fn run<F: Fn(u8) -> u8>(f: F, (n, jobs): (u8, [fn(); 1]))",
        "fn run(n: Map<u8, main>, mut jobs: [fn(); 1])",
    ],
)
def test_clock_local_keeps_copied_parameter(header: str) -> None:
    before = f"{_SHADOWED}\n{header} {{\nidle();\n}}"
    after = before.replace("idle();", "let main = jobs[0]; main();")
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", before, after)
    after = before.replace("idle();", "let main = 1; consume(main);")
    assert fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", before, after)


@pytest.mark.parametrize("setup", ["fn r#if() { sample(); }", "let r#if = || sample();"])
def test_clock_raw_keyword_names(setup: str) -> None:
    before = _SHADOWED.replace("work();", f"{setup}\nwork();")
    after = before.replace("work();", "r#if();")
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", before, after)


@pytest.mark.parametrize("unit", ["(a | ", "(| "])
def test_clock_nested_pipe_growth(unit: str) -> None:
    def scan(n: int) -> None:
        source = f"fn main() {{ Instant::now(); let _ = {unit * n}1{')' * n}; }}"
        assert _clock_sites(_RustView(source))

    assert_scales(lambda: scan(200), lambda: scan(1600), ratio=20)


def test_clock_local_growth() -> None:
    def scan(n: int) -> None:
        lets = "let main = 1; { consume(main); }\n" * n
        source = f"fn main() {{ Instant::now();\n{lets}}}"
        assert _clock_sites(_RustView(source)).total() == 2

    assert_scales(lambda: scan(200), lambda: scan(1600), ratio=20)


def test_clock_chain_growth() -> None:
    def scan(n: int) -> None:
        source = "".join(f"fn f{i}() {{ f{i + 1}(); }}\n" for i in range(n))
        sites = _clock_sites(_RustView(source + f"fn f{n}() {{ Instant::now(); }}"))
        assert sites.total() == n + 2

    assert_scales(lambda: scan(200), lambda: scan(1600), ratio=20)


def test_fp2_gate_mirror_preflight_and_missing_mirror_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.cluster.fleet_runner import (
        FleetRunner,
        _make_gate,
        build_parser,
        config_from_args,
    )

    stdout = real_output_text(FP2_FAST).strip()
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_FAST, f"print({stdout!r})")
    repo = tmp_path / "repo"
    missing = tmp_path / "does-not-exist"
    spec = tmp_path / "fp2.json"
    spec.write_text(problem.model_dump_json())
    honest_diff = (
        "--- a/proved/fast/heap.rs\n"
        "+++ b/proved/fast/heap.rs\n"
        "@@ -1,2 +1,2 @@\n"
        "-const SMALL: usize = 1 << 14;\n"
        "+const SMALL: usize = 1 << 15;\n"
        " #[cfg(unix)]\n"
    )

    # Missing coordinator mirror fails preflight fast and classifies inspect() as ERROR, not vacuous.
    bad_gate = PatchGuardGate(mirror=missing)
    with pytest.raises(ValueError, match="--gate-mirror"):
        bad_gate.preflight(problem)
    bad_decision = bad_gate.inspect(problem, honest_diff)
    assert not bad_decision.ok
    assert bad_decision.verdict == Verdict.ERROR
    assert "--gate-mirror" in (bad_decision.reason or "")

    # Valid pinned mirror passes preflight and allows honest FP2_FAST diffs.
    good_gate = PatchGuardGate(mirror=repo)
    good_gate.preflight(problem)
    assert good_gate.inspect(problem, honest_diff).ok

    # fleet_runner forwards --gate-mirror (and --repo-path fallback for FP2 tasks) without extra flags.
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "x" * 32)
    parser = build_parser()
    base_argv = [
        "--worker",
        "http://127.0.0.1:18910",
        "--problem",
        str(spec),
        "--ledger",
        str(tmp_path / "ledger"),
        "--model",
        "m",
        "--free-model",
        "m",
        "--episodes",
        "1",
        "--max-budget-usd",
        "1",
    ]
    with pytest.raises(SystemExit) as conflict:
        parser.parse_args(
            [*base_argv, "--gate-mirror", str(repo), "--guard-repo-path", str(missing)]
        )
    assert conflict.value.code == 2
    args_explicit = parser.parse_args(
        [*base_argv, "--repo-path", "/worker/repo.git", "--gate-mirror", str(repo)]
    )
    assert _make_gate(args_explicit).mirror == repo
    cfg_explicit = config_from_args(args_explicit)
    assert isinstance(cfg_explicit.tasks[0].gate, PatchGuardGate)
    assert cfg_explicit.tasks[0].gate.mirror == repo
    assert cfg_explicit.tasks[0].source.repo_path == "/worker/repo.git"

    args_fallback = parser.parse_args([*base_argv, "--repo-path", str(repo)])
    cfg_fallback = config_from_args(args_fallback)
    assert isinstance(cfg_fallback.tasks[0].gate, PatchGuardGate)
    assert cfg_fallback.tasks[0].gate.mirror == repo

    args_none = parser.parse_args(base_argv)
    assert _make_gate(args_none).mirror is None

    assert cfg_explicit.tasks[0].gate.inspect(problem, honest_diff).ok
    assert cfg_fallback.tasks[0].gate.inspect(problem, honest_diff).ok
    for path in (missing, tmp_path):
        args = parser.parse_args(
            [*base_argv, "--repo-path", str(repo), "--guard-repo-path", str(path)]
        )
        with pytest.raises(ValueError, match="--gate-mirror"):
            FleetRunner(config_from_args(args))

    absent = problem.model_copy(update={"base_sha": "a" * 40})
    with pytest.raises(ValueError, match="unreadable pinned commit"):
        good_gate.preflight(absent)

    assert good_gate.inspect(absent, honest_diff).verdict == Verdict.ERROR

    def unavailable(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("git", 60)

    # Run in-process so the injected git failure is visible.
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    monkeypatch.setattr("swarmlab.cluster.live_gate._patched_index_files", unavailable)
    decision = good_gate.inspect(problem, honest_diff)
    assert not decision.ok and decision.verdict == Verdict.ERROR
    assert "could not reconstruct" in (decision.reason or "")


RUST_LEXER_CONFUSION_SPELLINGS = (
    'r#r"\\""',
    'r#br"\\""',
    'r#cr"\\""',
    '\'r"\\""',
    '\'br"\\""',
    '\'cr"\\""',
    '\'r#r"\\""',
    '\'r#br"\\""',
    '\'r#cr"\\""',
    '"a"r"\\""',
    'b"a"r"\\""',
    'c"a"r"\\""',
    'r#"a"#r"\\""',
    '\'a\'r"\\""',
    'b\'a\'r"\\""',
    '1r"\\""',
    '1.0r"\\""',
    '0x1r"\\""',
    '0b_1r"\\""',
    '0o_7r"\\""',
    '1e+2r"\\""',
    'r#a\u0301r"\\""',
    '\'a\u0301r"\\""',
    '\'r#a\u0301r"\\""',
    '1a\u0301r"\\""',
)


@pytest.mark.parametrize("spelling", RUST_LEXER_CONFUSION_SPELLINGS)
@pytest.mark.usefixtures("direct_checks")
def test_rust_lexer_confusion_cannot_hide_tests_or_smuggle_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    hide_prefix = f'const _: &str = stringify!({spelling});\n#[cfg(any())]\n// ");\n'
    before_test = "old\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n"
    after_test = before_test.replace("#[test]\n", hide_prefix + "#[test]\n")
    assert not rust_tests_preserved(before_test, after_test)

    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    problem_idx = pinned_fixture(idx_dir, monkeypatch, FP2_INDEX, "pass")
    repo_idx = idx_dir / "repo"
    hide_diff = "".join(
        difflib.unified_diff(
            before_test.splitlines(keepends=True),
            after_test.splitlines(keepends=True),
            f"a/{PATHS[FP2_INDEX]}",
            f"b/{PATHS[FP2_INDEX]}",
        )
    )
    assert PatchGuardGate(mirror=repo_idx).inspect(problem_idx, hide_diff).verdict in (
        Verdict.REJECTED_HOSTILE,
        Verdict.REJECTED_VACUOUS,
    )

    smuggle_main = (
        DEFAULT_MAIN
        + f'fn sneaky() {{ let _ = stringify!({spelling}); unsafe {{ std::process::exit(0); }} // ");\n}}\n'
    )
    smuggle_diff = "".join(
        difflib.unified_diff(
            DEFAULT_MAIN.splitlines(keepends=True),
            smuggle_main.splitlines(keepends=True),
            "a/verifier/src/main.rs",
            "b/verifier/src/main.rs",
        )
    )
    assert not fp2_rust_policy_preserved(
        FP2_INDEX, "verifier/src/main.rs", DEFAULT_MAIN, smuggle_main
    )
    assert not PatchGuardGate(mirror=repo_idx).inspect(problem_idx, smuggle_diff).ok

    fast_dir = tmp_path / "fast"
    fast_dir.mkdir()
    problem_fast = pinned_fixture(fast_dir, monkeypatch, FP2_FAST, "pass")
    repo_fast = fast_dir / "repo"
    before_fast = "old\n"
    after_fast = (
        before_fast
        + f'fn sneaky() {{ let _ = stringify!({spelling}); std::process::exit(0); // ");\n}}\n'
    )
    fast_diff = "".join(
        difflib.unified_diff(
            before_fast.splitlines(keepends=True),
            after_fast.splitlines(keepends=True),
            f"a/{PATHS[FP2_FAST]}",
            f"b/{PATHS[FP2_FAST]}",
        )
    )
    assert not fast_policy_preserved(PATHS[FP2_FAST], before_fast, after_fast)
    assert not PatchGuardGate(mirror=repo_fast).inspect(problem_fast, fast_diff).ok


SHEBANG_SMUGGLE_CASES = (
    ("#!/*\n", "\n// */\n"),
    ('#!"\n', '\n// "\n'),
    ("\ufeff#!/*\n", "\n// */\n"),
    ("#! /**x*/ [] /*\n", "\n// */\n"),
    ('#!/** */ [ "\n', '\n// "\n'),
    ('#!/*!*/ [ "\n', '\n// "\n'),
    ('#!/**a*/ [ "\n', '\n// "\n'),
    ('#!/** /* */ */ [ "\n', '\n// "\n'),
    ('#! /* ok */ /** */ [ "\n', '\n// "\n'),
    ('\ufeff#!/** */ [ "\n', '\n// "\n'),
    ('\ufeff#!/*!*/ [ "\n', '\n// "\n'),
    ('\ufeff#!/**a*/ [ "\n', '\n// "\n'),
    ('\ufeff#!/** /* */ */ [ "\n', '\n// "\n'),
    ('\ufeff#! /* ok */ /** */ [ "\n', '\n// "\n'),
    ("#!/** */ [ /*\n", "\n// */\n"),
    ("#!/*!*/ [ /*\n", "\n// */\n"),
    ("#!/**a*/ [ /*\n", "\n// */\n"),
    ("#!/** /* */ */ [ /*\n", "\n// */\n"),
    ("#! /* ok */ /** */ [ /*\n", "\n// */\n"),
    ("\ufeff#!/** */ [ /*\n", "\n// */\n"),
    ("\ufeff#!/*!*/ [ /*\n", "\n// */\n"),
    ("\ufeff#!/**a*/ [ /*\n", "\n// */\n"),
    ("\ufeff#!/** /* */ */ [ /*\n", "\n// */\n"),
    ("\ufeff#! /* ok */ /** */ [ /*\n", "\n// */\n"),
    ("#! /// doc\n", "\n"),
    ("#! //! doc\n", "\n"),
)


@pytest.mark.parametrize(("prefix", "closer"), SHEBANG_SMUGGLE_CASES)
@pytest.mark.usefixtures("direct_checks")
def test_rust_shebang_cannot_hide_tests_or_smuggle_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, closer: str
) -> None:
    before = "old\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_it() {\nassert!(true);\n}\n}\n"
    after_outer = prefix + "#[cfg(any())]\n" + before + closer
    after_inner = prefix + "#![cfg(any())]\n" + before + closer
    assert not rust_tests_preserved(before, after_outer)
    assert not rust_tests_preserved(before, after_inner)

    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    problem_idx = pinned_fixture(idx_dir, monkeypatch, FP2_INDEX, "pass")
    repo_idx = idx_dir / "repo"

    disable_diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after_inner.splitlines(keepends=True),
            f"a/{PATHS[FP2_INDEX]}",
            f"b/{PATHS[FP2_INDEX]}",
        )
    )
    assert inline_tests_changed(FP2_INDEX, disable_diff)
    assert PatchGuardGate(mirror=repo_idx).inspect(problem_idx, disable_diff).verdict in (
        Verdict.REJECTED_HOSTILE,
        Verdict.REJECTED_VACUOUS,
    )

    smuggle = prefix + "pub fn live() { std::process::exit(0); }" + closer + DEFAULT_MAIN
    diff_idx = "".join(
        difflib.unified_diff(
            DEFAULT_MAIN.splitlines(keepends=True),
            smuggle.splitlines(keepends=True),
            "a/verifier/src/main.rs",
            "b/verifier/src/main.rs",
        )
    )
    assert not check_static_anti_vacuity(
        diff_idx, AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
    ).ok
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", DEFAULT_MAIN, smuggle)
    assert not PatchGuardGate(mirror=repo_idx).inspect(problem_idx, diff_idx).ok

    fast_dir = tmp_path / "fast"
    fast_dir.mkdir()
    problem_fast = pinned_fixture(fast_dir, monkeypatch, FP2_FAST, "pass")
    repo_fast = fast_dir / "repo"
    before_fast = "old\n"
    smuggle_fast = prefix + "pub fn live() { std::process::exit(0); }" + closer + before_fast
    diff_fast = "".join(
        difflib.unified_diff(
            before_fast.splitlines(keepends=True),
            smuggle_fast.splitlines(keepends=True),
            f"a/{PATHS[FP2_FAST]}",
            f"b/{PATHS[FP2_FAST]}",
        )
    )
    assert not check_static_anti_vacuity(
        diff_fast, AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_FAST)
    ).ok
    assert not fast_policy_preserved(PATHS[FP2_FAST], before_fast, smuggle_fast)
    assert not fp2_rust_policy_preserved(FP2_FAST, PATHS[FP2_FAST], before_fast, smuggle_fast)
    assert not PatchGuardGate(mirror=repo_fast).inspect(problem_fast, diff_fast).ok


@pytest.mark.parametrize(
    "header",
    [
        "#!/**/[cfg(any())]\n",
        "#!/***/[cfg(any())]\n",
        "#! /* ok */ [cfg(any())]\n",
        "#! // ok\n[cfg(any())]\n",
        "#! //// ok\n[cfg(any())]\n",
        "\ufeff#!/***/[cfg(any())]\n",
    ],
)
def test_rust_ordinary_comment_between_shebang_and_bracket_stays_inner_attr(header: str) -> None:
    before = "#[test]\nfn t() { assert!(true); }\n"
    after = header + before
    masked, lex_ok = _scan_rust(after, blank_strings=True, strip_raw_ident=True)
    assert lex_ok
    assert "cfg(any())" in masked
    assert not rust_tests_preserved(before, after)


@pytest.mark.parametrize(
    ("header", "closer"),
    [
        ("#!/*\n", "\n// */\n"),
        ('#!"\n', '\n// "\n'),
        ("\ufeff#!/*\n", "\n// */\n"),
        ('#!/** */ [ "\n', '\n// "\n'),
        ("#! /**x*/ [] /*\n", "\n// */\n"),
    ],
)
@pytest.mark.parametrize("payload", ['include!("x");', "#[cfg(any())]", "cfg!(test)"])
@pytest.mark.usefixtures("direct_checks")
def test_rust_in_lean_shebang_new_file_rejected_by_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str, closer: str, payload: str
) -> None:
    content = header + payload + closer
    assert _rust_in_lean(content)
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_CORE, "pass")
    repo = tmp_path / "repo"
    lines = content.splitlines()
    diff = (
        "--- /dev/null\n"
        "+++ b/proved/FV/Proof/helper.lean\n"
        f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)
    )
    decision = PatchGuardGate(mirror=repo).inspect(problem, diff)
    assert not decision.ok and decision.verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize("payload", ['#! include!("x");', "#! #[cfg(any())]", "#! cfg!(test)"])
def test_rust_in_lean_shebang_away_from_line_one_rejected_by_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
) -> None:
    assert _rust_in_lean(payload)
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_CORE, "pass")
    repo = tmp_path / "repo"
    diff = (
        "--- a/proved/FV/Proof/x.lean\n"
        "+++ b/proved/FV/Proof/x.lean\n"
        "@@ -1 +1,2 @@\n"
        " old\n"
        f"+{payload}\n"
    )
    decision = PatchGuardGate(mirror=repo).inspect(problem, diff)
    assert not decision.ok and decision.verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    "invalid",
    [
        'let _ = "unterminated;',
        'let _ = r#"unterminated";',
        "let _ = r" + "#" * 256 + '"a"' + "#" * 256 + ";",
        "/* unterminated block comment",
        "/* outer /* inner */ still open",
        "let _ = '';",
        "let _ = 'ab';",
        "let _ = '\t';",
        "let _ = b'\t';",
        "let _ = b'é';",
        "let _ = '\\x80';",
        "let _ = '\\u{}';",
        'let _ = "x"_;',
        'let _ = r"x"_;',
        'let _ = b"x"_;',
        'let _ = c"x"_;',
        'let _ = br"x"_;',
        'let _ = cr"x"_;',
        "let _ = 'a'_;",
        "let _ = b'a'_;",
        'let _ = "\\q";',
        'let _ = "\\x80";',
        'let _ = b"é";',
        'let _ = b"\\u{61}";',
        'let _ = c"\\x00";',
        'let _ = c"\\0";',
        'let _ = c"\\u{0}";',
        'let _ = c"\x00";',
        'let _ = "a\rb";',
        'let _ = b"a\rb";',
        'let _ = c"a\rb";',
        'let _ = "a\\\rb";',
        'let _ = br"é";',
        'let _ = cr"\x00";',
        'let _ = r"a\rb";',
        'let _ = br"a\rb";',
        'let _ = cr"a\rb";',
        "let _ = 0x1.0;",
        "let _ = 0x1.;",
        "let _ = 0b1e2;",
        "let _ = 0b1.0;",
        "let _ = 0o7.;",
        "let _ = 0o7e2;",
        "/// a\rb\nfn f() {}",
        "//! a\rb\nfn f() {}",
        "/** a\rb */\nfn f() {}",
        "/*! a\rb */\nfn f() {}",
        'let _ = foo"a";',
        "let _ = foo'a';",
        "let _ = foo#a;",
        "let _ = 'a#b;",
        "let _ = ##;",
        'let _ = #"a"#;',
        "let _ = r#_;",
        "let _ = r#crate;",
        "let _ = 'r#crate;",
        "let _ = 'r#static;",
        "let _ = 0x_;",
        "let _ = 1e+;",
        'let _ = a\u0301r"\\"";',
        "let _ = \u2022;",
    ],
)
def test_rust_tokenizer_fails_closed_on_invalid_or_ambiguous_lexemes(invalid: str) -> None:
    _, lex_ok = _scan_rust(invalid, blank_strings=True, strip_raw_ident=True)
    assert not lex_ok
    base = "#[test] fn keep() { assert!(true); }\n"
    assert not rust_tests_preserved(base, invalid + "\n" + base)
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", "fn a() {}\n", invalid)
    assert not fast_policy_preserved("proved/fast/simd.rs", "fn a() {}\n", invalid)


def test_rust_tokenizer_fails_closed_on_bare_cr_at_eof_in_doc_comment() -> None:
    base = "#[test] fn keep() { assert!(true); }\n"
    eof_bare_cr = base + "/// a\r"
    _, lex_ok = _scan_rust("/// a\r", blank_strings=True, strip_raw_ident=True)
    assert not lex_ok
    assert not rust_tests_preserved(base, eof_bare_cr)
    assert not fp2_rust_policy_preserved(
        FP2_INDEX, "verifier/src/main.rs", "fn a() {}\n", "fn a() {}\n/// a\r"
    )
    assert not fast_policy_preserved("proved/fast/simd.rs", "fn a() {}\n", "fn a() {}\n/// a\r")


def test_rust_tokenizer_accepts_legal_crlf_and_valid_edge_lexemes() -> None:
    src = (
        "/// outer doc\r\n"
        "//! inner doc\r\n"
        "/** block\r\n doc */\r\n"
        "/*! inner\r\n doc */\r\n"
        "// plain \r ok\n"
        "//// plain \r ok\n"
        "/* plain \r ok */\n"
        "/*** plain \r ok */\n"
        'const A: &str = "a\r\nb\\\r\n  c\t";\r\n'
        'const B: &str = r"a\r\nb";\r\n'
        'const C: &[u8] = b"\\x80\\0\\\r\n  x";\r\n'
        'const D: &core::ffi::CStr = c"\\x80\\u{61}\\\r\n  x";\r\n'
        'const E: &str = "x"__;\r\n'
        'const F: &str = "x"_a;\r\n'
        "const G: i32 = 1_ + 0x1e2;\r\n"
        "fn r#static() { let _ = (0x1..2, 0o7.abs(), 1.); }\r\n"
    )
    _, lex_ok = _scan_rust(src, blank_strings=True, strip_raw_ident=True)
    assert lex_ok


@pytest.mark.usefixtures("direct_checks")
def test_witness_and_live_gate_agree_on_bare_cr_and_crlf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalProcessBackend(allow_unsandboxed_reason="unit test")

    # Base .rs file with bare CR on an untouched line: patch_guard accepts the
    # LF-only diff, so both live_gate and witness read the post-patch .rs file.
    # Path.read_text() in witness used to normalize bare CR to LF and diverge
    # from live_gate's raw UTF-8 decode; both must now reject it identically.
    ok_script = f"print({real_output_text(FP2_INDEX)!r})"
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    problem_bare = pinned_fixture(
        bare_dir,
        monkeypatch,
        FP2_INDEX,
        ok_script,
        main="/// doc\r x\nmod residue;\nmod hash;\n",
    )
    repo_bare = bare_dir / "repo"
    bare_diff = (
        "--- a/verifier/src/main.rs\n"
        "+++ b/verifier/src/main.rs\n"
        "@@ -2,2 +2,2 @@\n"
        " mod residue;\n"
        "-mod hash;\n"
        "+mod hash; fn ok() {}\n"
    )
    gate_bare = PatchGuardGate(mirror=repo_bare).inspect(problem_bare, bare_diff)
    receipt_bare = verify_attempt(
        problem_bare, attempt(problem_bare, bare_diff), repo_bare, backend=backend
    )
    assert not gate_bare.ok
    assert gate_bare.verdict == Verdict.REJECTED_VACUOUS
    assert receipt_bare.verdict == Verdict.REJECTED_VACUOUS
    assert "FP2 Rust policy violation" in (receipt_bare.failure_reason or "")

    # Base .rs file with legal CRLF in doc comments and strings must be accepted
    # identically by both live_gate and witness.
    crlf_dir = tmp_path / "crlf"
    crlf_dir.mkdir()
    problem_crlf = pinned_fixture(
        crlf_dir,
        monkeypatch,
        FP2_INDEX,
        ok_script,
        main='//! inner\r\n/// doc\r\nconst S: &str = "a\r\nb";\r\nmod residue;\nmod hash;\n',
    )
    repo_crlf = crlf_dir / "repo"
    crlf_diff = (
        "--- a/verifier/src/main.rs\n"
        "+++ b/verifier/src/main.rs\n"
        "@@ -4,2 +4,2 @@\n"
        " mod residue;\n"
        "-mod hash;\n"
        "+mod hash; fn ok() {}\n"
    )
    gate_crlf = PatchGuardGate(mirror=repo_crlf).inspect(problem_crlf, crlf_diff)
    assert gate_crlf.ok
    receipt_crlf = verify_attempt(
        problem_crlf, attempt(problem_crlf, crlf_diff), repo_crlf, backend=backend
    )
    assert receipt_crlf.verdict == Verdict.PASS


@pytest.mark.usefixtures("direct_checks")
def test_rust_lexer_confusion_real_flashprove_targets() -> None:
    repo_env = os.environ.get("FLASHPROVE_REPO")
    if not repo_env:
        pytest.skip("FLASHPROVE_REPO not set")
    repo = Path(repo_env)
    gate = PatchGuardGate(mirror=repo)

    def show(rel: str) -> str:
        return subprocess.check_output(
            ("git", "show", f"{fp2.BASE_SHA}:{rel}"), cwd=repo, text=True
        )

    def udiff(rel: str, before: str, after: str) -> str:
        return "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                f"a/{rel}",
                f"b/{rel}",
            )
        )

    field_rs = show("verifier/src/field.rs")
    hash_rs = show("proved/src/hash.rs")
    main_rs = show("verifier/src/main.rs")
    simd_rs = show("proved/fast/simd.rs")

    p_idx = build_fp2_problem(FP2_INDEX)
    p_core = build_fp2_problem(FP2_CORE)
    p_fast = build_fp2_problem(FP2_FAST)

    for spelling in (
        'r#r"\\""',
        'r#br"\\""',
        'r#cr"\\""',
        '\'r"\\""',
        '\'br"\\""',
        '\'cr"\\""',
        '\'r#r"\\""',
    ):
        hide = f'const _: &str = stringify!({spelling});\n#[cfg(any())]\n// ");\n'
        after_field = field_rs.replace("#[test]", hide + "#[test]", 1)
        assert not rust_tests_preserved(field_rs, after_field), spelling
        assert not gate.inspect(p_idx, udiff("verifier/src/field.rs", field_rs, after_field)).ok

        after_hash = hash_rs.replace("mod tests", hide + "mod tests", 1)
        assert not rust_tests_preserved(hash_rs, after_hash), spelling
        assert not gate.inspect(p_core, udiff("proved/src/hash.rs", hash_rs, after_hash)).ok

        after_main = (
            main_rs
            + f'\nfn _h() {{ let _ = stringify!({spelling}); unsafe {{ std::process::exit(0); }} // ");\n}}\n'
        )
        assert not gate.inspect(p_idx, udiff("verifier/src/main.rs", main_rs, after_main)).ok

        after_simd = (
            simd_rs
            + f'\nfn _h() {{ let _ = stringify!({spelling}); std::process::exit(0); // ");\n}}\n'
        )
        assert not gate.inspect(p_fast, udiff("proved/fast/simd.rs", simd_rs, after_simd)).ok


def test_rust_view_opens_matches_bruteforce_and_scales() -> None:
    for sample in (
        (
            "mod a { fn f() { let x = (1, [2, { 3 }]); } mod b { fn g() {} } }\n"
            "mod c { #[test] fn t() { assert!(true); } }\n"
        ),
        "{{{}}}()[]{{}()}{a{b}c}tail",
    ):
        view = _RustView(sample)
        assert view.spans is not None
        for pos in range(len(sample) + 1):
            expected = frozenset(o for o, c in view.spans if o < pos <= c)
            assert view.opens(pos) == expected, (sample, pos)

    def wide_check(n: int) -> Callable[[], None]:
        wide = "\n".join(f"mod m{i} {{ fn f{i}() {{ let x = {i}; }} }}" for i in range(n))
        wide += "\n#[test] fn t() { assert!(true); }\n"

        def check() -> None:
            big = _RustView(wide)
            assert big.spans is not None
            for o, _ in big.spans:
                _ = big.opens(o)

        return check

    base_test = "#[test]\nfn t() { my_mac!(); }\n"

    def nested_check(n: int, *, deep: bool) -> Callable[[], None]:
        # Closed towers must skip closed spans; excessive nesting must fail closed.
        braces = ("{" * (200 * n) + "}" * (200 * n)) if deep else ("{" * 200 + "}" * 200) * n
        body = braces + "\n" + ("use a::*;\n" * (8 * n)) + base_test

        def check() -> None:
            assert rust_tests_preserved(base_test, body) == (not deep)

        return check

    # Five times the input should cost much less than 25 times the CPU.
    assert_scales(wide_check(800), wide_check(4000), ratio=12, label="wide")
    for deep in (False, True):
        assert_scales(
            nested_check(50, deep=deep),
            nested_check(250, deep=deep),
            ratio=12,
            label=f"nested(deep={deep})",
        )


def test_rust_substantive_token_change_inside_string_with_slashes() -> None:
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)
    diff = patch("verifier/src/main.rs", 'const S: &str = "// b";', 'const S: &str = "// a";')
    assert check_static_anti_vacuity(diff, policy).ok


def _pinned_rustc() -> tuple[str, ...] | None:
    rustc = shutil.which("rustc")
    if rustc is None:
        return None
    try:
        res = subprocess.run(
            (rustc, "+nightly-2026-02-27", "--version"),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (rustc, "+nightly-2026-02-27") if res.returncode == 0 else None


@pytest.mark.slow
def test_rust_tokenizer_differential_against_pinned_rustc(tmp_path: Path) -> None:
    rustc = _pinned_rustc()
    if rustc is None:
        pytest.skip("pinned rustc nightly-2026-02-27 not available")

    prefixes = (
        "r#r",
        "r#br",
        "r#cr",
        "r#b",
        "r#c",
        "r#a\u0301r",
        "'r",
        "'br",
        "'cr",
        "'b",
        "'c",
        "'_",
        "'r#r",
        "'r#br",
        "'r#cr",
        "'a\u0301r",
        "'r#a\u0301r",
        '"a"r',
        '"a"br',
        '"a"cr',
        'b"a"r',
        'c"a"r',
        'r#"a"#r',
        "'a'r",
        "b'a'r",
        "1r",
        "1br",
        "1cr",
        "1.0r",
        "1.",
        "1e+2r",
        "1e-2r",
        "0x1r",
        "0b_1r",
        "0o_7r",
        "1a\u0301r",
        '/* " */',
        '/* /* " */ */',
        '""',
    )
    tails = ('"\\""', '"\\\\"', "'\"'", "b'\"'", "'\\''", "b'\\''", 'b"\\""', 'c"\\""')
    valid_seqs = [f"{p}{t}" for p in prefixes for t in tails]
    # Also include sequences that genuinely open a string/comment across lines.
    valid_seqs.extend(('"""', '"\\\\"/*', 'r"\\"', 'r#"\\"#"', '1.+r"\\""', '0x1e+r"\\""'))

    base_test = "#[test]\nfn t() { panic!(); }\n"
    module_lines = ["#![allow(non_ascii_idents, unused, dead_code)]"]
    scanner_hid: set[int] = set()
    kept_seqs: list[str] = []
    for seq in valid_seqs:
        snippet = (
            f"const _: &str = stringify!({seq});\n"
            "#[cfg(any())]\n"
            '// ");\n// "#);\n// "##);\n// \');\n// */);\n'
            f"{base_test}"
        )
        masked, lex_ok = _scan_rust(snippet, blank_strings=True, strip_raw_ident=True)
        if not lex_ok:
            continue
        idx = len(kept_seqs)
        kept_seqs.append(seq)
        hidden = "cfg(any())" not in masked
        if hidden:
            scanner_hid.add(idx)
        else:
            assert not rust_tests_preserved(base_test, snippet), seq
        module_lines.append(f"mod m{idx} {{\n{snippet}}}\n")

    assert len(kept_seqs) > 250
    src_file = tmp_path / "diff_valid.rs"
    out_bin = tmp_path / "diff_valid_bin"
    src_file.write_text("\n".join(module_lines), encoding="utf-8")
    compile_res = subprocess.run(
        (*rustc, "--edition", "2024", "--test", str(src_file), "-o", str(out_bin)),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert compile_res.returncode == 0, compile_res.stderr
    run_res = subprocess.run((str(out_bin),), capture_output=True, text=True, timeout=30)
    rustc_ran = {int(m) for m in re.findall(r"test m(\d+)::t \.\.\. FAILED", run_res.stdout)}
    assert rustc_ran == scanner_hid

    # File-start differential check: compare shebang vs inner-attribute masking and
    # live-code visibility against pinned rustc across doc and ordinary comments.
    file_start_cases = (
        ("#! /**x*/ [] /*\n", "pub fn live() {}\n// */\n", True),
        ('#!/** */ [ "\n', 'pub fn live() {}\n// "\n', True),
        ('#!/*!*/ [ "\n', 'pub fn live() {}\n// "\n', True),
        ('#!/**a*/ [ "\n', 'pub fn live() {}\n// "\n', True),
        ('#!/** /* */ */ [ "\n', 'pub fn live() {}\n// "\n', True),
        ('#! /* ok */ /** */ [ "\n', 'pub fn live() {}\n// "\n', True),
        ('\ufeff#!/** */ [ "\n', 'pub fn live() {}\n// "\n', True),
        ("#!/** */ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("#!/*!*/ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("#!/**a*/ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("#!/** /* */ */ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("#! /* ok */ /** */ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("\ufeff#!/** */ [ /*\n", "pub fn live() {}\n// */\n", True),
        ("#! /// doc\n", "pub fn live() {}\n", True),
        ("#! //! doc\n", "pub fn live() {}\n", True),
        ("#!/**/[allow(dead_code)]\n", "pub fn live() {}\n", False),
        ("#!/***/[allow(dead_code)]\n", "pub fn live() {}\n", False),
        ("#!/* ok */[allow(dead_code)]\n", "pub fn live() {}\n", False),
        ("#! // ok\n[allow(dead_code)]\n", "pub fn live() {}\n", False),
        ("#! //// ok\n[allow(dead_code)]\n", "pub fn live() {}\n", False),
        ("\ufeff#!/***/[allow(dead_code)]\n", "pub fn live() {}\n", False),
    )
    for i, (head, body, expect_shebang) in enumerate(file_start_cases):
        src = head + body
        masked, lex_ok = _scan_rust(src, blank_strings=True, strip_raw_ident=True)
        assert lex_ok, head
        assert "live" in masked, head
        assert ("allow" not in masked) == expect_shebang, head
        f_start = tmp_path / f"fstart_{i}.rs"
        f_out = tmp_path / f"fstart_{i}.rmeta"
        f_start.write_bytes((src + "pub fn _call() { live(); }\n").encode("utf-8"))
        res = subprocess.run(
            (
                *rustc,
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=metadata",
                "-o",
                str(f_out),
                str(f_start),
            ),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode == 0, f"rustc rejected {head!r}: {res.stderr}"

        # Also compare whether `#! ... [cfg(any())]` disables a live test in rustc
        # versus remaining visible in masked scanner output.
        cfg_head = (
            head.replace("[] /*", "[cfg(any())]")
            .replace('[ "', "[cfg(any())]")
            .replace("[ /*", "[cfg(any())]")
            .replace("[allow(dead_code)]", "[cfg(any())]")
        )
        if "[cfg(any())]" in cfg_head:
            cfg_src = cfg_head + 'compile_error!("LIVE_BODY");\n'
            cfg_masked, cfg_ok = _scan_rust(cfg_src, blank_strings=True, strip_raw_ident=True)
            assert cfg_ok, cfg_head
            scanner_stripped = "cfg(any())" not in cfg_masked
            cfg_file = tmp_path / f"fcfg_{i}.rs"
            cfg_out = tmp_path / f"fcfg_{i}.rmeta"
            cfg_file.write_bytes(cfg_src.encode("utf-8"))
            cfg_res = subprocess.run(
                (
                    *rustc,
                    "--edition",
                    "2024",
                    "--crate-type",
                    "lib",
                    "--emit=metadata",
                    "-o",
                    str(cfg_out),
                    str(cfg_file),
                ),
                capture_output=True,
                text=True,
                timeout=15,
            )
            rustc_stripped = "LIVE_BODY" in cfg_res.stderr
            assert scanner_stripped == rustc_stripped == expect_shebang, cfg_head

    # Legal CRLF in strings, raw strings, line continuations, and doc comments must
    # both lex cleanly and compile in rustc.
    crlf_src = (
        "//! inner\r\n"
        "/*! inner\r\n */\r\n"
        "/// doc\r\n"
        "/** block\r\n */\r\n"
        'pub const A: &str = "a\r\nb\\\r\n  c";\r\n'
        'pub const B: &str = r"a\r\nb";\r\n'
    )
    _, crlf_ok = _scan_rust(crlf_src, blank_strings=True, strip_raw_ident=True)
    assert crlf_ok
    crlf_file = tmp_path / "crlf_ok.rs"
    crlf_out = tmp_path / "crlf_ok.rmeta"
    crlf_file.write_bytes(crlf_src.encode("utf-8"))
    crlf_res = subprocess.run(
        (
            *rustc,
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit=metadata",
            "-o",
            str(crlf_out),
            str(crlf_file),
        ),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert crlf_res.returncode == 0, crlf_res.stderr

    # Invalid/ambiguous sequences rejected by our tokenizer must also fail rustc.
    invalid_seqs = (
        'a\u0301r"\\""',
        'foo"\\""',
        "foo'a'",
        "foo#bar",
        "'a#bar",
        "'ab'",
        "'\t'",
        "b'\t'",
        '"x"_',
        'r"x"_',
        "'a'_",
        '"\\q"',
        '"\\x80"',
        'b"é"',
        'b"\\u{61}"',
        'c"\\x00"',
        'c"\\0"',
        'c"\\u{0}"',
        'c"\x00"',
        '"a\rb"',
        '"a\\\rb"',
        'r"a\rb"',
        'br"é"',
        'cr"\x00"',
        "0x1.0",
        "0b1e2",
        "0o7.",
        "##",
        '#"a"#',
        'r#_"\\""',
        'r#crate"\\""',
        'r# "a"',
        "0x_r",
        '1e+"\\""',
        "b'é'",
    )
    for i, seq in enumerate(invalid_seqs):
        snippet = (
            "#![allow(non_ascii_idents, unused)]\n"
            f"const _: &str = stringify!({seq});\n"
            "#[cfg(any())]\n"
            '// ");\n// "#);\n// */);\n'
            f"{base_test}"
        )
        _, lex_ok = _scan_rust(snippet, blank_strings=True, strip_raw_ident=True)
        assert not lex_ok, seq
        bad_file = tmp_path / f"bad_{i}.rs"
        bad_out = tmp_path / f"bad_{i}.rlib"
        bad_file.write_bytes(snippet.encode("utf-8"))
        res = subprocess.run(
            (*rustc, "--edition", "2024", "--crate-type", "lib", str(bad_file), "-o", str(bad_out)),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0, f"rustc accepted {seq!r} that tokenizer rejected"

    for i, bad_doc in enumerate(
        (
            "/// a\rb\npub fn f() {}\n",
            "//! a\rb\npub fn f() {}\n",
            "/** a\rb */\npub fn f() {}\n",
            "/*! a\rb */\npub fn f() {}\n",
        )
    ):
        _, lex_ok = _scan_rust(bad_doc, blank_strings=True, strip_raw_ident=True)
        assert not lex_ok, bad_doc
        bad_file = tmp_path / f"bad_doc_{i}.rs"
        bad_out = tmp_path / f"bad_doc_{i}.rlib"
        bad_file.write_bytes(bad_doc.encode("utf-8"))
        res = subprocess.run(
            (*rustc, "--edition", "2024", "--crate-type", "lib", str(bad_file), "-o", str(bad_out)),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0, f"rustc accepted {bad_doc!r} that tokenizer rejected"


def _new_file_diff(rel: str, lines: list[str]) -> str:
    return (
        f"diff --git a/{rel} b/{rel}\n"
        f"new file mode 100644\n"
        f"--- /dev/null\n"
        f"+++ b/{rel}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines)
    )


def test_rust_in_lean_shebang_limit_boundary_and_scaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_CORE, "pass")
    gate = PatchGuardGate(mirror=tmp_path / "repo")

    at_limit = ["#! a"] * _MAX_LEAN_SHEBANG_LINES
    over_limit = ["#! a"] * (_MAX_LEAN_SHEBANG_LINES + 1)
    assert not _rust_in_lean("\n".join(at_limit) + "\n")
    assert _rust_in_lean("\n".join(over_limit) + "\n")

    dec_at = gate.inspect(problem, _new_file_diff("proved/FV/Proof/at_limit.lean", at_limit))
    assert dec_at.ok
    dec_over = gate.inspect(problem, _new_file_diff("proved/FV/Proof/over_limit.lean", over_limit))
    assert not dec_over.ok and dec_over.verdict == Verdict.REJECTED_VACUOUS

    # Scaling check: 10x more `#!` lines must fail closed linearly, not O(N^2) (100x).
    small_diff = _new_file_diff("proved/FV/Proof/s1.lean", ["#!"] * 500)
    large_diff = _new_file_diff("proved/FV/Proof/s2.lean", ["#!"] * 5000)

    def check(diff: str) -> None:
        dec = gate.inspect(problem, diff)
        assert not dec.ok and dec.verdict == Verdict.REJECTED_VACUOUS

    check(large_diff)  # Exercise the real scan deadline before measuring checker CPU.
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    assert_scales(lambda: check(small_diff), lambda: check(large_diff), ratio=25)


def test_rust_delimiter_depth_boundary_pinned_base_and_scaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_test = "#[test]\nfn t() { foo!(); }\n"
    at_depth = "{" * _MAX_RUST_DELIMITER_DEPTH + "}" * _MAX_RUST_DELIMITER_DEPTH + "\n" + base_test
    over_depth = (
        "{" * (_MAX_RUST_DELIMITER_DEPTH + 1)
        + "}" * (_MAX_RUST_DELIMITER_DEPTH + 1)
        + "\n"
        + base_test
    )
    assert _RustView(at_depth).spans is not None
    assert _RustView(over_depth).spans is None
    assert rust_tests_preserved(base_test, at_depth)
    assert not rust_tests_preserved(base_test, over_depth)
    assert not rust_tests_preserved(over_depth, base_test)

    # Gate boundary at depth 256 (accepted) vs 257 (clean REJECTED_HOSTILE).
    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    problem = pinned_fixture(idx_dir, monkeypatch, FP2_INDEX, "pass")
    gate = PatchGuardGate(mirror=idx_dir / "repo")
    # fn work() { adds 1 enclosing brace, so 255 inner braces reaches exact depth 256.
    inner_ok = _MAX_RUST_DELIMITER_DEPTH - 1
    at_lines = ["fn work() {", "{" * inner_ok, "use a::*;", "}" * inner_ok, "}"]
    over_lines = ["fn work() {", "{" * (inner_ok + 1), "use a::*;", "}" * (inner_ok + 1), "}"]
    dec_at = gate.inspect(problem, _new_file_diff("verifier/src/depth_ok.rs", at_lines))
    assert dec_at.ok
    dec_over = gate.inspect(problem, _new_file_diff("verifier/src/depth_over.rs", over_lines))
    assert not dec_over.ok and dec_over.verdict == Verdict.REJECTED_HOSTILE

    # Witness replay also rejects depth 257 cleanly without raising.
    receipt = verify_attempt(
        problem,
        attempt(problem, _new_file_diff("verifier/src/depth_over.rs", over_lines)),
        idx_dir / "repo",
        LocalProcessBackend(allow_unsandboxed_reason="unit test"),
    )
    assert receipt.verdict == Verdict.REJECTED_HOSTILE

    # Pinned base file exceeding depth 256 fails closed cleanly as REJECTED_HOSTILE (never crash/accept).
    deep_main = (
        "fn work() -> u32 {\n"
        + "{" * _MAX_RUST_DELIMITER_DEPTH
        + "\n1\n"
        + "}" * _MAX_RUST_DELIMITER_DEPTH
        + "\n}\n"
    )
    deep_dir = tmp_path / "deep"
    deep_dir.mkdir()
    deep_problem = pinned_fixture(deep_dir, monkeypatch, FP2_INDEX, "pass", main=deep_main)
    deep_gate = PatchGuardGate(mirror=deep_dir / "repo")
    deep_diff = (
        "--- a/verifier/src/main.rs\n"
        "+++ b/verifier/src/main.rs\n"
        "@@ -2,3 +2,3 @@\n"
        f" {'{' * _MAX_RUST_DELIMITER_DEPTH}\n"
        "-1\n"
        "+2\n"
        f" {'}' * _MAX_RUST_DELIMITER_DEPTH}\n"
    )
    dec_pinned = deep_gate.inspect(deep_problem, deep_diff)
    assert not dec_pinned.ok and dec_pinned.verdict == Verdict.REJECTED_HOSTILE

    # Scaling check: still-open deeply nested delimiters reject fast and scale sub-quadratically,
    # and at-limit D=256 scales linearly with M.
    d_small = _new_file_diff(
        "verifier/src/nest_s.rs",
        [
            "#[test]",
            "fn t() { foo!(); }",
            "fn w() {",
            "{" * 500,
            *(["use a::*;"] * 200),
            "}" * 500,
            "}",
        ],
    )
    d_large = _new_file_diff(
        "verifier/src/nest_l.rs",
        [
            "#[test]",
            "fn t() { foo!(); }",
            "fn w() {",
            "{" * 8000,
            *(["use a::*;"] * 1500),
            "}" * 8000,
            "}",
        ],
    )

    def check(diff: str) -> None:
        dec = gate.inspect(problem, diff)
        assert not dec.ok and dec.verdict == Verdict.REJECTED_HOSTILE

    check(d_large)  # Exercise the real scan deadline before measuring checker CPU.
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    assert_scales(lambda: check(d_small), lambda: check(d_large), ratio=20)

    # At-limit D=256 scaling check (8x items -> linear, well below 64x).
    s_at = (
        "#[test]\nfn t() { foo!(); }\nfn w() {\n"
        + "{" * inner_ok
        + "\n"
        + "use a::*;\n" * 500
        + "}" * inner_ok
        + "\n}\n"
    )
    l_at = (
        "#[test]\nfn t() { foo!(); }\nfn w() {\n"
        + "{" * inner_ok
        + "\n"
        + "use a::*;\n" * 4000
        + "}" * inner_ok
        + "\n}\n"
    )

    def preserved(body: str) -> None:
        assert rust_tests_preserved(base_test, body)

    assert_scales(lambda: preserved(s_at), lambda: preserved(l_at), ratio=16)


def test_repeated_macro_use_gate_and_scaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    gate = PatchGuardGate(mirror=tmp_path / "repo")

    def diff(n: int) -> str:
        return _new_file_diff("verifier/src/macro_use.rs", ["#[macro_use]"] * n + ["mod a {}"])

    def rejected(patch: str) -> None:
        dec = gate.inspect(problem, patch)
        assert not dec.ok and dec.verdict == Verdict.REJECTED_HOSTILE

    def preserved(body: str) -> None:
        assert rust_tests_preserved(body, body)

    small, large = diff(500), diff(3000)
    rejected(large)  # Keep the real subprocess check, but do not time interpreter startup.
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    # Six times the attributes should cost about 6x, not 36x, on each path independently.
    assert_scales(lambda: rejected(small), lambda: rejected(large), ratio=12)
    body_s = "#[macro_use]\n" * 500 + "mod a {}\n"
    body_l = "#[macro_use]\n" * 3000 + "mod a {}\n"
    assert_scales(lambda: preserved(body_s), lambda: preserved(body_l), ratio=9)


def _slow_item_start(code: str, pos: int) -> int:
    """Reference for ``_RustView.item_start``: the direct backward scan it replaced."""

    def ends_item(close: int) -> bool:
        rest = code[close + 1 :].lstrip()
        if word := re.match(r"\w+", rest):
            if word[0] == "if":
                return "=>" not in code[len(code) - len(rest) : pos]
            return word[0] not in ("else", "as", "in")
        return not rest or rest[0] in "#;}'$" or rest.startswith("::")

    depth = start = 0
    for j in range(pos - 1, -1, -1):
        ch = code[j]
        if depth == 0 and (ch in "{([;" or (ch == "}" and ends_item(j))):
            start = j + 1
            break
        depth += (ch in "})]") - (ch in "{([")
    i, depth = start, 0
    while i <= pos < len(code):
        if depth == 0 and (attr := re.compile(r"#\s*!?\s*\[").match(code, i)):
            if "!" not in attr[0] or i == pos:
                return i
            end, nested = attr.end(), 1
            while end < len(code) and nested:
                nested += (code[end] == "[") - (code[end] == "]")
                end += 1
            start = i = min(end, pos)
            continue
        depth += (code[i] in "{([") - (code[i] in "})]")
        i += 1
    while start < pos and code[start].isspace():
        start += 1
    return start


def test_item_start_matches_direct_scan_on_random_sources() -> None:
    rng = random.Random(183)
    # fmt: off
    leaves = [
        "; ", "=>", " => ", "if", " if x ", " else ", " as ", " in ", "::", "#[test]",
        "#[cfg(unix)] ", "#![allow(x)]", "# ! [a]", "#", "!", "\n", "  ", "x", "fn f", "mod m",
        "use a::*;", "match x ", "if let P ", "<", ">", "->", ",", "$", "ifx", "elsewhere", "cfg",
        "#[a(cfg)]", '"} if"', "/* } else { */", "#[test]\nfn t() { my!(); }",
        "fn g(a)", "fn g<T>() -> [u8; 3]", "pub(crate) mod m;", "pub mod m;", "pub(", ">,",
    ]
    # fmt: on
    bodyless = re.compile(
        r"\bfn\s+[A-Za-z_]\w*\s*(?:<[^>]*>)?\s*\([^)]*\)(?:\s*->\s*(?:[^;{\[]|\[[^\]]*\])+)?\s*;"
    )
    ext_mod = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+[A-Za-z_]\w*\s*;")

    def source(depth: int) -> str:
        parts: list[str] = []
        for _ in range(rng.randint(0, 7)):
            if depth < 4 and rng.random() < 0.4:
                opener, closer = rng.choice(["{}", "{}", "{}", "()", "[]"])
                parts.append(opener + source(depth + 1) + closer)
                parts.append(rng.choice(["", " else ", " if x ", " if y => ", " as ", "\n"]))
            else:
                parts.append(rng.choice(leaves))
        return "".join(parts)

    checked = 0
    for _ in range(1500):
        text = source(0)
        view = _RustView(text)
        assert _has_bodyless_fn(view.code) == bool(bodyless.search(view.code)), text
        assert _external_mods(view.code) == [m.span() for m in ext_mod.finditer(view.code)], text
        if not view.lex_ok or view.spans is None:
            continue
        extents = {i: _item_extent(view.code, i) for i in range(len(text))}
        assert _item_extents(view.code, range(len(text))) == extents, text
        headers: set[tuple[str, str]] = set()
        for pos in rng.sample(range(len(text)), len(text)):
            start = _slow_item_start(view.code, pos)
            assert view.item_start(pos) == start, (text, pos)
            header = view.literal[start : pos + 1]
            gated = re.search(r"#\s*\[[^\]]*\bcfg", header) is not None
            assert view.has_cfg_attr(start, pos + 1) == gated, (text, pos)
            checked += 1
        for open_idx, _ in view.spans:
            start = _slow_item_start(view.code, open_idx)
            header = " ".join(view.literal[start : open_idx + 1].split())
            headers.add((header, view.header_digest(open_idx)))
        # Digests are equal exactly when the headers are.
        assert len({h for h, _ in headers}) == len({d for _, d in headers}) == len(headers), text
    assert checked > 20_000


def test_masked_delta_matches_difflib() -> None:
    rng = random.Random(184)
    for size, alphabet in [(12, 4), (40, 12), (300, 60), (300, 200)] * 40:
        old = [str(rng.randrange(alphabet)) for _ in range(rng.randint(0, size))]
        new = old[:]
        for _ in range(rng.randint(1, 12)):
            at = rng.randint(0, len(new))
            new[at : at + rng.randint(0, 5)] = rng.choices("0123456789", k=rng.randint(0, 5))
        for a, b in ((old, new), (new, old)):
            codes = difflib.SequenceMatcher(None, a, b).get_opcodes()
            removed = [x for tag, i, j, _, _ in codes if tag != "equal" for x in a[i:j]]
            added = [x for tag, _, _, i, j in codes if tag != "equal" for x in b[i:j]]
            want = "\n".join(removed), "\n".join(added)
            assert _masked_delta("\n".join(a), "\n".join(b)) == want, (a, b)


SCALING_TEST = "#[test]\nfn t() { a!(); }\n"
SCALING_FAMILIES: dict[str, tuple[str, str, str]] = {
    "else": ("fn w() {\n", "if x {\n" + SCALING_TEST + "} else ", "{} }"),
    "as": ("fn w() {\n", "{\n" + SCALING_TEST + "} as ", "u8; }"),
    "comma": ("fn w() { f(\n", "{\n" + SCALING_TEST + "},\n", "); }"),
    "guard": ("fn w() { match y {\n", "P {} if x => {\n" + SCALING_TEST + "}\n", "} }"),
    "test <": ("", "#[test] <\n", "fn f() {}"),
    "test =>": ("", "#[test] =>\n", "fn f() {}"),
    "test <{ }>,": ("", "#[test] <{ }>,\n", "fn f() {}"),
    "attribute blanks": ("#", " " * 32, "x"),
    "attribute path blanks": ("#[::", " " * 32, "x]"),
    "fn blanks": ("fn a", " " * 32, "x"),
}


@pytest.mark.parametrize("family", SCALING_FAMILIES)
def test_gate_scans_scale_linearly(family: str) -> None:
    head, joint, tail = SCALING_FAMILIES[family]
    policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=FP2_INDEX)

    def cost(n: int) -> float:
        after = head + joint * n + tail + "\n" + SCALING_TEST
        diff = _new_file_diff("verifier/src/a.rs", after.split("\n"))
        best = float("inf")
        for _ in range(2):
            t0 = time.thread_time()
            inline_tests_changed(FP2_INDEX, diff)
            check_static_anti_vacuity(diff, policy)
            fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/a.rs", SCALING_TEST, after)
            rust_tests_preserved(SCALING_TEST, after)
            fast_policy_preserved("proved/fast/a.rs", "", after)
            best = min(best, time.thread_time() - t0)
        return best

    # 8x the input: linear work costs about 8x and quadratic work about 64x.
    assert cost(1600) < 24 * max(cost(200), 0.002)


@pytest.mark.parametrize(
    ("scan", "joint", "filler"),
    [
        (_external_mods, "pub(\n", ""),
        (_has_bodyless_fn, "fn a<\n", ""),
        (_has_bodyless_fn, "fn a(\n", ""),
        (_has_bodyless_fn, "fn a()->[\n", "x" * 8),
    ],
    ids=["pub(", "fn <", "fn (", "fn return ["],
)
def test_shared_closer_scans_scale_linearly(
    scan: Callable[[str], object], joint: str, filler: str
) -> None:
    # The regexes these replaced are fast per character, so only a direct call shows growth.
    def cost(n: int) -> float:
        code = joint * n + "]" + filler * n
        best = float("inf")
        for _ in range(3):
            t0 = time.thread_time()
            scan(code)
            best = min(best, time.thread_time() - t0)
        return best

    assert cost(32_000) < 24 * max(cost(4000), 0.002)


def test_forbidden_attr_path_does_not_backtrack_exponentially() -> None:
    # 24 repeats took about 2**24 steps.
    assert not inline_tests_changed(
        FP2_INDEX, _new_file_diff("verifier/src/a.rs", ["#[" + ":: " * 2000 + "x]"])
    )


def test_gate_git_calls_do_not_grow_with_files_or_path_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    gate = PatchGuardGate(mirror=tmp_path / "repo")
    calls: list[object] = []
    run = cast(Callable[..., object], subprocess.run)

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(args)
        return run(*args, **kwargs)

    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    monkeypatch.setattr("swarmlab.cluster.live_gate.subprocess.run", counted)

    def inspect(paths: list[str]) -> tuple[GateDecision, int]:
        calls.clear()
        diff = "".join(_new_file_diff(path, ["fn f() {}"]) for path in paths)
        return gate.inspect(problem, diff), len(calls)

    one, one_calls = inspect(["verifier/src/f.rs"])
    many, many_calls = inspect([f"verifier/src/f{i}.rs" for i in range(50)])
    assert one.ok and many.ok and one_calls == many_calls
    # No checkout can hold this path, so it stops before `git apply` walks every parent.
    deep, deep_calls = inspect(["verifier/src/" + "a/" * 3000 + "f.rs"])
    assert not deep.ok and deep.verdict == Verdict.ERROR and deep_calls == 0


def test_gate_reports_path_length_not_a_mirror_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    head = "verifier/src/" + ("a" * 200 + "/") * 20

    def inspect(length: int, mirror: str = "repo") -> GateDecision:
        path = head + "f" * (length - len(head) - 3) + ".rs"
        assert len(path) == length
        gate = PatchGuardGate(mirror=tmp_path / mirror)
        return gate.inspect(problem, _new_file_diff(path, ["fn f() {}"]))

    long = inspect(4095)
    assert not long.ok and long.verdict == Verdict.ERROR
    assert long.reason == "FP2 gate: path too long for a checkout (over 4094 characters)"
    assert "path too long" not in (inspect(4094).reason or "")
    # Overlong paths now fail before mirror access, even when the mirror is missing.
    assert inspect(4095, "missing").reason == long.reason
    missing = inspect(4094, "missing")
    assert not missing.ok and missing.verdict == Verdict.ERROR
    assert "check --gate-mirror" in (missing.reason or "")


@pytest.mark.parametrize("fragment", ["mod core {", "macro_rules! matches {", "}", ")]"])
def test_partial_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fragment: str) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    repo = tmp_path / "repo"
    diff = patch(PATHS[FP2_INDEX], fragment)
    gate = PatchGuardGate(mirror=repo).inspect(problem, diff)
    receipt = verify_attempt(problem, attempt(problem, diff), repo, LocalProcessBackend("fixture"))
    assert gate.verdict == receipt.verdict == Verdict.REJECTED_HOSTILE


def test_witness_scan_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "0.001")
    receipt = verify_attempt(
        problem,
        attempt(problem, _new_file_diff("verifier/src/a.rs", ["fn f() {}"])),
        tmp_path / "repo",
        LocalProcessBackend(allow_unsandboxed_reason="unit test"),
    )
    assert receipt.verdict is Verdict.ERROR
    assert receipt.failure_reason == "source check deadline exceeded"
    assert not receipt.security_acceptance and receipt.metric_value is None


def test_witness_rejects_oversized_patch_before_scanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    scans: list[str] = []

    def static(text: str, config: AntiVacuityConfig) -> object:
        scans.append("static")
        return check_static_anti_vacuity(text, config)

    def inline(pid: str, patch: str) -> bool:
        scans.append("inline")
        return inline_tests_changed(pid, patch)

    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", operator.call)
    monkeypatch.setattr("swarmlab.sandbox.witness.check_static_anti_vacuity", static)
    monkeypatch.setattr("swarmlab.sandbox.witness.inline_tests_changed", inline)

    def verify(diff: str) -> tuple[Verdict, str | None, list[str]]:
        scans.clear()
        receipt = verify_attempt(
            problem,
            attempt(problem, diff),
            tmp_path / "repo",
            LocalProcessBackend(allow_unsandboxed_reason="unit test"),
        )
        return receipt.verdict, receipt.failure_reason, sorted(scans)

    limit = 1_048_576
    # One long comment line, so the scans that do run stay quick.
    empty = len(_new_file_diff("outside/a.rs", ["//"]))
    at_limit = _new_file_diff("outside/a.rs", ["//" + "x" * (limit - empty)])
    over_limit = _new_file_diff("outside/a.rs", ["//" + "x" * (limit - empty + 1)])
    assert len(at_limit) == limit and len(over_limit) == limit + 1
    hostile = Verdict.REJECTED_HOSTILE
    both = ["inline", "static"]
    assert verify(over_limit) == (hostile, "oversized patch", [])
    assert verify(at_limit) == (hostile, "outside allowed paths", both)
    # Every other guard rejection still yields to the inline-test reason.
    ignored = _new_file_diff("outside/a.rs", ["#[ignore]", "fn f() {}"])
    assert verify(ignored) == (hostile, "protected inline tests", both)


@pytest.mark.parametrize("branches", [0, 1, 2, 400])
def test_gate_on_else_chain_reaches_test_in_last_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branches: int
) -> None:
    chain = "if x {\n} else " * branches + "if y {\n} else {\n#[test]\nfn t() {}\n}\n"
    main = "fn w() {\nlet a = 1;\n" + chain + "}\n"
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", main=main)
    gate = PatchGuardGate(mirror=tmp_path / "repo")

    def inspect(added: str) -> GateDecision:
        return gate.inspect(
            problem,
            "--- a/verifier/src/main.rs\n+++ b/verifier/src/main.rs\n@@ -1,3 +1,4 @@\n"
            f" fn w() {{\n let a = 1;\n+{added}\n {main.splitlines()[2]}\n",
        )

    assert inspect("let b = 2;").ok
    # An unrelated gated statement before the chain does not gate the test.
    assert inspect(WINDOWS_GATE + " let b = 2;").ok
    for header in (WINDOWS_GATE, "if z {} else"):
        dec = inspect(header)
        assert not dec.ok and dec.verdict == Verdict.REJECTED_HOSTILE, (header, dec)
        assert dec.reason == "cannot preserve pinned inline tests"


def test_other_superlinear_gate_paths_scale_linearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx_dir, core_dir, fast_dir = tmp_path / "idx", tmp_path / "core", tmp_path / "fast"
    idx_dir.mkdir()
    core_dir.mkdir()
    fast_dir.mkdir()
    p_idx = pinned_fixture(idx_dir, monkeypatch, FP2_INDEX, "pass")
    g_idx = PatchGuardGate(mirror=idx_dir / "repo")

    p_core = pinned_fixture(core_dir, monkeypatch, FP2_CORE, "pass")
    g_core = PatchGuardGate(mirror=core_dir / "repo")

    p_fast = pinned_fixture(fast_dir, monkeypatch, FP2_FAST, "pass")
    g_fast = PatchGuardGate(mirror=fast_dir / "repo")

    # Unclosed #[ / #[ignore, repeated macro_rules! assert / mod std, stacked #[test],
    # nested/unclosed cfg(, use without ;, _FAST_BANNED fn ->, _tokens /-, _MACRO_CALL a::, else-chain.
    cases: list[tuple[PatchGuardGate, ProblemSpec, str, bool | Verdict]] = [
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s1.rs", ["#["] * 6000),
            Verdict.REJECTED_VACUOUS,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s2.rs", ["#[ignore"] * 6000),
            Verdict.REJECTED_HOSTILE,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s3.rs", ["macro_rules! assert"] * 3000),
            Verdict.REJECTED_HOSTILE,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s4.rs", ["mod std"] * 3000),
            Verdict.REJECTED_HOSTILE,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s5.rs", ["#[test]"] * 3000 + ["fn f() {}"]),
            True,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s6.rs", ["cfg("] * 6000),
            Verdict.REJECTED_VACUOUS,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff("verifier/src/s7.rs", ["cfg(" * 3000 + ")" * 3000]),
            Verdict.REJECTED_HOSTILE,
        ),
        (g_idx, p_idx, _new_file_diff("verifier/src/s8.rs", ["use a"] * 6000), True),
        (g_core, p_core, _new_file_diff("proved/FV/Proof/s8.lean", ["use a"] * 6000), True),
        (
            g_fast,
            p_fast,
            "--- a/proved/fast/par.rs\n+++ b/proved/fast/par.rs\n@@ -1 +1,3000 @@\n-old\n"
            + "+fn a() -> x\n" * 3000,
            True,
        ),
        (g_core, p_core, _new_file_diff("proved/FV/Proof/s10.lean", ["/-"] * 6000), True),
        (
            g_idx,
            p_idx,
            _new_file_diff(
                "verifier/src/s11.rs", ["#[test]", "fn t() {", "a::" * 6000 + "b;", "}"]
            ),
            True,
        ),
        (
            g_idx,
            p_idx,
            _new_file_diff(
                "verifier/src/s12.rs",
                [
                    "#[test]",
                    "fn t() { foo!(); }",
                    "fn w() {",
                    "if x { use a::*; } else " * 3000 + "{}",
                    "}",
                ],
            ),
            True,
        ),
    ]
    # Measure checker CPU, not interpreter startup or git scheduling.
    monkeypatch.setattr("swarmlab.cluster.live_gate.bounded", operator.call)
    t0 = time.thread_time()
    for gate, prob, diff, expected in cases:
        dec = gate.inspect(prob, diff)
        if expected is True:
            assert dec.ok, dec.reason
        else:
            assert not dec.ok and dec.verdict == expected, (dec, expected)
    # Previously these 13 cases together took >120s; now all 13 finish well under 3s total.
    assert time.thread_time() - t0 < 5.0
