from collections.abc import Callable
from difflib import unified_diff
from pathlib import Path

import pytest

from swarmlab.cluster.live_gate import GateDecision, PatchGuardGate
from swarmlab.contracts.models import Verdict
from swarmlab.sandbox.anti_vacuity import FP2_INDEX, fp2_rust_policy_preserved
from test_fp2_packs import pinned_fixture


@pytest.mark.parametrize(
    "statement",
    [
        "use std as s;",
        "use ::std as s;",
        "use core as c;",
        "use std::*;",
        "use core::{self as c};",
        "extern crate std as s;",
        "std::env::args();",
        "core::env::var();",
        "env::var();",
        "env::args();",
        "crate::read_file();",
        "crate::create();",
        "read_file();",
        "create();",
    ],
)
def test_indexer_restricted_capabilities(statement: str) -> None:
    assert not fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", "", statement)


def test_indexer_preserves_existing_helpers() -> None:
    old = "fn create() {}\n"
    assert fp2_rust_policy_preserved(
        FP2_INDEX, "verifier/src/main.rs", old, old + "// use std as s;\nfn compute() {}\n"
    )


_BASE = """use std::arch::{asm as existing_asm};
unsafe extern "C" {
    fn close(fd: i32) -> i32;
}
fn compute(path: &str) {
    if std::env::args().any(check) { ready(); }
    let data = read_file(path);
    let size = data.len();
    let output = create("steps");
    consume(output, size);
}
"""


@pytest.fixture
def inspect_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", main=_BASE)
    gate = PatchGuardGate(mirror=tmp_path / "repo")

    def inspect(after: str):
        name = "verifier/src/main.rs"
        diff = "".join(
            unified_diff(
                _BASE.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name, n=1
            )
        )
        return gate.inspect(problem, diff)

    return inspect


@pytest.mark.parametrize(
    "statement",
    [
        '(read_file)("/tmp/x");',
        "(create)(path);",
        "let f = read_file; f(path);",
        "use std::{io}; io::stdin();",
        "use std::io;",
        "use std::io::{self, Write};",
        "use core::io;",
        "use std::io as streams;",
        "io::stdin();",
        "io::stdout();",
        "std::io::stderr();",
        "std::io::stdin();",
        *[
            "let create = |x| x; let read_file = |x| x; { use "
            + root
            + "::*; create(path); read_file(path); }"
            for root in ("crate", "super", "self")
        ],
        "let f = create; f(path);",
        "let f = self::create;",
        "let create = crate::create;",
        "use crate::{create as c, read_file as r};",
        "use super::read_file;",
        "start_of(path);",
        "crate::read_handed(path);",
        "read_handed(path);",
        "self::start_of(path);",
        "std::os::unix::fs::symlink(path, path);",
        "use std::os::unix;",
        "use core::os as platform;",
        "::std::os::unix::net::UnixStream::connect(path);",
        "Path::new(path).read_dir();",
        "Path::read_link(path);",
        "use std::{collections::HashMap, self as s};",
        "use std::{io as input};",
        *[
            f"path.{method}();"
            for method in [
                "metadata",
                "symlink_metadata",
                "exists",
                "try_exists",
                "canonicalize",
                "is_file",
                "is_dir",
                "is_symlink",
            ]
        ],
    ],
)
def test_reject_reference(inspect_patch: Callable[[str], GateDecision], statement: str) -> None:
    result = inspect_patch(_BASE.replace("    let data", f"    {statement}\n    let data"))
    assert result.verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    "decl",
    [
        "safe fn creat(path: *const u8, mode: u32) -> i32;",
        "fn open(path: *const u8) -> i32;",
        "static FD: i32;",
    ],
)
def test_reject_foreign(inspect_patch: Callable[[str], GateDecision], decl: str) -> None:
    assert (
        inspect_patch(_BASE.replace("    fn close", f"    {decl}\n    fn close")).verdict
        == Verdict.REJECTED_VACUOUS
    )


def test_reject_cache(inspect_patch: Callable[[str], GateDecision]) -> None:
    after = _BASE.replace(
        "    let data", '    let cache = (read_file)("cache");\n    let data'
    ).replace("    consume", '    let sink = (create)("cache");\n    consume')
    assert inspect_patch(after).verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    "after",
    [
        *[
            line + "\n" + _BASE
            for line in [
                "use std::arch::x86_64::*;",
                "use std::collections::HashMap as Fast;",
                "use std::fmt::Write as _;",
            ]
        ],
        _BASE.replace("    consume", "    let create = |x: usize| x + 1; create(2);\n    consume"),
        _BASE.replace("let data =", "let data: Vec<u8> ="),
        _BASE.replace('create("steps")', "create(path)"),
    ],
)
def test_allow_optimization(inspect_patch: Callable[[str], GateDecision], after: str) -> None:
    result = inspect_patch(after)
    assert result.ok, result


@pytest.mark.parametrize(
    "after",
    [
        _BASE.replace(
            "let data = read_file(path);",
            'let get = read_file; let data = get(path); get("/tmp/cache");',
        ),
        _BASE.replace("read_file(path)", "(read_file)(path)"),
        _BASE.replace('create("steps")', 'save("steps")')
        + "pub fn save(p: &str) -> File { create(p) }\n",
        _BASE.replace(
            "fn close(fd: i32)",
            '#[link_name = "creat"] pub safe fn close(path: *const u8, mode: u32)',
        ),
        _BASE.replace("unsafe extern", '#[link(name="other")]\nunsafe extern'),
        _BASE.replace('"C"', '"system"'),
        *[
            _BASE.replace("    consume", f"    {stmt}\n    consume")
            for stmt in [
                "let create = |p: &str| ([0u8; 1], create(p));",
                "let create = move |p: &str| ([0u8; 1], create(p));",
                'std::arch::asm!("syscall");',
                'std::arch::global_asm!("");',
                'core::arch::naked_asm!("");',
                'r#asm!("");',
                'existing_asm!("");',
                "use std::arch::asm as a;",
                "use std::arch::{asm as a, global_asm, naked_asm};",
                'std::env::var("X");',
                "std::env::temp_dir();",
                "std::env::args();",
                "std::env::args_os();",
                "use std::io::*;",
                "use std::io as input;",
                "std::io::stdin();",
            ]
        ],
    ],
)
def test_reject_capability_change(inspect_patch: Callable[[str], GateDecision], after: str) -> None:
    assert inspect_patch(after).verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    "after",
    [
        _BASE.replace(
            "if std::env::args().any(check)",
            "let inputs = std::env::args().any(check);\n    if inputs",
        ),
        _BASE.replace(
            "    consume", "    let create = move |x: usize| x + 1; create(2);\n    consume"
        ),
        *[
            f"use std::io::{name};\n" + _BASE
            for name in [
                "BufWriter",
                "Write",
                "Read",
                "BufRead",
                "Cursor",
                "Result",
                "Error",
                "{BufWriter, Write}",
            ]
        ],
    ],
)
def test_allow_safe_refactor(inspect_patch: Callable[[str], GateDecision], after: str) -> None:
    assert inspect_patch(after).ok


@pytest.mark.parametrize(
    "closure",
    [
        "loop { break |p| crate::read_file(p) }",
        "{ #[inline] |p| crate::read_file(p) }",
        "|p| crate::read_file(p)",
        "move |p| { crate::read_file(p) }",
        "|| crate::read_file(path)",
    ],
)
def test_helper_export(inspect_patch: Callable[[str], GateDecision], closure: str) -> None:
    after = _BASE.replace(
        "let data = read_file(path);",
        "static GET: std::sync::OnceLock<fn(&str) -> &'static [u8]> = std::sync::OnceLock::new();\n"
        f"let get: fn(&str) -> &'static [u8] = {closure}; _ = GET.set(get); let data = get(path);",
    )
    assert inspect_patch(after).verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize("helper", ["read_file", "create", "start_of", "read_handed"])
def test_fixed_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: str) -> None:
    before = f"#[inline]\nfn {helper}(path: &str) {{ consume(path); }}\n"
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass", main=before)
    gate = PatchGuardGate(mirror=tmp_path / "repo")
    for after in (
        before.replace("consume(path);", "grab(path) } fn grab(path: &str) { consume(path);"),
        before.replace("inline", "cold"),
    ):
        patch = "".join(
            unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                "a/verifier/src/main.rs",
                "b/verifier/src/main.rs",
            )
        )
        assert gate.inspect(problem, patch).verdict == Verdict.REJECTED_VACUOUS


@pytest.mark.parametrize(
    "file", ["stacks.rs", "tape.rs", "exact.rs", "main.rs", "compile/mod.rs", "compile/routines.rs"]
)
def test_base_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file: str) -> None:
    import subprocess

    import test_fp2_packs as packs

    name = "verifier/src/" + file
    before = "use crate::read_file;\nuse crate::create;\nfn compute() -> usize { 1 }\n"
    original = packs.fixture_repo

    def fixture(repo: Path, script: str, main: str) -> str:
        if file == "main.rs":
            return original(repo, script, before)
        original(repo, script, main)
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(before)
        if file == "compile/routines.rs":
            (repo / "verifier/src/memory.rs").write_text("fn run() {}\n")
            subprocess.run(["git", "add", "verifier/src/memory.rs"], cwd=repo, check=True)
        subprocess.run(["git", "add", name], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                "imports",
            ],
            cwd=repo,
            check=True,
        )
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    monkeypatch.setattr(packs, "fixture_repo", fixture)
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, "pass")
    patch = "".join(
        unified_diff(
            before.splitlines(True),
            before.replace("1", "2").splitlines(True),
            "a/" + name,
            "b/" + name,
        )
    )
    assert PatchGuardGate(mirror=tmp_path / "repo").inspect(problem, patch).ok
    gate = PatchGuardGate(mirror=tmp_path / "repo")
    for replacement in (
        "use crate::read_file as grab;",
        "pub(crate) use crate::read_file as grab;",
        "pub(super) use crate::read_file;",
        "pub const GRAB: fn(&str) -> &'static [u8] = crate::read_file;",
    ):
        after = before.replace("use crate::read_file;", replacement)
        patch = "".join(
            unified_diff(before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name)
        )
        assert gate.inspect(problem, patch).verdict == Verdict.REJECTED_VACUOUS, replacement
    if file == "compile/routines.rs":
        after = before.replace("use crate::create;", "pub(crate) use crate::create as make;")
        patch = "".join(
            unified_diff(before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name)
        )
        patch += "".join(
            unified_diff(
                ["fn run() {}\n"],
                ['fn run() { crate::compile::routines::make("steps"); }\n'],
                "a/verifier/src/memory.rs",
                "b/verifier/src/memory.rs",
            )
        )
        assert gate.inspect(problem, patch).verdict == Verdict.REJECTED_VACUOUS


def test_indexed_or(inspect_patch: Callable[[str], GateDecision]) -> None:
    after = _BASE.replace(
        "let data = read_file(path);", "let data = a[i] | b | read_file(path).len();"
    )
    assert inspect_patch(after).ok


def test_preserve_diagnostics_on_args_refactor() -> None:
    old = "fn stop() { if std::env::args().any(check) { report(std::io::stderr()); } }\n"
    new = "fn flag() -> bool { std::env::args().any(check) }\n" + old.replace(
        "std::env::args().any(check)", "flag()"
    )
    assert fp2_rust_policy_preserved(FP2_INDEX, "verifier/src/main.rs", old, new)
