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
            for name in ["BufWriter", "Write", "Read", "BufRead", "Cursor", "Result", "Error"]
        ],
    ],
)
def test_allow_safe_refactor(inspect_patch: Callable[[str], GateDecision], after: str) -> None:
    assert inspect_patch(after).ok
