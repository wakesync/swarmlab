import pytest

from swarmlab.sandbox.anti_vacuity import FP2_INDEX, fp2_rust_policy_preserved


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
