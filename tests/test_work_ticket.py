"""Work ticket contract, linter and ``swarmlab tickets lint``."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from swarmlab.cli import main
from swarmlab.contracts.work_ticket import (
    FROZEN_NAMES,
    FROZEN_PATHS,
    ProofRule,
    TicketFileError,
    TicketKind,
    TicketLintReport,
    TicketProof,
    TicketRisk,
    WorkTicket,
    decode_ticket,
    is_sensitive_path,
    lint_payloads,
    lint_tickets,
    load_ticket_payloads,
    parse_open_pr_files,
    parse_ticket_text,
    ticket_json,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff

EXAMPLES = Path(__file__).parent / "fixtures" / "work_tickets" / "swarmlab-v1.yaml"
TEST = "tests/test_thing.py"
SOURCE = "src/swarmlab/harness/thing.py"
MUTATION = {"path": SOURCE, "old": "x > 0", "new": "True"}
CHECK = ["pytest", TEST]

PROOFS: dict[str, dict[str, Any]] = {
    "bugfix": {"rule": "fails_on_base", "command": ["pytest", f"{TEST}::test_new"]},
    "new_test": {"rule": "catches_mutations", "mutations": [MUTATION]},
    "test_speed": {
        "rule": "same_tests_faster",
        "command": ["pytest", f"{TEST}::test_slow"],
        "mutations": [MUTATION],
        "claims": ["42 states"],
        "min_speedup_percent": 30,
    },
    "docs": {"rule": "claims_match_code", "claims": ["The command exists."]},
    "refactor": {"rule": "behavior_unchanged", "command": CHECK},
}
OWNED = {
    "bugfix": [SOURCE, TEST],
    "new_test": [TEST],
    "test_speed": [TEST],
    "docs": ["docs/guide.md"],
    "refactor": [SOURCE],
}


def payload(kind: str = "bugfix", **changes: Any) -> dict[str, Any]:
    return {
        "id": "A",
        "goal": "One result.",
        "why": "Reproduced.",
        "kind": kind,
        "base_sha": "a" * 40,
        "owned_files": OWNED[kind],
        "read_first": ["src/swarmlab/contracts/models.py"],
        "depends_on": [],
        "check": CHECK,
        "proof": PROOFS[kind],
        "budget": {"turns": 5, "tokens": 1000, "wall_seconds": 60, "usd": 1, "attempts": 2},
        "stop_when": {"success": "Tests pass.", "report": ["Scope must grow."]},
        "risk": "normal",
    } | changes


def lint(*payloads: dict[str, Any], **kwargs: Any) -> TicketLintReport:
    return lint_payloads([(f"#{i}", item) for i, item in enumerate(payloads)], **kwargs)


def codes(*payloads: dict[str, Any], **kwargs: Any) -> set[str]:
    return set(lint(*payloads, **kwargs).codes)


# Accepted tickets


def test_example_tickets_pass() -> None:
    payloads = load_ticket_payloads(EXAMPLES)
    report = lint_payloads(payloads, open_pr_files=["src/swarmlab/harness/scrub.py", "README.md"])
    assert report.errors == ()
    assert report.tickets == tuple(f"T{n:02}" for n in range(1, 11))
    tickets = {ticket.id: ticket for ticket in (decode_ticket(raw) for _, raw in payloads)}
    assert tickets["T02"].depends_on == ("T01",)
    assert tickets["T02"].owned_files == tickets["T01"].owned_files


@pytest.mark.parametrize("kind", list(PROOFS))
def test_minimal_ticket_of_each_kind_passes(kind: str) -> None:
    assert lint(payload(kind)).errors == ()


def test_ticket_is_frozen_and_round_trips() -> None:
    for _, raw in load_ticket_payloads(EXAMPLES):
        ticket = decode_ticket(raw)
        text = ticket_json(ticket)
        assert decode_ticket(json.loads(text)) == ticket
        assert ticket_json(decode_ticket(json.loads(text))) == text
        for record in (ticket, ticket.proof, ticket.budget, ticket.stop_when):
            name = dataclasses.fields(record)[0].name
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(record, name, getattr(record, name))


# Schema


@pytest.mark.parametrize("field", [field.name for field in dataclasses.fields(WorkTicket)])
def test_every_field_is_required(field: str) -> None:
    raw = payload()
    del raw[field]
    report = lint(raw)
    assert [(error.code, error.field) for error in report.errors] == [("missing_field", field)]
    assert report.errors[0].ticket == ("#0" if field == "id" else "A")


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "a/b"},
        {"id": "a\n"},
        {"id": ""},
        {"goal": "  "},
        {"why": ""},
        {"kind": "feature"},
        {"risk": "low"},
        {"base_sha": "7d95ab7"},
        {"base_sha": "A" * 40},
        {"base_sha": "a" * 40 + "\n"},
        {"owned_files": TEST},
        {"depends_on": None},
        {"check": "pytest tests/test_thing.py"},
        {"stop_when": {"success": "ok", "report": []}},
        {"budget": {"turns": 5, "tokens": 1, "wall_seconds": 1, "usd": 1}},
        *(
            {"budget": payload()["budget"] | bad}
            for bad in (
                {"turns": 0},
                {"turns": True},
                {"tokens": 1.5},
                {"wall_seconds": "60"},
                {"usd": 0},
                {"usd": 4.01},
                {"attempts": 4},
            )
        ),
    ],
)
def test_bad_field_values_rejected(changes: dict[str, Any]) -> None:
    found = codes(payload() | changes)
    assert found and found <= {"invalid_field", "missing_field"}


def test_unknown_fields_rejected_at_every_level() -> None:
    assert codes(payload(owner="me")) == {"unknown_field"}
    assert codes(payload(proof=PROOFS["bugfix"] | {"skip": True})) == {"unknown_field"}


def test_non_json_values_rejected() -> None:
    assert codes(payload(why={1, 2})) == {"invalid_field"}
    assert codes(payload(budget=payload()["budget"] | {"usd": float("nan")})) == {"invalid_field"}
    assert codes(payload(why="\ud800")) == {"invalid_field"}


# Paths


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ("tests/*.py", "glob"),
        ("tests/test_?.py", "glob"),
        ("tests/test_[ab].py", "glob"),
        ("/etc/passwd", "absolute_path"),
        ("~/x.py", "absolute_path"),
        ("C:/x.py", "absolute_path"),
        ("../x.py", "path_traversal"),
        ("src/../pyproject.toml", "path_traversal"),
        ("", "invalid_path"),
        (".", "invalid_path"),
        ("./src/x.py", "invalid_path"),
        ("src//x.py", "invalid_path"),
        ("src/", "invalid_path"),
        ("src\\x.py", "invalid_path"),
        ("src/x y.py", "invalid_path"),
        ("src/x.py\n", "invalid_path"),
        ("-x.py", "invalid_path"),
        ("@args.txt", "invalid_path"),
        (".git/config", "invalid_path"),
    ],
)
def test_inexact_paths_rejected(path: str, code: str) -> None:
    assert code in codes(payload(owned_files=[SOURCE, TEST, path]))
    assert code in codes(payload(read_first=[path]))
    mutated = PROOFS["new_test"] | {"mutations": [MUTATION | {"path": path or " "}]}
    assert not lint(payload("new_test", proof=mutated)).ok


@given(st.text(max_size=30))
def test_accepted_paths_are_always_plain_relative_paths(path: str) -> None:
    if lint(payload(read_first=[path])).ok:
        assert not path.startswith(("/", "~", "-"))
        assert not set(path) & set("*?[\\\n\0 ")
        assert not {"", ".", ".."} & set(path.split("/"))


def test_owned_files_must_be_present_unique_and_disjoint_from_read_first() -> None:
    assert "empty_owned_files" in codes(payload(owned_files=[]))
    assert codes(payload(owned_files=[SOURCE, TEST, TEST])) == {"duplicate_path"}
    assert codes(payload(owned_files=[SOURCE, TEST, SOURCE.upper()])) == {"duplicate_path"}
    assert codes(payload(read_first=[SOURCE])) == {"owned_read_overlap"}
    assert codes(payload(read_first=["src/swarmlab/harness"])) == {"owned_read_overlap"}


@pytest.mark.parametrize("field", ["owned_files", "read_first"])
@pytest.mark.parametrize("parent", ["tests/unit", "TESTS/Unit"])
def test_parent_and_child_in_one_list_rejected(field: str, parent: str) -> None:
    base = [SOURCE, TEST] if field == "owned_files" else []
    paths = [*base, parent, "tests/unit/test_a.py"]
    report = lint(payload() | {field: paths})
    assert [(error.code, error.field) for error in report.errors] == [("path_overlap", field)]
    assert lint(payload() | {field: paths[::-1]}) == report
    # A shared name prefix is not a shared directory.
    assert lint(payload() | {field: [*base, "tests/unit", "tests/unit_a.py"]}).ok


def test_case_variant_report_does_not_depend_on_list_order() -> None:
    paths = [SOURCE, TEST, SOURCE.upper()]
    assert lint(payload(owned_files=paths)) == lint(payload(owned_files=paths[::-1]))


@pytest.mark.parametrize(
    "path",
    [
        *FROZEN_PATHS,
        *sorted(FROZEN_NAMES),
        "tests/conftest.py",
        "tests/sub/CONFTEST.py",
        ".github/workflows/ci.yml",
        ".smithers/gate-runner.ts",
        "SCRIPTS/gate.py",
    ],
)
@pytest.mark.parametrize("risk", list(TicketRisk))
def test_frozen_paths_rejected_at_any_risk(path: str, risk: str) -> None:
    assert "frozen_path" in codes(payload(owned_files=[SOURCE, TEST, path], risk=risk))


def test_bounded_sandbox_helper_is_frozen_even_if_explicitly_allowed() -> None:
    path = "src/swarmlab/sandbox/_bounded.py"
    owned = [SOURCE, TEST, path]
    assert codes(payload(owned_files=owned, risk="sensitive")) == {"frozen_path"}
    patch = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
    result = inspect_unified_diff(patch, (path,), FROZEN_PATHS)
    assert not result.ok and result.reason == "frozen path"


def test_ticket_checker_and_guest_image_recipe_are_frozen() -> None:
    for path in (
        "src/swarmlab/contracts/witness_output.py",
        "src/swarmlab/sandbox/ticket_checker.py",
        "scripts/build_swarmlab_ticket_rootfs.py",
        "scripts/ticket_rootfs",
        "scripts/ticket_rootfs/Dockerfile",
    ):
        owned = [SOURCE, TEST, path]
        assert codes(payload(owned_files=owned, risk="sensitive")) == {"frozen_path"}
    assert lint_payloads(load_ticket_payloads(EXAMPLES)).ok


@pytest.mark.parametrize(
    "name",
    ["agent", "batch", "git", "metrics", "publisher", "review", "session", "store", "swarm"],
)
def test_tickets_cannot_change_their_own_pipeline(name: str) -> None:
    owned = [SOURCE, TEST, f"src/swarmlab/cluster/ticket_{name}.py"]
    assert codes(payload(owned_files=owned, risk="sensitive")) == {"frozen_path"}


def test_frozen_paths_exist_in_the_repository() -> None:
    root = Path(__file__).resolve().parents[1]
    assert [path for path in FROZEN_PATHS if not (root / path).exists()] == []


def test_extra_frozen_paths_add_to_the_defaults() -> None:
    extra = ["src/swarmlab/harness/"]
    assert codes(payload(), extra_frozen_paths=extra) == {"frozen_path"}
    locked = payload(owned_files=[SOURCE, TEST, "uv.lock"])
    assert len(lint(locked, extra_frozen_paths=extra).errors) == 2
    for bad in ("src/*", "../x", ""):
        with pytest.raises(ValueError, match="invalid frozen path"):
            lint(payload(), extra_frozen_paths=[bad])


@pytest.mark.parametrize(
    "path",
    [
        "src/swarmlab/sandbox/local.py",
        "src/swarmlab/cluster/gateway_lease.py",
        "src/swarmlab/cluster/worker_daemon.py",
        "src/swarmlab/cluster/ticket_issuer.py",
        "src/swarmlab/harness/scrub.py",
        "src/swarmlab/rlvr/_secret_guard.py",
        "policies/cedar/check.py",
        "scripts/run_rlvr_pilot.py",
        "tests/test_authz_dns_pep.py",
        "tests/test_sandbox_witness.py",
    ],
)
def test_sensitive_paths_need_sensitive_risk(path: str) -> None:
    assert is_sensitive_path(path)
    owned = [SOURCE, TEST, path]
    assert codes(payload(owned_files=owned)) == {"sensitive_path"}
    assert codes(payload(owned_files=owned, risk="sensitive")) == set()


def test_ordinary_paths_are_not_sensitive() -> None:
    for path in (SOURCE, TEST, "src/swarmlab/harness/board.py", "docs/ARCHITECTURE.md"):
        assert not is_sensitive_path(path)


def test_a_listed_sensitive_path_does_not_cover_its_tests() -> None:
    assert is_sensitive_path("src/swarmlab/cluster/coordinator.py")
    assert not is_sensitive_path("tests/test_coordinator_leases.py")


@pytest.mark.parametrize("changed", [SOURCE, SOURCE.upper(), "src/swarmlab/harness"])
def test_open_pr_overlap_rejected(changed: str) -> None:
    assert codes(payload(), open_pr_files=["README.md", changed]) == {"open_pr_overlap"}
    assert codes(payload(), open_pr_files=["README.md", SOURCE + "x"]) == set()


INEXACT_OPEN_PATHS = [
    f"./{TEST}",
    f"/{TEST}",
    "tests//test_thing.py",
    "tests\\test_thing.py",
    "tests/../tests/test_thing.py",
    "tests/*.py",
    "/",
    "///",
]


@pytest.mark.parametrize("path", [*INEXACT_OPEN_PATHS, f" {TEST} ", "", " "])
def test_inexact_open_pr_paths_raise(path: str) -> None:
    with pytest.raises(ValueError, match="invalid open PR file"):
        lint(payload(), open_pr_files=["README.md", path])


def test_open_pr_directory_may_end_with_a_slash() -> None:
    assert codes(payload(), open_pr_files=["src/swarmlab/harness/"]) == {"open_pr_overlap"}


# Dependencies


@pytest.mark.parametrize(
    ("edges", "route"),
    [
        ({"A": ["A"]}, "A -> A"),
        ({"A": ["B"], "B": ["A"]}, "A -> B -> A"),
        ({"A": ["B"], "B": ["C"], "C": ["A"]}, "A -> B -> C -> A"),
        ({"A": ["B"], "B": ["C"], "C": ["B"]}, "B -> C -> B"),
    ],
)
def test_cycles_rejected(edges: dict[str, list[str]], route: str) -> None:
    items = [payload(id=name, depends_on=deps) for name, deps in edges.items()]
    for order in (items, items[::-1]):
        errors = lint(*order).errors
        assert [(error.code, error.message) for error in errors] == [("dependency_cycle", route)]


def test_separate_cycles_are_both_reported() -> None:
    edges = {"A": "B", "B": "A", "C": "D", "D": "C"}
    report = lint(*(payload(id=name, depends_on=[dep]) for name, dep in edges.items()))
    assert [error.message for error in report.errors] == ["A -> B -> A", "C -> D -> C"]


@given(st.lists(st.tuples(st.integers(0, 6), st.integers(0, 6)), max_size=14, unique=True))
def test_cycle_check_matches_topological_order(edges: list[tuple[int, int]]) -> None:
    deps = {n: {b for a, b in edges if a == n} for n in range(7)}
    items = [payload(id=f"T{n}", depends_on=[f"T{d}" for d in sorted(deps[n])]) for n in deps]
    left = dict(deps)
    while ready := [n for n, needs in left.items() if not needs & left.keys()]:
        for n in ready:
            del left[n]
    assert codes(*items) == ({"dependency_cycle"} if left else set())


def test_diamond_and_long_chain_accepted() -> None:
    edges = {"A": [], "B": ["A"], "C": ["A"], "D": ["B", "C"]}
    assert lint(*(payload(id=name, depends_on=deps) for name, deps in edges.items())).ok
    chain = [payload(id=f"T{n}", depends_on=[f"T{n - 1}"] if n else []) for n in range(300)]
    assert lint(*chain).ok


def test_missing_and_repeated_ids_rejected() -> None:
    assert codes(payload(depends_on=["Z"])) == {"missing_dependency"}
    assert codes(payload(), payload(id="B", depends_on=["A", "A"])) == {"duplicate_dependency"}
    assert codes(payload(), payload()) == {"duplicate_id"}
    assert codes(payload(), payload(id="a")) == {"duplicate_id"}
    assert lint_tickets([]).codes == {"empty_set"}


def test_case_colliding_ids_report_does_not_depend_on_input_order() -> None:
    items = [payload(id=name) for name in ("A", "a", "B")]
    report = lint(*items)
    assert [(error.ticket, error.code) for error in report.errors] == [("A", "duplicate_id")]
    assert "'A', 'a'" in report.errors[0].message
    for order in permutations(items):
        assert lint(*order) == report


def test_duplicate_ids_do_not_hide_a_cycle() -> None:
    own_cycle = [payload(depends_on=["A"]), payload()]
    split_cycle = [payload(depends_on=["B"]), payload(), payload(id="B", depends_on=["A"])]
    for items in (own_cycle, split_cycle):
        report = lint(*items)
        assert report.codes == {"duplicate_id", "dependency_cycle"}
        for order in permutations(items):
            assert lint(*order) == report


# Checks


@pytest.mark.parametrize(
    "check",
    [
        ["pytest", f"{TEST}::TestThing::test_x[a-1]"],
        ["ruff", "check"],
        ["ruff", "check", "src", "tests"],
        ["ruff", "format", "--check", SOURCE],
        ["pyright"],
        ["pyright", SOURCE],
        ["python3", "-B", "scripts/arch_lint.py"],
    ],
)
def test_allowed_checks(check: list[str]) -> None:
    assert codes(payload("docs", check=check)) == set()


@pytest.mark.parametrize(
    "check",
    [
        [],
        ["pytest"],
        ["pytest", "tests"],
        ["pytest", "tests/conftest.py"],
        ["pytest", "src/test_x.py"],
        ["pytest", "/tmp/test_x.py"],
        ["pytest", "tests/../test_x.py"],
        ["pytest", "-k", "x", TEST],
        ["pytest", TEST, "--co"],
        ["pytest", f"{TEST}::"],
        ["pytest", f"{TEST}\n"],
        ["python3", "-m", "pytest", TEST],
        ["ruff", "check", "--fix"],
        ["ruff", "check", "@args.txt"],
        ["ruff", "check", "../x"],
        ["ruff", "format"],
        ["pyright", "--version"],
        ["python3", "scripts/arch_lint.py"],
        ["python3", "-B", "scripts/arch_lint.py", "x"],
        ["bash", "-c", "true"],
        ["/usr/bin/pytest", TEST],
        ["true"],
    ],
)
def test_other_checks_rejected(check: list[str]) -> None:
    assert codes(payload("docs", check=check)) == {"check_not_allowed"}


# Proofs


@pytest.mark.parametrize("kind", list(TicketKind))
@pytest.mark.parametrize("rule", list(ProofRule))
def test_each_kind_accepts_only_its_own_rule(kind: TicketKind, rule: ProofRule) -> None:
    proof = PROOFS[kind.value]
    expected: set[str] = set() if proof["rule"] == rule.value else {"proof_rule"}
    assert codes(payload(kind.value, proof=proof | {"rule": rule.value})) == expected


@pytest.mark.parametrize(
    ("kind", "field"),
    [(kind, field) for kind, proof in PROOFS.items() for field in proof if field != "rule"],
)
def test_each_required_proof_field_is_enforced(kind: str, field: str) -> None:
    proof = {key: value for key, value in PROOFS[kind].items() if key != field}
    errors = lint(payload(kind, proof=proof)).errors
    assert [(error.code, error.field) for error in errors] == [("proof_missing", f"proof.{field}")]


@pytest.mark.parametrize(
    ("kind", "extra"),
    [
        ("bugfix", {"claims": ["Trust me."]}),
        ("new_test", {"command": CHECK}),
        ("docs", {"min_speedup_percent": 30}),
        ("refactor", {"mutations": [MUTATION | {"path": "src/swarmlab/harness/other.py"}]}),
    ],
)
def test_unused_proof_fields_rejected(kind: str, extra: dict[str, Any]) -> None:
    assert codes(payload(kind, proof=PROOFS[kind] | extra)) == {"proof_unexpected"}


def test_bugfix_proof_must_name_an_owned_test_that_the_check_runs() -> None:
    def proof(*command: str) -> dict[str, Any]:
        return PROOFS["bugfix"] | {"command": list(command)}

    assert codes(payload(proof=proof("true"))) == {"proof_command"}
    assert codes(payload(proof=proof("pytest", TEST))) == {"proof_command"}
    other = "tests/test_other.py"
    foreign = payload(proof=proof("pytest", f"{other}::test_x"), check=["pytest", other])
    assert codes(foreign) == {"proof_scope"}
    assert codes(payload(check=["ruff", "check"])) == {"check_coverage"}
    # A longer name that shares a prefix is a different test.
    assert codes(payload(check=["pytest", f"{TEST}::test_newer"])) == {"check_coverage"}
    assert codes(payload(check=["pytest", f"{TEST}::test_new"])) == set()


def test_mutations_must_change_a_file_the_ticket_does_not_own() -> None:
    for mutation in (MUTATION | {"path": TEST}, MUTATION | {"new": MUTATION["old"]}):
        proof = PROOFS["new_test"] | {"mutations": [mutation]}
        assert codes(payload("new_test", proof=proof)) == {"proof_mutation"}


def test_speedup_below_thirty_percent_rejected() -> None:
    proof = PROOFS["test_speed"] | {"min_speedup_percent": 29}
    assert codes(payload("test_speed", proof=proof)) == {"proof_speedup"}


@pytest.mark.parametrize("owned", [TEST, "tests", "TESTS/test_thing.py", "Tests"])
def test_refactor_may_not_own_its_behavior_tests(owned: str) -> None:
    assert codes(payload("refactor", owned_files=[SOURCE, owned])) == {"proof_scope"}


@pytest.mark.parametrize("owned", ["tests", "TESTS/test_thing.py"])
def test_bugfix_must_own_the_exact_proof_file(owned: str) -> None:
    assert codes(payload(owned_files=[SOURCE, owned])) == {"proof_scope"}


def test_new_test_must_own_and_run_a_test_file() -> None:
    assert codes(payload("new_test", owned_files=["tests/helper.py"])) == {"proof_scope"}
    assert codes(payload("new_test", check=["pyright"])) == {"check_coverage"}


@pytest.mark.parametrize("kind", ["new_test", "test_speed", "docs"])
def test_narrow_kinds_may_not_own_source(kind: str) -> None:
    owned = [*OWNED[kind], "src/swarmlab/harness/other.py"]
    assert codes(payload(kind, owned_files=owned)) == {"kind_scope"}


# Direct construction and determinism


def test_direct_construction_validates() -> None:
    ticket = decode_ticket(payload())
    with pytest.raises(ValidationError):
        dataclasses.replace(ticket, base_sha="main")
    wrong = dataclasses.replace(ticket, proof=TicketProof(rule=ProofRule.CLAIMS_MATCH_CODE))
    assert lint_tickets([wrong]).codes == {"proof_rule"}


def test_report_does_not_depend_on_input_order() -> None:
    items = [payload(id=name, owned_files=["uv.lock", "/x"], depends_on=["Q"]) for name in "CAB"]
    report = lint(*items, open_pr_files=["uv.lock", "a"])
    assert report == lint(*items[::-1], open_pr_files=["a", "uv.lock"])
    assert not report.ok


# Files


@pytest.mark.parametrize(
    ("text", "is_yaml"),
    [
        ('{"id": "A", "id": "B"}', False),
        ("{", False),
        ("[]", False),
        ('{"tickets": []}', False),
        ('{"tickets": {}}', False),
        ('{"tickets": [{}], "note": 1}', False),
        ("[" * 100_000, False),
        ("id: A\nid: B\n", True),
        ("tickets: [&a {id: A}, *a]\n", True),
        ("id: !!python/object:os.system x\n", True),
        ("id: A\n---\nid: B\n", True),
        ("id: !!bool maybe\n", True),
        ("id: !!timestamp nope\n", True),
        ("id: !!int nope\n", True),
        ('id: !!int ""\n', True),
        ("id: 2026-99-99\n", True),
        ("id: 1" + ":1" * 200 + ".5\n", True),  # Base-60 float too large to convert.
        ("", True),
    ],
)
def test_unreadable_documents_rejected(text: str, is_yaml: bool) -> None:
    with pytest.raises(TicketFileError):
        parse_ticket_text(text, "x", is_yaml=is_yaml)


def test_directory_loads_every_ticket_file(tmp_path: Path) -> None:
    with pytest.raises(TicketFileError, match="no ticket files"):
        load_ticket_payloads(tmp_path)
    (tmp_path / "b.json").write_text(json.dumps(payload(id="B", depends_on=["A"])))
    (tmp_path / "a.yaml").write_text(json.dumps({"tickets": [payload()]}))
    (tmp_path / "notes.txt").write_text("ignored")
    payloads = load_ticket_payloads(tmp_path)
    assert [source for source, _ in payloads] == ["a.yaml[0]", "b.json"]
    assert lint_payloads(payloads).ok


def test_unlistable_directory_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(_: Path) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", deny)
    with pytest.raises(TicketFileError, match="Permission denied"):
        load_ticket_payloads(tmp_path)


def test_unsupported_oversized_and_non_utf8_files_rejected(tmp_path: Path) -> None:
    contents = {"a.txt": b"{}", "b.json": b" " * 1_048_577, "c.json": b"\xff"}
    for name, content in contents.items():
        (tmp_path / name).write_bytes(content)
        with pytest.raises(TicketFileError):
            load_ticket_payloads(tmp_path / name)
    with pytest.raises(TicketFileError):
        load_ticket_payloads(tmp_path / "missing.json")


def test_open_pr_file_formats(tmp_path: Path) -> None:
    path = tmp_path / "open"
    for text, expected in (
        ('["a", "b"]', ("a", "b")),
        ('{"182": ["a"], "183": ["b"]}', ("a", "b")),
        ("a\n\nb\n", ("a", "b")),
        ("[]", ()),
        (f" {TEST} \n  \ntests/\n", (TEST, "tests")),
        (json.dumps([f" {TEST} ", "tests/"]), (TEST, "tests")),
    ):
        path.write_text(text)
        assert parse_open_pr_files(path) == expected
    for text in ("", " \n", "[1]", '[""]', '[" "]', '{"182": "a"}', "[", '{"1": [], "1": []}'):
        path.write_text(text)
        with pytest.raises(TicketFileError):
            parse_open_pr_files(path)


@pytest.mark.parametrize("entry", INEXACT_OPEN_PATHS)
def test_open_pr_file_rejects_inexact_paths_in_every_format(tmp_path: Path, entry: str) -> None:
    path = tmp_path / "open"
    for text in (f"README.md\n{entry}\n", json.dumps([entry]), json.dumps({"182": [entry]})):
        path.write_text(text)
        with pytest.raises(TicketFileError, match="invalid open PR file"):
            parse_open_pr_files(path)


# CLI


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str, str]]:
    def call(*args: object) -> tuple[int, str, str]:
        code = main(["tickets", "lint", *map(str, args)])
        output = capsys.readouterr()
        return code, output.out, output.err

    return call


def test_cli_accepts_examples(run: Callable[..., tuple[int, str, str]], tmp_path: Path) -> None:
    open_prs = tmp_path / "open.json"
    open_prs.write_text("[]")
    code, out, err = run(EXAMPLES, "--open-pr-files", open_prs)
    assert (code, err) == (0, "")
    assert json.loads(out)["ok"] is True
    assert run(EXAMPLES, "--format", "text") == (0, "10 tickets, 0 errors\n", "")


def test_cli_reports_violations(run: Callable[..., tuple[int, str, str]], tmp_path: Path) -> None:
    open_prs = tmp_path / "open.txt"
    open_prs.write_text("tests/test_task_board.py\n")
    args = (EXAMPLES, "--open-pr-files", open_prs, "--frozen-path", "src/swarmlab/harness")
    code, out, err = run(*args)
    assert (code, err) == (1, "")
    report = json.loads(out)
    assert [(item["ticket"], item["code"]) for item in report["errors"]] == [
        ("T01", "frozen_path"),
        ("T01", "open_pr_overlap"),
        ("T02", "frozen_path"),
        ("T02", "open_pr_overlap"),
    ]
    assert run(*args) == (code, out, err)
    code, out, _ = run(*args, "--format", "text")
    assert code == 1
    assert out.startswith("T01: frozen_path: owned_files: ")
    assert out.endswith("10 tickets, 4 errors\n")


def test_cli_reports_unreadable_input(
    run: Callable[..., tuple[int, str, str]], tmp_path: Path
) -> None:
    bad_tag = tmp_path / "bad.yaml"
    bad_tag.write_text("id: !!bool maybe\n")
    bad_open = tmp_path / "open.txt"
    bad_open.write_text("./tests/test_task_board.py\n")
    for args in (
        (tmp_path / "missing.yaml",),
        (bad_tag,),
        (EXAMPLES, "--open-pr-files", bad_open),
        (EXAMPLES, "--open-pr-files", tmp_path / "missing"),
        (EXAMPLES, "--frozen-path", "src/*"),
    ):
        code, out, err = run(*args)
        assert (code, out) == (1, "")
        assert err.startswith("error: ")
