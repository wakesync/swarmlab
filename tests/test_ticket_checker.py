"""Ticket check allowlist, base-check preflight and guest image recipe."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest

from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import (
    FROZEN_NAMES,
    FROZEN_PATHS,
    TicketMutation,
    decode_ticket,
    load_ticket_payloads,
)
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.protocol import TRUNCATION_MARKER, ExecutionOutput, ExecutionRequest
from swarmlab.sandbox.ticket_checker import (
    GUEST_PYTHON,
    CheckCommand,
    CheckPhase,
    CheckTool,
    Disposition,
    RunOutcome,
    TicketCheckError,
    TicketCheckRequest,
    TicketCheckResult,
    TicketCheckStatus,
    classify,
    parse_check_command,
    request_for_ticket,
    run_base_check,
    validate_request,
    verdicts_identical,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "scripts" / "ticket_rootfs"

CHECK = ("pytest", "tests/test_calc.py")
NEW = ("pytest", "tests/test_new.py")
CALC = "def clamp(x: int) -> int:\n    return max(x, 0)\n"
CALC_TEST = """\
from calc import clamp


def test_positive() -> None:
    assert clamp(2) == 2
"""


def new_file(path: str, text: str) -> str:
    lines = text.splitlines()
    body = "".join(f"+{line}\n" for line in lines)
    return f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


SOURCE_PATCH = """\
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,2 +1,2 @@
 def clamp(x: int) -> int:
-    return max(x, 0)
+    return x
"""
MUTATION = TicketMutation("src/calc.py", "max(x, 0)", "x")
# Nothing in the fixtures can tell this one from the original.
EQUIVALENT = TicketMutation("src/calc.py", "max(x, 0)", "max(0, x)")
CATCHES = new_file(
    "tests/test_new.py",
    "from calc import clamp\n\n\ndef test_negative() -> None:\n    assert clamp(-1) == 0\n",
)
MISSES = new_file(
    "tests/test_new.py",
    "from calc import clamp\n\n\ndef test_zero() -> None:\n    assert clamp(0) == 0\n",
)
FAILS_ON_BASE = new_file(
    "tests/test_new.py",
    "from calc import clamp\n\n\ndef test_cap() -> None:\n    assert clamp(500) == 100\n",
)
BROKEN_IMPORT = new_file(
    "tests/test_new.py", "from calc import absent\n\n\ndef test_x() -> None:\n    absent()\n"
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "origin"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/calc.py").write_text(CALC)
    (root / "tests/test_calc.py").write_text(CALC_TEST)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base")
    return root, git(root, "rev-parse", "HEAD")


Reply = tuple[int, str, str] | str
PASS: Reply = (0, "1 passed in 0.01s", "")
FAIL: Reply = (1, "1 failed in 0.01s", "")


class ScriptedBackend:
    """Replays canned results and records the workspace each run received."""

    sandbox_kind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance = True

    def __init__(self, *replies: Reply, dirty: bool = False) -> None:
        self.replies = list(replies)
        self.dirty = dirty
        self.requests: list[ExecutionRequest] = []
        self.trees: list[set[str]] = []

    def is_available(self) -> bool:
        return True

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        self.requests.append(request)
        self.trees.append(
            {
                p.relative_to(request.workdir).as_posix()
                for p in request.workdir.rglob("*")
                if p.is_file()
            }
        )
        if self.dirty:
            (request.workdir / "leftover").write_text("state")
            (request.workdir / "src/calc.py").write_text("broken")
        reply = self.replies.pop(0)
        if reply == "raise":
            raise RuntimeError("vm died")
        timed_out = reply == "timeout"
        code, out, err = (124, "", "") if isinstance(reply, str) else reply
        count = len(self.requests)
        return ExecutionOutput(
            code,
            out,
            err,
            0.1 * count,
            timed_out,
            self.sandbox_kind,
            True,
            None,
            f"per-vm-digest-{count}",
        )


def scripted(repo: tuple[Path, str], backend: ScriptedBackend, **changes: Any) -> TicketCheckResult:
    request = replace(TicketCheckRequest(repo[1], CHECK), **changes)
    return run_base_check(repo[0], request, backend)


def local(repo: tuple[Path, str], **changes: Any) -> TicketCheckResult:
    request = replace(TicketCheckRequest(repo[1], CHECK, command_timeout_seconds=60), **changes)
    backend = LocalProcessBackend("unit test of trusted fixtures")
    return run_base_check(repo[0], request, backend, python=sys.executable)


# Allowlist


@pytest.mark.parametrize(
    ("command", "tool", "targets"),
    [
        ("pytest tests/test_a.py", CheckTool.PYTEST, ("tests/test_a.py",)),
        ("pytest -q tests/test_a.py::test_b", CheckTool.PYTEST, ("tests/test_a.py::test_b",)),
        (
            "python -B -m pytest tests/sub/test_a.py::TestC::test_b[x-1.5]",
            CheckTool.PYTEST,
            ("tests/sub/test_a.py::TestC::test_b[x-1.5]",),
        ),
        ("ruff check", CheckTool.RUFF_CHECK, ()),
        ("ruff check .", CheckTool.RUFF_CHECK, (".",)),
        ("ruff format --check src/swarmlab", CheckTool.RUFF_FORMAT, ("src/swarmlab",)),
        ("python3 -m pyright src/a.py tests", CheckTool.PYRIGHT, ("src/a.py", "tests")),
        ("ruff check docs/x+y.py .github", CheckTool.RUFF_CHECK, ("docs/x+y.py", ".github")),
        ("scripts/arch_lint.py", CheckTool.ARCH_LINT, ()),
        ("python3 -B scripts/arch_lint.py", CheckTool.ARCH_LINT, ()),
    ],
)
def test_accepts_allowlisted_commands(
    command: str, tool: CheckTool, targets: tuple[str, ...]
) -> None:
    parsed = parse_check_command(command.split())
    assert parsed == CheckCommand(tool, targets)
    argv = parsed.argv()
    assert argv[:2] == (GUEST_PYTHON, "-B")
    assert argv[len(argv) - len(targets) :] == targets


@pytest.mark.parametrize(
    "command",
    [
        (),
        ("",),
        ("bash", "-c", "pytest tests/test_a.py"),
        ("sh", "tests/test_a.py"),
        ("/usr/bin/pytest", "tests/test_a.py"),
        ("env", "pytest", "tests/test_a.py"),
        ("uv", "run", "pytest", "tests/test_a.py"),
        ("python", "-c", "print(1)"),
        ("python", "-e", "x"),
        ("python", "-m", "http.server"),
        ("python", "-m", "scripts/arch_lint.py"),
        ("python", "scripts/gate.py"),
        ("python", "pytest", "tests/test_a.py"),
        ("pytest",),
        ("pytest", "tests"),
        ("pytest", "-k", "name"),
        ("pytest", "-p", "evil"),
        ("pytest", "-c", "evil.ini", "tests/test_a.py"),
        ("pytest", "--rootdir=/", "tests/test_a.py"),
        ("pytest", "@args.txt"),
        ("pytest", "tests/conftest.py"),
        ("pytest", "tests/test_a.py", "tests/test_a.py"),
        ("pytest", "tests/../test_a.py"),
        ("pytest", "../tests/test_a.py"),
        ("pytest", "/tests/test_a.py"),
        ("pytest", "tests//test_a.py"),
        ("pytest", "tests/test_*.py"),
        ("pytest", "tests/test_a.py; id"),
        ("pytest", "tests/test_a.py&&id"),
        ("pytest", "tests/test_a.py|id"),
        ("pytest", "tests/test_a.py::test_b[a]b]"),
        ("pytest", "tests/test_a.py::test_b[a\nb]"),
        ("pytest", "tests/test_a.py\n"),
        ("pytest", "tests/test_a.py::test_b\nid"),
        ("ruff", "check", "--fix"),
        ("ruff", "check", "--config=x"),
        ("ruff", "format", "src"),
        ("ruff", "clean"),
        ("ruff", "check", "src/.."),
        ("ruff", "check", "/etc"),
        ("ruff", "check", "@args.txt"),
        ("ruff", "check", "src/*.py"),
        ("pyright", "-p", "x"),
        ("pyright", "--pythonpath", "/bin/sh"),
        ("scripts/arch_lint.py", "x"),
        ("scripts/gate.py", "all"),
    ],
)
def test_rejects_everything_else(command: tuple[str, ...]) -> None:
    with pytest.raises(TicketCheckError):
        parse_check_command(command)


def test_parameter_ids_may_hold_spaces_and_punctuation() -> None:
    # These reach the tool as one argument, so shell characters mean nothing.
    node = "tests/test_a.py::test_b[f(x, 1) $(id) 'q']"
    assert parse_check_command(("pytest", node)).argv()[-1] == node


def test_rejects_shell_string_and_direct_construction() -> None:
    with pytest.raises(TicketCheckError, match="argument list"):
        parse_check_command("ruff check")
    with pytest.raises(TicketCheckError):
        CheckCommand(CheckTool.PYTEST, ("--pdb",))
    with pytest.raises(TicketCheckError):
        CheckCommand(CheckTool.RUFF_CHECK, tuple(f"src/a{i}.py" for i in range(65)))


# Outcome classification


@pytest.mark.parametrize(
    ("command", "code", "out", "err", "expected"),
    [
        (CHECK, 0, "3 passed in 1s", "", RunOutcome.PASSED),
        (CHECK, 0, "3 skipped in 1s", "", RunOutcome.VACUOUS),
        (CHECK, 0, "", "", RunOutcome.VACUOUS),
        (CHECK, 1, "1 failed, 2 passed in 1s", "", RunOutcome.FAILED),
        (CHECK, 1, "", "No module named pytest", RunOutcome.ERROR),
        (CHECK, 1, "1 error in 1s", "", RunOutcome.ERROR),
        (CHECK, 2, "1 error in 1s", "", RunOutcome.ERROR),
        (CHECK, 4, "", "ERROR: not found: tests/x.py::test_y", RunOutcome.TARGET_MISSING),
        (CHECK, 4, "", "ERROR: usage", RunOutcome.ERROR),
        (CHECK, 5, "no tests ran", "", RunOutcome.ERROR),
        (CHECK, 0, "3 passed, 1 warning in 65.10s (0:01:05)\n", "", RunOutcome.PASSED),
        (CHECK, 0, "1 failed, 3 passed in 1s", "", RunOutcome.ERROR),
        (CHECK, 0, "3 passed, 1 error in 1s", "", RunOutcome.ERROR),
        # Only the last line is pytest's own.
        (CHECK, 0, "1 passed\ns\n1 skipped in 0.01s", "", RunOutcome.VACUOUS),
        (CHECK, 0, "1 passed in 0.01s\n1 skipped in 0.01s", "", RunOutcome.VACUOUS),
        (CHECK, 0, "x 1 passed in 0.01s", "", RunOutcome.VACUOUS),
        (CHECK, 1, "1 failed\nE\n1 error in 0.01s", "", RunOutcome.ERROR),
        (CHECK, 1, "0 failed, 1 error in 0.01s", "", RunOutcome.ERROR),
        (CHECK, 1, "1 failed in 0.01s", f"\n{TRUNCATION_MARKER}\n", RunOutcome.ERROR),
        (("ruff", "check"), 1, "F401 unused", f"\n{TRUNCATION_MARKER}\n", RunOutcome.ERROR),
        (("ruff", "check"), 0, "", "", RunOutcome.PASSED),
        (("ruff", "check"), 1, "F401 unused", "", RunOutcome.FAILED),
        (("ruff", "check"), 2, "", "bad config", RunOutcome.ERROR),
        (("pyright",), 1, "1 error", "", RunOutcome.FAILED),
        (("scripts/arch_lint.py",), 1, "", "Traceback", RunOutcome.ERROR),
        (("scripts/arch_lint.py",), -9, "x", "", RunOutcome.ERROR),
    ],
)
def test_classify(
    command: tuple[str, ...], code: int, out: str, err: str, expected: RunOutcome
) -> None:
    output = ExecutionOutput(
        code, out, err, 0.0, False, SandboxKind.LOCAL_PROCESS, False, "test", "digest"
    )
    parsed = parse_check_command(command)
    assert classify(parsed, output) is expected
    assert classify(parsed, replace(output, timed_out=True)) is RunOutcome.TIMED_OUT
    assert classify(parsed, replace(output, truncated=True)) is RunOutcome.ERROR


@pytest.mark.slow
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_local_backend_reports_truncation(tmp_path: Path, stream: str) -> None:
    backend = LocalProcessBackend("unit test of trusted fixtures")
    code = f"import sys; sys.{stream}.write('F401 ' * 300000)"
    output = backend.run(ExecutionRequest(tmp_path, (sys.executable, "-c", code), 60, {}))
    assert output.returncode == 1 and output.truncated
    assert classify(parse_check_command(("ruff", "check")), output) is RunOutcome.ERROR


# Base check


def test_three_passes_are_ok_with_clean_workspaces(repo: tuple[Path, str]) -> None:
    (repo[0] / "src/calc.py").write_text("uncommitted edit")
    backend = ScriptedBackend(PASS, PASS, PASS, dirty=True)
    result = scripted(repo, backend)
    assert result.ok and result.disposition is Disposition.ADMIT
    assert result.security_acceptance
    assert [run.phase for run in result.runs] == [CheckPhase.CHECK] * 3
    assert [run.exit_code for run in result.runs] == [0, 0, 0]
    assert backend.trees == [{"src/calc.py", "tests/test_calc.py"}] * 3
    assert len({request.workdir for request in backend.requests}) == 3
    assert not any(request.workdir.exists() for request in backend.requests)
    assert all(request.network_disabled for request in backend.requests)


@pytest.mark.parametrize("failing", [0, 1, 2])
def test_one_failure_of_three_is_flaky(repo: tuple[Path, str], failing: int) -> None:
    replies = [PASS, PASS, PASS]
    replies[failing] = FAIL
    result = scripted(repo, ScriptedBackend(*replies))
    assert result.status is TicketCheckStatus.FLAKY
    assert result.disposition is Disposition.HOLD


@pytest.mark.parametrize(
    ("replies", "status", "disposition"),
    [
        ([FAIL] * 3, TicketCheckStatus.CHECK_FAILED, Disposition.REJECT),
        ([(0, "2 skipped", "")] * 3, TicketCheckStatus.CHECK_FAILED, Disposition.REJECT),
        (["timeout"], TicketCheckStatus.TIMED_OUT, Disposition.REJECT),
        (["raise"], TicketCheckStatus.INFRA_ERROR, Disposition.RETRY),
    ],
)
def test_bad_base_checks(
    repo: tuple[Path, str],
    replies: list[Reply],
    status: TicketCheckStatus,
    disposition: Disposition,
) -> None:
    result = scripted(repo, ScriptedBackend(*replies))
    assert (result.status, result.disposition) == (status, disposition)


def test_total_budget_stops_before_a_run_that_might_not_fit(repo: tuple[Path, str]) -> None:
    ticks = iter([0.0, 0.0, 50.0])
    request = TicketCheckRequest(
        repo[1], CHECK, command_timeout_seconds=60, total_timeout_seconds=100
    )
    backend = ScriptedBackend(PASS, PASS, PASS)
    result = run_base_check(repo[0], request, backend, clock=lambda: next(ticks))
    assert result.status is TicketCheckStatus.TIMED_OUT
    assert len(result.runs) == 1


def test_verdict_ignores_timing_but_not_outcome(repo: tuple[Path, str]) -> None:
    slow: Reply = (0, "1 passed in 9.99s", "")
    first = scripted(repo, ScriptedBackend(PASS, PASS, PASS))
    second = scripted(repo, ScriptedBackend(slow, slow, slow))
    failed = scripted(repo, ScriptedBackend(FAIL, FAIL, FAIL))
    assert first.runs != second.runs
    assert verdicts_identical([first, second])
    assert not verdicts_identical([first, failed])
    assert not verdicts_identical([first])


@pytest.mark.parametrize(
    "changes",
    [
        {"base_sha": "HEAD"},
        {"check": ("bash", "-c", "id")},
        {"proof": ("python", "-c", "1")},
        {"command_timeout_seconds": 0},
        {"command_timeout_seconds": 901, "total_timeout_seconds": 1000},
        {"total_timeout_seconds": 10},
        {"test_patch": CATCHES},
        {"mutations": (MUTATION,)},
        {"check": NEW, "check_target_is_new": True},
        {"check": ("ruff", "check"), "proof": NEW, "check_target_is_new": True},
        {"proof": NEW, "test_patch": SOURCE_PATCH},
        {"proof": NEW, "test_patch": "not a diff"},
        {"proof": NEW, "mutations": (MUTATION, MUTATION)},
        {"proof": NEW, "mutations": (TicketMutation("src/calc.py", "x", "x"),)},
        {"proof": NEW, "mutations": (TicketMutation("src/absent.py", "x", "y"),)},
        {"proof": NEW, "mutations": (TicketMutation("src", "x", "y"),)},
        {"proof": NEW, "mutations": (TicketMutation("src/../src/calc.py", "max", "min"),)},
        {"proof": NEW, "mutations": (TicketMutation("tests/test_calc.py", "== 2", "== 3"),)},
        {"proof": NEW, "test_patch": new_file("tests/conftest.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("tests/sub/conftest.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("tests/pytest.ini", "[pytest]")},
        {"proof": NEW, "test_patch": new_file("tests/../src/x.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("tests/pyrightconfig.json", "{}")},
        {"proof": NEW, "test_patch": new_file("tests/sub/SiteCustomize.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("scripts/check_spec_drift.py", "x = 1")},
    ],
)
def test_invalid_requests_never_execute(repo: tuple[Path, str], changes: dict[str, Any]) -> None:
    backend = ScriptedBackend()
    result = scripted(repo, backend, **changes)
    assert result.status is TicketCheckStatus.INVALID_REQUEST
    assert not backend.requests and not result.security_acceptance


@pytest.mark.parametrize(
    "path",
    [
        *(f"src/{name}" for name in sorted(FROZEN_NAMES)),
        *(path for path in FROZEN_PATHS if not path.startswith("src/")),
    ],
)
def test_mutations_may_not_touch_configuration_or_gates(path: str) -> None:
    request = TicketCheckRequest(
        "a" * 40, CHECK, CHECK, mutations=(TicketMutation(path, "a", "b"),)
    )
    with pytest.raises(TicketCheckError, match="frozen path"):
        validate_request(request)


@pytest.mark.parametrize("name", sorted(FROZEN_NAMES))
def test_test_patch_may_not_add_a_frozen_name(name: str) -> None:
    patch = new_file(f"tests/sub/{name}", "x = 1")
    with pytest.raises(TicketCheckError, match="frozen path"):
        validate_request(TicketCheckRequest("a" * 40, CHECK, NEW, test_patch=patch))


@pytest.mark.parametrize(
    ("old", "problem"),
    [
        ("min(x, 0)", "does not occur"),
        ("int", "more than once"),
        # The two matches share their middle "a".
        ("aba", "more than once"),
    ],
)
def test_mutation_text_must_occur_exactly_once(
    repo: tuple[Path, str], old: str, problem: str
) -> None:
    (repo[0] / "src/calc.py").write_text(CALC + "# ababa\n")
    git(repo[0], "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qam", "next")
    backend = ScriptedBackend()
    result = scripted(
        repo,
        backend,
        base_sha=git(repo[0], "rev-parse", "HEAD"),
        proof=CHECK,
        mutations=(TicketMutation("src/calc.py", old, "z"),),
    )
    assert result.status is TicketCheckStatus.INVALID_REQUEST
    assert problem in result.reason
    assert not backend.requests


def test_example_tickets_build_valid_requests() -> None:
    path = ROOT / "tests/fixtures/work_tickets/swarmlab-v1.yaml"
    tickets = [decode_ticket(raw) for _, raw in load_ticket_payloads(path)]
    assert [ticket.id for ticket in tickets] == [f"T{n:02}" for n in range(1, 11)]
    for ticket in tickets:
        for new in (False, True):
            request = request_for_ticket(ticket, check_target_is_new=new)
            assert request.mutations == ticket.proof.mutations
            check, proof = validate_request(request)
            assert ("pytest", *check.targets) == ticket.check
            assert proof is not None
            assert ("pytest", *proof.targets) == (ticket.proof.command or ticket.check)


class ForgedLocalBackend(ScriptedBackend):
    sandbox_kind = SandboxKind.LOCAL_PROCESS


def test_only_firecracker_may_claim_security_acceptance(repo: tuple[Path, str]) -> None:
    result = scripted(repo, ForgedLocalBackend(PASS, PASS, PASS))
    assert result.status is TicketCheckStatus.INFRA_ERROR
    assert not result.security_acceptance


class DowngradingBackend(ScriptedBackend):
    """Runs once under Firecracker, then falls back to a local process."""

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        output = super().run(request)
        if len(self.requests) == 1:
            return output
        return replace(output, sandbox_kind=SandboxKind.LOCAL_PROCESS, security_acceptance=False)


@pytest.mark.parametrize(
    "backend", [DowngradingBackend(PASS, PASS), ScriptedBackend(PASS, "raise")]
)
def test_a_later_sandbox_error_withdraws_security_acceptance(
    repo: tuple[Path, str], backend: ScriptedBackend
) -> None:
    result = scripted(repo, backend)
    assert result.status is TicketCheckStatus.INFRA_ERROR
    assert len(backend.requests) == 2
    assert [run.exit_code for run in result.runs] == [0]
    assert result.security_acceptance is False


def test_no_security_acceptance_without_an_executed_run(repo: tuple[Path, str]) -> None:
    backend = ScriptedBackend()
    result = scripted(repo, backend, check=NEW)
    assert result.status is TicketCheckStatus.CHECK_FAILED
    assert result.runs and not backend.requests
    assert not result.security_acceptance


def test_verdict_digest_binds_every_input(repo: tuple[Path, str]) -> None:
    base: dict[str, Any] = {"proof": NEW, "test_patch": CATCHES, "mutations": (MUTATION,)}
    variants: list[dict[str, Any]] = [
        base,
        base | {"test_patch": MISSES},
        base | {"mutations": (EQUIVALENT,)},
    ]
    results = [scripted(repo, ScriptedBackend(*[PASS] * 6, *[FAIL] * 3), **v) for v in variants]
    assert all(result.ok for result in results)
    assert [r.exit_code for r in results[0].runs] == [r.exit_code for r in results[1].runs]
    assert len({result.verdict_digest for result in results}) == 3
    # Refused before any run, so only the request digest can tell them apart.
    refused = [
        scripted(repo, ScriptedBackend(), command_timeout_seconds=0, **v)
        for v in ({}, {"proof": NEW}, {"check": NEW}, {"check_target_is_new": True})
    ]
    assert len({result.verdict_digest for result in refused}) == 4
    timeouts: list[dict[str, Any]] = [
        {"command_timeout_seconds": 0},
        {"command_timeout_seconds": -1},
        {"total_timeout_seconds": 0},
        {"total_timeout_seconds": -1},
        {"command_timeout_seconds": 60, "total_timeout_seconds": 600},
        {"command_timeout_seconds": 120, "total_timeout_seconds": 600},
        {"command_timeout_seconds": 60, "total_timeout_seconds": 601},
    ]
    timed = [scripted(repo, ScriptedBackend(PASS, PASS, PASS), **v) for v in timeouts]
    assert [result.ok for result in timed] == [False] * 4 + [True] * 3
    assert len({result.verdict_digest for result in timed}) == len(timeouts)
    spelled = scripted(repo, ScriptedBackend(PASS, PASS, PASS), check=("pytest", "-q", CHECK[1]))
    assert verdicts_identical([spelled, scripted(repo, ScriptedBackend(PASS, PASS, PASS))])


def test_unknown_commit_is_not_a_ticket_verdict(repo: tuple[Path, str]) -> None:
    assert scripted(repo, ScriptedBackend(), base_sha="0" * 40).disposition is Disposition.RETRY


def test_patch_that_does_not_apply(repo: tuple[Path, str]) -> None:
    patch = SOURCE_PATCH.replace("src/calc.py", "tests/test_calc.py")
    backend = ScriptedBackend(PASS, PASS, PASS)
    result = scripted(repo, backend, proof=CHECK, test_patch=patch)
    assert result.status is TicketCheckStatus.INVALID_REQUEST
    assert result.reason == "patch does not apply to base"


# Proof phase, with real pytest


@pytest.mark.slow
def test_real_check_and_repeatable_verdict(repo: tuple[Path, str]) -> None:
    results = [local(repo) for _ in range(2)]
    assert results[0].ok, results[0]
    assert verdicts_identical(results)
    # A host process never earns sandbox trust.
    assert not results[0].security_acceptance


@pytest.mark.slow
def test_bugfix_proof_must_fail_on_base(repo: tuple[Path, str]) -> None:
    caught = local(repo, proof=NEW, test_patch=FAILS_ON_BASE)
    assert caught.ok, caught
    assert [r.outcome for r in caught.runs[3:]] == [RunOutcome.FAILED] * 3
    passing = local(repo, proof=NEW, test_patch=CATCHES)
    assert passing.status is TicketCheckStatus.PROOF_NOT_FAILING


@pytest.mark.slow
def test_new_test_must_catch_the_mutation(repo: tuple[Path, str]) -> None:
    changes: dict[str, Any] = {
        "check": NEW,
        "check_target_is_new": True,
        "proof": NEW,
        "mutations": (MUTATION,),
    }
    caught = local(repo, test_patch=CATCHES, **changes)
    assert caught.ok, caught
    phases = [run.phase for run in caught.runs]
    assert phases == [CheckPhase.CHECK] + [CheckPhase.CONTROL] * 3 + [CheckPhase.MUTATION] * 3
    survived = local(repo, test_patch=MISSES, **changes)
    assert survived.status is TicketCheckStatus.MUTATION_SURVIVED
    assert survived.disposition is Disposition.REJECT


@pytest.mark.slow
@pytest.mark.parametrize("survivor", [0, 1])
def test_a_caught_mutation_does_not_hide_a_survivor(repo: tuple[Path, str], survivor: int) -> None:
    mutations = [MUTATION]
    mutations.insert(survivor, EQUIVALENT)
    result = local(repo, proof=NEW, test_patch=CATCHES, mutations=tuple(mutations))
    assert result.status is TicketCheckStatus.MUTATION_SURVIVED
    assert result.reason == f"mutation {survivor} run passed, it must fail"
    assert result.runs[-1].mutation == survivor


@pytest.mark.slow
@pytest.mark.parametrize(
    ("line", "ending", "expected"),
    [
        ("1 passed", "pytest.skip('x')", RunOutcome.VACUOUS),
        ("1 passed in 0.01s", "pytest.skip('x')", RunOutcome.VACUOUS),
        ("1 failed", "raise RuntimeError('x')", RunOutcome.ERROR),
        ("1 failed in 0.01s", "raise RuntimeError('x')", RunOutcome.ERROR),
    ],
)
def test_real_pytest_ignores_forged_summaries(
    tmp_path: Path, line: str, ending: str, expected: RunOutcome
) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_forged.py").write_text(
        "import sys\n\nimport pytest\n\n\n"
        "@pytest.fixture\ndef forged(capfd: pytest.CaptureFixture[str]) -> None:\n"
        "    with capfd.disabled():\n"
        f"        sys.__stdout__.write('\\n{line}\\n')\n"
        "        sys.__stdout__.flush()\n"
        f"    {ending}\n\n\n"
        "def test_x(forged: None) -> None:\n    pass\n"
    )
    command = parse_check_command(("pytest", "tests/test_forged.py"))
    backend = LocalProcessBackend("unit test of trusted fixtures")
    output = backend.run(ExecutionRequest(tmp_path, command.argv(sys.executable), 60, {}))
    assert f"\n{line}\n" in output.stdout
    assert classify(command, output) is expected


@pytest.mark.slow
def test_collection_error_is_not_a_proof(repo: tuple[Path, str]) -> None:
    result = local(repo, proof=NEW, test_patch=BROKEN_IMPORT)
    assert result.status is TicketCheckStatus.PROOF_INVALID


@pytest.mark.slow
def test_missing_node_id_is_pending(repo: tuple[Path, str]) -> None:
    proof = ("pytest", "tests/test_calc.py::test_absent")
    result = local(repo, proof=proof)
    assert result.status is TicketCheckStatus.PROOF_PENDING
    assert result.disposition is Disposition.HOLD


def test_missing_file_is_pending_without_running(repo: tuple[Path, str]) -> None:
    backend = ScriptedBackend(PASS, PASS, PASS)
    result = scripted(repo, backend, proof=NEW)
    assert result.status is TicketCheckStatus.PROOF_PENDING
    assert len(backend.requests) == 3
    assert result.runs[-1].exit_code is None


def test_control_must_pass_and_new_target_must_be_new(repo: tuple[Path, str]) -> None:
    backend = ScriptedBackend(PASS, PASS, PASS, FAIL, FAIL, FAIL)
    result = scripted(repo, backend, proof=CHECK, mutations=(MUTATION,))
    assert result.status is TicketCheckStatus.PROOF_INVALID
    backend = ScriptedBackend(PASS, PASS, PASS)
    result = scripted(repo, backend, proof=CHECK, check_target_is_new=True)
    assert result.status is TicketCheckStatus.INVALID_REQUEST


def test_new_check_must_exist_and_run_the_proof(repo: tuple[Path, str]) -> None:
    changes: dict[str, Any] = {
        "proof": NEW,
        "test_patch": FAILS_ON_BASE,
        "check_target_is_new": True,
    }
    # Unrelated to the proof: refused before anything runs.
    backend = ScriptedBackend()
    result = scripted(repo, backend, check=("pytest", "tests/test_absent.py"), **changes)
    assert result.status is TicketCheckStatus.INVALID_REQUEST
    assert "does not run proof target" in result.reason
    # Runs the proof, but names a file that the patch never creates.
    both = (*NEW, "tests/test_absent.py")
    result = scripted(repo, ScriptedBackend(FAIL, FAIL, FAIL), check=both, **changes)
    assert result.status is TicketCheckStatus.PROOF_INVALID
    assert result.runs[-1].phase is CheckPhase.NEW_CHECK
    # Runs the proof node and reaches the same outcome.
    proof = ("pytest", f"{NEW[1]}::test_cap")
    backend = ScriptedBackend(*[FAIL] * 6)
    result = scripted(repo, backend, check=NEW, **(changes | {"proof": proof}))
    assert result.ok, result
    assert [run.phase for run in result.runs[-3:]] == [CheckPhase.NEW_CHECK] * 3
    # Without the patch there is nothing to admit yet.
    result = scripted(repo, ScriptedBackend(), check=NEW, **(changes | {"test_patch": None}))
    assert result.status is TicketCheckStatus.PROOF_PENDING


# Guest image recipe

BUILDER = run_path(str(ROOT / "scripts" / "build_swarmlab_ticket_rootfs.py"))
check_recipe = cast(Callable[[Path], list[str]], BUILDER["check_recipe"])
input_digests = cast(Callable[[Path], dict[str, str]], BUILDER["input_digests"])
recipe_key = cast(Callable[[dict[str, str]], str], BUILDER["recipe_key"])
manifest = cast(Callable[[Path, Path, Path], dict[str, Any]], BUILDER["manifest"])
stage_context = cast(Callable[[Path, Path], None], BUILDER["stage_context"])


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    for name in cast(tuple[str, ...], BUILDER["INPUTS"]):
        dest = tmp_path / "recipe" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    return tmp_path / "recipe"


def test_recipe_is_pinned_and_covers_every_file() -> None:
    assert check_recipe(ROOT) == []
    named = {
        Path(n).name for n in cast(tuple[str, ...], BUILDER["INPUTS"]) if "ticket_rootfs/" in n
    }
    assert named == {p.name for p in RECIPE.iterdir() if p.is_file()}


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("trixie-slim@sha256:", "trixie-slim@sha512:", "not pinned by digest"),
        ("ADD --checksum=sha256:", "ADD --link=", "without a sha256 checksum"),
        ("npm ci", "npm install", "use npm ci"),
        ("--locked", "", "without --locked"),
        ("--require-hashes", "", "without --require-hashes"),
        (
            "http://snapshot.debian.org/archive/debian/20261218T000000Z",
            "http://deb.debian.org/debian",
            "dated snapshot",
        ),
        ("WORKDIR /opt", "add https://example.com/x /x\nWORKDIR /opt", "without a sha256"),
        ("WORKDIR /opt", "  ADD https://example.com/x /x\nWORKDIR /opt", "without a sha256"),
        (
            "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261218T000000Z",
            "deb http://deb.debian.org/debian",
            "dated snapshot",
        ),
        ("FROM scratch", "from --platform=linux/amd64 alpine", "not pinned by digest"),
    ],
)
def test_unpinned_recipe_is_refused(recipe: Path, old: str, new: str, problem: str) -> None:
    dockerfile = recipe / "scripts/ticket_rootfs/Dockerfile"
    text = dockerfile.read_text()
    assert old in text
    dockerfile.write_text(text.replace(old, new))
    assert any(problem in found for found in check_recipe(recipe))


@pytest.mark.parametrize("mode", [0o600, 0o664, 0o755])
def test_context_modes_do_not_depend_on_the_host(recipe: Path, tmp_path: Path, mode: int) -> None:
    for path in recipe.rglob("*"):
        if path.is_file():
            path.chmod(mode)
    context = tmp_path / "context"
    context.mkdir()
    previous = os.umask(0o077)
    try:
        stage_context(recipe, context)
    finally:
        os.umask(previous)
    assert {path.stat().st_mode & 0o777 for path in context.iterdir()} == {0o644}
    assert len(list(context.iterdir())) == len(cast(tuple[str, ...], BUILDER["INPUTS"]))


def test_shadow_dates_are_pinned(tmp_path: Path) -> None:
    text = (RECIPE / "Dockerfile").read_text()
    line = next(line for line in text.splitlines() if line.endswith(" /etc/shadow"))
    shadow = tmp_path / "shadow"
    shadow.write_text("root:*:20440:0:99999:7:::\nagent:!:20444:0:99999:7:::\n")
    command = line.removeprefix("RUN ").replace("/etc/shadow", str(shadow))
    env = {"PATH": os.defpath, "SOURCE_DATE_EPOCH": "1797552000"}
    subprocess.run(["sh", "-c", command], env=env, check=True, timeout=10)
    assert shadow.read_text() == "root:*:20805:0:99999:7:::\nagent:!:20805:0:99999:7:::\n"


def test_missing_input_is_reported(recipe: Path) -> None:
    (recipe / "uv.lock").unlink()
    assert check_recipe(recipe) == ["missing input: uv.lock"]


def test_manifest_is_deterministic_and_keyed_by_the_lockfile(recipe: Path, tmp_path: Path) -> None:
    image, packages = tmp_path / "rootfs.ext4", tmp_path / "debian-packages.txt"
    image.write_bytes(b"image")
    packages.write_text("git 1\n")
    first = manifest(recipe, image, packages)
    assert json.dumps(first) == json.dumps(manifest(recipe, image, packages))
    assert first["artifacts"]["rootfs.ext4"]["size_bytes"] == 5
    assert first["recipe_key"] == recipe_key(input_digests(ROOT))
    with (recipe / "uv.lock").open("a") as lock:
        lock.write("\n")
    assert manifest(recipe, image, packages)["recipe_key"] != first["recipe_key"]


def test_guest_init_syntax_and_contract() -> None:
    init = RECIPE / "swarm-guest-init"
    subprocess.run(["bash", "-n", str(init)], check=True, timeout=10)
    text = init.read_text()
    assert "ip link set lo up" in text
    assert "--no-new-privs" in text
    env = dict(line.split("=", 1) for line in (RECIPE / "guest.env").read_text().splitlines())
    assert env["UV_OFFLINE"] == "1"
    assert env["PYRIGHT_PYTHON_IGNORE_WARNINGS"] == "1"
    assert GUEST_PYTHON.startswith(env["VIRTUAL_ENV"] + "/")


def test_guest_agent_replies(tmp_path: Path) -> None:
    agent = run_path(str(RECIPE / "swarm_vsock_agent.py"))
    run = cast(Callable[..., dict[str, Any]], agent["run_command"])
    handle = cast(Callable[[bytes, dict[str, str]], object], agent["handle"])
    env = {"PATH": "/usr/bin:/bin"}
    done = run("echo out; echo err >&2; exit 3", str(tmp_path), 10, env, ())
    assert (done["exit_code"], done["stdout"], done["stderr"]) == (3, "out\n", "err\n")
    assert run("sleep 30", str(tmp_path), 0.2, env, ())["exit_code"] == 124
    big = run("head -c 700000 /dev/zero | tr '\\0' a", str(tmp_path), 10, env, ())
    assert big["exit_code"] == 1 and big["stderr"].endswith(f"\n{TRUNCATION_MARKER}\n")
    for raw in (b"{}", b"[]\n", b'{"cmd": 1}\n', b"x" * 65537 + b"\n"):
        with pytest.raises(ValueError):
            handle(raw, env)
    respond = cast(Callable[[bytes, dict[str, str]], dict[str, Any]], agent["respond"])
    assert respond(b"[" * 60000 + b"\n", env)["error"].startswith("RecursionError")


@pytest.mark.parametrize(
    "timeout", ["true", "NaN", "Infinity", "-Infinity", "0", "-1", "3601", "1" + "0" * 400, '"5"']
)
def test_guest_agent_refuses_bad_timeouts(timeout: str) -> None:
    agent = run_path(str(RECIPE / "swarm_vsock_agent.py"))
    handle = cast(Callable[[bytes, dict[str, str]], object], agent["handle"])
    with pytest.raises(ValueError, match="invalid timeout"):
        handle(f'{{"cmd": "true", "timeout": {timeout}}}\n'.encode(), {})


def test_guest_agent_reaps_the_dropped_user_after_a_timeout(tmp_path: Path) -> None:
    agent = run_path(str(RECIPE / "swarm_vsock_agent.py"))
    run = cast(Callable[..., dict[str, Any]], agent["run_command"])
    # A stand-in for setpriv that records commands, so no real process is signalled.
    log = tmp_path / "log"
    fake = tmp_path / "drop"
    fake.write_text(
        f'#!/bin/sh\necho "$*" >>{log}\ncase "$*" in *"kill -KILL -1"*) exit 0;; esac\nexec "$@"\n'
    )
    fake.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin"}
    assert run("true", str(tmp_path), 10, env, (str(fake),))["exit_code"] == 0
    assert log.read_text().splitlines() == ["bash -c true"]
    assert run("sleep 30", str(tmp_path), 0.5, env, (str(fake),))["exit_code"] == 124
    assert log.read_text().splitlines()[1:] == ["bash -c sleep 30", "bash -c kill -KILL -1"]


def test_formal_guest_timeout_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_FORMAL_GUEST", "1")
    agent = run_path(str(RECIPE / "swarm_vsock_agent.py"))
    assert agent["MAX_TIMEOUT"] == 18000
    handle = cast(Callable[[bytes, dict[str, str]], object], agent["handle"])
    with pytest.raises(ValueError, match="invalid timeout"):
        handle(b'{"cmd":"true","timeout":18001}\n', {})
