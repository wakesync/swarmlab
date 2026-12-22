"""Ticket check allowlist, base-check preflight and guest image recipe."""

from __future__ import annotations

import json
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
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest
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
    run_base_check,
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


MUTATION = """\
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,2 +1,2 @@
 def clamp(x: int) -> int:
-    return max(x, 0)
+    return x
"""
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
        ("pytest", "tests/test_a.py::test_b[$(id)]"),
        ("pytest", "tests/test_a.py::test_b[`id`]"),
        ("pytest", "tests/test_a.py\n"),
        ("pytest", "tests/test_a.py::test_b\nid"),
        ("ruff", "check", "--fix"),
        ("ruff", "check", "--config=x"),
        ("ruff", "format", "src"),
        ("ruff", "clean"),
        ("ruff", "check", "src/.."),
        ("ruff", "check", "docs"),
        ("pyright", "-p", "x"),
        ("pyright", "--pythonpath", "/bin/sh"),
        ("scripts/arch_lint.py", "x"),
        ("scripts/gate.py", "all"),
    ],
)
def test_rejects_everything_else(command: tuple[str, ...]) -> None:
    with pytest.raises(TicketCheckError):
        parse_check_command(command)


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
        {"check": NEW, "check_target_is_new": True},
        {"proof": NEW, "test_patch": MUTATION},
        {"proof": NEW, "mutation_patch": CATCHES},
        {"proof": NEW, "test_patch": new_file("tests/conftest.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("tests/sub/conftest.py", "x = 1")},
        {"proof": NEW, "test_patch": new_file("tests/pytest.ini", "[pytest]")},
        {"proof": NEW, "test_patch": new_file("tests/../src/x.py", "x = 1")},
        {"proof": NEW, "mutation_patch": new_file("scripts/arch_lint.py", "x = 1")},
        {"proof": NEW, "mutation_patch": "not a diff"},
    ],
)
def test_invalid_requests_never_execute(repo: tuple[Path, str], changes: dict[str, Any]) -> None:
    backend = ScriptedBackend()
    result = scripted(repo, backend, **changes)
    assert result.status is TicketCheckStatus.INVALID_REQUEST
    assert not backend.requests and not result.security_acceptance


def test_unknown_commit_is_not_a_ticket_verdict(repo: tuple[Path, str]) -> None:
    assert scripted(repo, ScriptedBackend(), base_sha="0" * 40).disposition is Disposition.RETRY


def test_patch_that_does_not_apply(repo: tuple[Path, str]) -> None:
    patch = MUTATION.replace("max(x, 0)", "min(x, 0)")
    backend = ScriptedBackend(PASS, PASS, PASS, PASS, PASS, PASS)
    result = scripted(repo, backend, proof=CHECK, mutation_patch=patch)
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
        "mutation_patch": MUTATION,
    }
    caught = local(repo, test_patch=CATCHES, **changes)
    assert caught.ok, caught
    phases = [run.phase for run in caught.runs]
    assert phases == [CheckPhase.CHECK] + [CheckPhase.CONTROL] * 3 + [CheckPhase.MUTATION] * 3
    survived = local(repo, test_patch=MISSES, **changes)
    assert survived.status is TicketCheckStatus.MUTATION_SURVIVED
    assert survived.disposition is Disposition.REJECT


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
    result = scripted(repo, backend, proof=CHECK, mutation_patch=MUTATION)
    assert result.status is TicketCheckStatus.PROOF_INVALID
    backend = ScriptedBackend(PASS, PASS, PASS)
    result = scripted(repo, backend, proof=CHECK, check_target_is_new=True)
    assert result.status is TicketCheckStatus.INVALID_REQUEST


# Guest image recipe

BUILDER = run_path(str(ROOT / "scripts" / "build_swarmlab_ticket_rootfs.py"))
check_recipe = cast(Callable[[Path], list[str]], BUILDER["check_recipe"])
input_digests = cast(Callable[[Path], dict[str, str]], BUILDER["input_digests"])
recipe_key = cast(Callable[[dict[str, str]], str], BUILDER["recipe_key"])
manifest = cast(Callable[[Path, Path, Path], dict[str, Any]], BUILDER["manifest"])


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
    ],
)
def test_unpinned_recipe_is_refused(recipe: Path, old: str, new: str, problem: str) -> None:
    dockerfile = recipe / "scripts/ticket_rootfs/Dockerfile"
    text = dockerfile.read_text()
    assert old in text
    dockerfile.write_text(text.replace(old, new))
    assert any(problem in found for found in check_recipe(recipe))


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
    assert big["exit_code"] == 1 and "truncated" in big["stderr"]
    for raw in (b"{}", b"[]\n", b'{"cmd": 1}\n', b"x" * 65537 + b"\n"):
        with pytest.raises(ValueError):
            handle(raw, env)
