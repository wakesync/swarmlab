"""Allowlisted ticket checks and proof that they mean something on the base commit.

A ticket names a ``check`` that shows its goal is met and a ``proof`` that the check can
fail. This module runs both against a fresh copy of the base commit for every run, on
whichever ``ExecutionBackend`` the caller supplies, and returns one structured verdict.
It never runs a shell and never accepts a free-form flag.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import (
    FROZEN_PATHS,
    ProofRule,
    TicketMutation,
    WorkTicket,
    covers_pytest_target,
    is_frozen_name,
    is_frozen_path,
    is_pytest_target,
    is_repository_path,
)
from swarmlab.sandbox import _bounded as bounds

from .patch_guard import inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest

GUEST_PYTHON = "/opt/swarmlab-venv/bin/python"
# Same value as PATH in scripts/ticket_rootfs/guest.env.
GUEST_PATH = "/opt/swarmlab-venv/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
ARCH_LINT = "scripts/arch_lint.py"
REPEATS = 3
MAX_TARGETS = 64
MAX_TARGET_CHARS = 4096
MAX_TREE_BYTES = 256 * 1024 * 1024
MAX_COMMAND_SECONDS = 900
MAX_TOTAL_SECONDS = 3600
# A test patch may add tests and a mutation may break code, never the reverse. Neither
# may touch the configuration or gates that decide what a pass means.
_TEST_PATHS = ("tests",)
_MUTATION_PATHS = ("src/", "scripts/")

_MISSING_TARGET = re.compile(r"(?m)^ERROR: (?:not found|file or directory not found): ")
# "1 failed, 2 passed in 0.12s", optionally framed with "=== ... ===" under pytest -v,
# with " (0:01:05)" appended from one minute on.
_COUNT = r"[0-9]{1,9} [a-z]+(?: [a-z]+)*"
_SUMMARY = re.compile(
    rf"(?:(?P<bar>=+) )?(?P<counts>{_COUNT}(?:, {_COUNT})*) in "
    r"[0-9]+(?:\.[0-9]+)?s(?: \([0-9a-z:, ]+\))?(?(bar) =+)"
)
_NODE_LINE_RE = re.compile(
    r"^(?P<node>[A-Za-z0-9_+./@-]+\.py::.+?)\s+"
    r"(?P<status>PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)(?:\s|$)"
)
_SECTION_STOP_RE = re.compile(r"^=+ (?:FAILURES|ERRORS|short test summary info|warnings summary)\b")
_HUNK_HEADER_RE = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@(?: .*)?")


class TicketCheckError(ValueError):
    """A command, patch or limit that the allowlist refuses."""


class CheckTool(StrEnum):
    PYTEST = "pytest"
    RUFF_CHECK = "ruff-check"
    RUFF_FORMAT = "ruff-format"
    PYRIGHT = "pyright"
    ARCH_LINT = "arch-lint"


@dataclass(frozen=True)
class CheckCommand:
    """One allowlisted tool and its targets. Construction validates every target."""

    tool: CheckTool
    targets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.targets) > MAX_TARGETS or len(set(self.targets)) != len(self.targets):
            raise TicketCheckError("too many or duplicate targets")
        if self.tool is CheckTool.ARCH_LINT:
            if self.targets:
                raise TicketCheckError("arch_lint takes no arguments")
            return
        if self.tool is CheckTool.PYTEST and not self.targets:
            raise TicketCheckError("pytest needs named test files or node IDs")
        for target in self.targets:
            if len(target) > MAX_TARGET_CHARS:
                raise TicketCheckError("target too long")
            if self.tool is CheckTool.PYTEST:
                allowed = is_pytest_target(target)
            else:
                allowed = target == "." or is_repository_path(target)
            if not allowed:
                raise TicketCheckError(f"target not allowed: {target!r}")

    @property
    def paths(self) -> tuple[str, ...]:
        if self.tool is CheckTool.ARCH_LINT:
            return (ARCH_LINT,)
        return tuple(target.split("::", 1)[0] for target in self.targets)

    def argv(
        self, python: str = GUEST_PYTHON, *, seed: int = 0, verbose: bool = False
    ) -> tuple[str, ...]:
        """Exact argument list. All flags come from here, never from the ticket."""
        base = (python, "-B")
        match self.tool:
            case CheckTool.PYTEST:
                verbosity = ("-v", "-o", "console_output_style=classic") if verbose else ("-q",)
                return (
                    *base,
                    "-m",
                    "pytest",
                    # Replace repo addopts so the summary line is always printed.
                    "-o",
                    "addopts=",
                    "-o",
                    "pythonpath=src",
                    *verbosity,
                    "-p",
                    "no:cacheprovider",
                    f"--hypothesis-seed={seed}",
                    *self.targets,
                )
            case CheckTool.RUFF_CHECK:
                return (*base, "-m", "ruff", "check", "--no-cache", *(self.targets or (".",)))
            case CheckTool.RUFF_FORMAT:
                paths = self.targets or (".",)
                return (*base, "-m", "ruff", "format", "--check", "--no-cache", *paths)
            case CheckTool.PYRIGHT:
                return (*base, "-m", "pyright", "--pythonpath", python, *self.targets)
            case CheckTool.ARCH_LINT:
                return (*base, ARCH_LINT)


def parse_check_command(command: Sequence[str]) -> CheckCommand:
    """Accept only these argument lists; everything else raises ``TicketCheckError``.

    ``pytest [-q] TEST...``, ``ruff check [PATH...]``, ``ruff format --check [PATH...]``,
    ``pyright [PATH...]`` and ``scripts/arch_lint.py``. The Python tools may be written
    as ``python [-B] -m TOOL`` and the script as ``python [-B] scripts/arch_lint.py``.
    """
    if isinstance(command, str):
        raise TicketCheckError("command must be an argument list, not a string")
    args = tuple(command)
    if args[:1] in (("python",), ("python3",)):
        args = args[1:]
        if args[:1] == ("-B",):
            args = args[1:]
        if args[:1] == ("-m",):
            args = args[1:]
            if args[:1] not in (("pytest",), ("ruff",), ("pyright",)):
                raise TicketCheckError("module not allowed")
        elif args != (ARCH_LINT,):
            raise TicketCheckError("python may only run an allowlisted tool")
    match args:
        case ("pytest", "-q", *targets) | ("pytest", *targets):
            return CheckCommand(CheckTool.PYTEST, tuple(targets))
        case ("ruff", "check", *targets):
            return CheckCommand(CheckTool.RUFF_CHECK, tuple(targets))
        case ("ruff", "format", "--check", *targets):
            return CheckCommand(CheckTool.RUFF_FORMAT, tuple(targets))
        case ("pyright", *targets):
            return CheckCommand(CheckTool.PYRIGHT, tuple(targets))
        case (script, *rest) if script == ARCH_LINT:
            return CheckCommand(CheckTool.ARCH_LINT, tuple(rest))
        case _:
            raise TicketCheckError("command not on the allowlist")


class RunOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    # Exit 0 without a single passing test, for example when all were skipped.
    VACUOUS = "vacuous"
    TARGET_MISSING = "target_missing"
    TIMED_OUT = "timed_out"
    # The tool itself broke: collection error, bad config, crash.
    ERROR = "error"


def _pytest_counts(stdout: str) -> dict[str, int]:
    """Counts from pytest's summary, which is the last line it prints.

    Only that line counts, because a test can write a fake summary earlier.
    """
    match = _SUMMARY.fullmatch(stdout.rstrip().rsplit("\n", 1)[-1])
    if match is None:
        return {}
    pairs = (part.split(" ", 1) for part in match["counts"].split(", "))
    return {name: int(count) for count, name in pairs}


def classify(command: CheckCommand, output: ExecutionOutput) -> RunOutcome:
    """Separate a real failing check from a tool that never got to check anything."""
    if output.timed_out:
        return RunOutcome.TIMED_OUT
    if output.is_truncated:
        # Backends turn truncated output into exit 1, which says nothing about the check.
        return RunOutcome.ERROR
    code = output.returncode
    if command.tool is CheckTool.PYTEST:
        counts = _pytest_counts(output.stdout)
        if code == 0:
            if any(counts.get(name) for name in ("failed", "error", "errors")):
                return RunOutcome.ERROR
            return RunOutcome.PASSED if counts.get("passed") else RunOutcome.VACUOUS
        if code == 4 and _MISSING_TARGET.search(output.stderr):
            return RunOutcome.TARGET_MISSING
        return RunOutcome.FAILED if code == 1 and counts.get("failed") else RunOutcome.ERROR
    if code == 0:
        return RunOutcome.PASSED
    # Findings go to stdout. A traceback or missing module also exits 1, on stderr only.
    return RunOutcome.FAILED if code == 1 and output.stdout.strip() else RunOutcome.ERROR


class CheckPhase(StrEnum):
    CHECK = "check"
    # The check again once ``test_patch`` has created its target.
    NEW_CHECK = "new_check"
    PROOF = "proof"
    # The proof on unmutated code. It must pass or a caught mutation means nothing.
    CONTROL = "control"
    MUTATION = "mutation"
    PATCH_CHECK = "patch_check"
    PATCH_PROOF = "patch_proof"
    BASE_TESTS_ON_PATCH = "base_tests_on_patch"
    EXTRA_CHECK = "extra_check"


class TicketCheckStatus(StrEnum):
    OK = "ok"
    FLAKY = "flaky"
    CHECK_FAILED = "check_failed"
    PROOF_NOT_FAILING = "proof_not_failing"
    MUTATION_SURVIVED = "mutation_survived"
    # The proof's test does not exist yet. Run again with ``test_patch``.
    PROOF_PENDING = "proof_pending"
    PROOF_INVALID = "proof_invalid"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    INVALID_REQUEST = "invalid_request"
    INFRA_ERROR = "infra_error"


class Disposition(StrEnum):
    ADMIT = "admit"
    HOLD = "hold"
    REJECT = "reject"
    RETRY = "retry"


@dataclass(frozen=True)
class TicketCheckRequest:
    base_sha: str
    check: tuple[str, ...]
    # Must fail on base, or with ``mutations`` must pass on base and fail under each one.
    proof: tuple[str, ...] | None = None
    # Adds the new tests. The first check runs always see untouched base.
    test_patch: str | None = None
    # Applied one at a time, so a caught mutation cannot hide a surviving one.
    mutations: tuple[TicketMutation, ...] = ()
    # Set when the ticket creates the check's test, so it cannot pass on base yet. The
    # check must then run every proof target, and is run again with ``test_patch``.
    check_target_is_new: bool = False
    command_timeout_seconds: int = 180
    total_timeout_seconds: int = 1200


def request_for_ticket(
    ticket: WorkTicket, *, test_patch: str | None = None, check_target_is_new: bool = False
) -> TicketCheckRequest:
    """Build the base check for a ticket that already passed ``lint_tickets``.

    Claims and speedups are not checked here. A refactor's proof tests must pass on base,
    and the linter makes the check cover them, so the check alone is enough.
    """
    proof: tuple[str, ...] | None = None
    match ticket.proof.rule:
        case ProofRule.FAILS_ON_BASE | ProofRule.SAME_TESTS_FASTER:
            proof = ticket.proof.command
        case ProofRule.CATCHES_MUTATIONS:
            # The new tests are what the check runs.
            proof = ticket.check
        case ProofRule.CLAIMS_MATCH_CODE | ProofRule.BEHAVIOR_UNCHANGED:
            pass
    return TicketCheckRequest(
        base_sha=ticket.base_sha,
        check=ticket.check,
        proof=proof,
        test_patch=test_patch,
        mutations=ticket.proof.mutations,
        check_target_is_new=check_target_is_new,
    )


@dataclass(frozen=True)
class CheckRun:
    phase: CheckPhase
    index: int
    argv: tuple[str, ...]
    outcome: RunOutcome
    # None when a target file was absent, so nothing was executed.
    exit_code: int | None
    duration_seconds: float
    stdout_sha256: str
    stderr_sha256: str
    environment_digest: str | None
    # Position in ``TicketCheckRequest.mutations`` for mutation runs.
    mutation: int | None = None


@dataclass(frozen=True)
class TicketCheckResult:
    status: TicketCheckStatus
    reason: str
    base_sha: str
    runs: tuple[CheckRun, ...]
    sandbox_kind: SandboxKind
    security_acceptance: bool
    # Digest of the exact check and proof commands and ``check_target_is_new``.
    request_sha256: str
    test_patch_sha256: str | None
    mutations_sha256: str | None

    @property
    def ok(self) -> bool:
        return self.status is TicketCheckStatus.OK

    @property
    def disposition(self) -> Disposition:
        match self.status:
            case TicketCheckStatus.OK:
                return Disposition.ADMIT
            case TicketCheckStatus.FLAKY | TicketCheckStatus.PROOF_PENDING:
                return Disposition.HOLD
            case TicketCheckStatus.INFRA_ERROR:
                return Disposition.RETRY
            case _:
                return Disposition.REJECT

    @property
    def verdict_digest(self) -> str:
        """Digest of the inputs, the decision and its evidence, without timing.

        Output and environment digests are left out too: pytest prints elapsed time, and
        some backends include a per-VM ID in the environment digest.
        """
        payload = [
            "swarmlab.ticket-check/v1",
            self.status,
            self.reason,
            self.base_sha,
            self.request_sha256,
            self.test_patch_sha256,
            self.mutations_sha256,
            self.sandbox_kind,
            self.security_acceptance,
            [[r.phase, r.mutation, r.index, r.argv, r.outcome, r.exit_code] for r in self.runs],
        ]
        return _json_sha(payload)


def verdicts_identical(results: Sequence[TicketCheckResult]) -> bool:
    """True when at least two results exist and all reached the same verdict."""
    return len(results) > 1 and len({result.verdict_digest for result in results}) == 1


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _json_sha(payload: object) -> str:
    return _sha(json.dumps(payload, separators=(",", ":")))


def _normalized(command: tuple[str, ...] | None) -> list[str] | None:
    """The exact argument list, so two spellings of one command have one digest."""
    if command is None:
        return None
    try:
        return list(parse_check_command(command).argv())
    except TicketCheckError:
        return ["refused", *command]


def _git(cwd: Path, *args: str, data: bytes | None = None) -> bytes:
    return bounds.run(
        ("git", *args),
        cwd=cwd,
        input=data,
        max_pipe_bytes=MAX_TREE_BYTES + bounds.MAX_ENTRIES * 128
        if args[:2] == ("cat-file", "--batch")
        else bounds.MAX_PIPE_BYTES,
        capture_output=True,
        check=True,
        timeout=60,
        env={
            "PATH": os.defpath,
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": str(cwd.parent),
        },
    ).stdout


@dataclass(frozen=True)
class _BaseFile:
    path: str
    mode: int
    data: bytes


def _load_base(repo: Path, base_sha: str) -> tuple[_BaseFile, ...]:
    """Read committed blobs directly: no filters, symlinks, submodules or local edits."""
    commit = _git(repo, "rev-parse", "--verify", base_sha + "^{commit}").strip()
    if commit != base_sha.encode():
        raise ValueError("base_sha is not a commit")
    entries: list[tuple[str, int, bytes]] = []
    total = 0
    for entry in _git(repo, "ls-tree", "-rlz", base_sha).split(b"\0", bounds.MAX_ENTRIES + 1)[:-1]:
        header, name = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        path = os.fsdecode(name)
        if (
            len(entries) >= bounds.MAX_ENTRIES
            or path.count("/") >= bounds.MAX_DEPTH
            or kind != b"blob"
            or mode not in (b"100644", b"100755")
            or any(part.casefold() in ("", ".", "..", ".git") for part in path.split("/"))
        ):
            raise ValueError("unsupported checkout entry")
        total += int(size)
        if total > MAX_TREE_BYTES:
            raise ValueError("base tree too large")
        entries.append((path, int(mode, 8) & 0o777, oid))
    raw = _git(repo, "cat-file", "--batch", data=b"".join(oid + b"\n" for _, _, oid in entries))
    files: list[_BaseFile] = []
    offset = 0
    for path, mode, oid in entries:
        end = raw.index(b"\n", offset)
        found, kind, size = raw[offset:end].split()
        if found != oid or kind != b"blob":
            raise ValueError("unexpected git object")
        start = end + 1
        offset = start + int(size) + 1
        files.append(_BaseFile(path, mode, raw[start : offset - 1]))
    return tuple(files)


def _mutate(files: tuple[_BaseFile, ...], mutation: TicketMutation) -> tuple[_BaseFile, ...]:
    """Return the base tree with one mutation. ``old`` must identify exactly one place."""
    target = next((file for file in files if file.path == mutation.path), None)
    if target is None:
        raise TicketCheckError(f"mutation target is not a file on base: {mutation.path!r}")
    old = mutation.old.encode()
    at = target.data.find(old)
    if at < 0:
        raise TicketCheckError(f"mutation text does not occur in {mutation.path!r}")
    # Searching from the next byte also finds a second match that overlaps the first.
    if target.data.find(old, at + 1) >= 0:
        raise TicketCheckError(f"mutation text occurs more than once in {mutation.path!r}")
    data = target.data[:at] + mutation.new.encode() + target.data[at + len(old) :]
    return tuple(replace(file, data=data) if file is target else file for file in files)


def _materialize(root: Path, files: tuple[_BaseFile, ...], patch: str | None) -> None:
    root.mkdir(mode=0o755)
    for file in files:
        dest = root / file.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        bounds.publish(dest, file.data, file.mode, root=root)
    if patch is not None:
        _git(root, "apply", "--whitespace=nowarn", "-", data=patch.encode())


class _Stop(Exception):
    """Ends the preflight early with a final status."""

    def __init__(self, status: TicketCheckStatus, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


class _Preflight:
    def __init__(
        self,
        request: TicketCheckRequest,
        files: tuple[_BaseFile, ...],
        backend: ExecutionBackend,
        python: str,
        clock: Callable[[], float],
    ) -> None:
        self.request = request
        self.files = files
        # Built first, so an ambiguous mutation is refused before anything runs.
        self.mutants = tuple(_mutate(files, mutation) for mutation in request.mutations)
        self.backend = backend
        self.python = python
        self.clock = clock
        self.deadline = clock() + request.total_timeout_seconds
        self.runs: list[CheckRun] = []
        self.accepted = (
            backend.security_acceptance
            and backend.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        )

    @property
    def security_acceptance(self) -> bool:
        """True only if the sandbox executed something and accepted every run."""
        return self.accepted and any(run.exit_code is not None for run in self.runs)

    def _run(
        self,
        phase: CheckPhase,
        index: int,
        command: CheckCommand,
        patch: str | None,
        mutation: int | None,
    ) -> RunOutcome:
        # Never shorten a run to fit: that would turn a slow host into a flaky verdict.
        if self.deadline - self.clock() < self.request.command_timeout_seconds:
            raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
        argv = command.argv(self.python, seed=index)
        # A fresh tree per run, so nothing one run writes can reach the next.
        with tempfile.TemporaryDirectory(prefix="ticket-check-") as temp:
            root = Path(temp) / "repo"
            try:
                files = self.files if mutation is None else self.mutants[mutation]
                _materialize(root, files, patch)
            except subprocess.CalledProcessError as exc:
                reason = "patch does not apply to base"
                raise _Stop(TicketCheckStatus.INVALID_REQUEST, reason) from exc
            if not all((root / path).exists() for path in command.paths):
                missing = RunOutcome.TARGET_MISSING
                empty = _sha("")
                self.runs.append(
                    CheckRun(phase, index, argv, missing, None, 0.0, empty, empty, None, mutation)
                )
                return missing
            # Withdrawn until this run is accepted, so any error below leaves it False.
            accepted, self.accepted = self.accepted, False
            output = self.backend.run(
                ExecutionRequest(
                    root,
                    argv,
                    self.request.command_timeout_seconds,
                    {"LC_ALL": "C.UTF-8", "TZ": "UTC"},
                )
            )
        if output.sandbox_kind is not self.backend.sandbox_kind:
            raise RuntimeError("backend reported a different sandbox")
        # Same rule as the Witness: only a Firecracker backend may claim acceptance.
        if output.security_acceptance and not (
            self.backend.security_acceptance
            and output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        ):
            raise RuntimeError("backend label mismatch")
        self.accepted = accepted and output.security_acceptance
        outcome = classify(command, output)
        self.runs.append(
            CheckRun(
                phase,
                index,
                argv,
                outcome,
                output.returncode,
                output.duration_seconds,
                _sha(output.stdout),
                _sha(output.stderr),
                output.environment_digest,
                mutation,
            )
        )
        return outcome

    def _repeat(
        self,
        phase: CheckPhase,
        command: CheckCommand,
        patch: str | None = None,
        mutation: int | None = None,
    ) -> RunOutcome:
        """The outcome all repeats agree on. Disagreement means flaky."""
        name = phase if mutation is None else f"{phase} {mutation}"
        first: RunOutcome | None = None
        for index in range(REPEATS):
            outcome = self._run(phase, index, command, patch, mutation)
            if first is not None and outcome is not first:
                reason = f"{name} runs disagree: {first}, then {outcome}"
                raise _Stop(TicketCheckStatus.FLAKY, reason)
            if outcome is RunOutcome.TIMED_OUT:
                raise _Stop(TicketCheckStatus.TIMED_OUT, f"{name} timed out")
            if outcome is RunOutcome.TARGET_MISSING:
                return outcome
            first = outcome
        assert first is not None
        return first

    def execute(self, check: CheckCommand, proof: CheckCommand | None) -> None:
        """Return normally only when every requirement holds."""
        request = self.request
        outcome = self._repeat(CheckPhase.CHECK, check)
        if request.check_target_is_new:
            if outcome is not RunOutcome.TARGET_MISSING:
                reason = "check target was declared new but exists on base"
                raise _Stop(TicketCheckStatus.INVALID_REQUEST, reason)
        elif outcome is not RunOutcome.PASSED:
            raise _Stop(TicketCheckStatus.CHECK_FAILED, f"check on base: {outcome}")
        if proof is None:
            return
        tests = request.test_patch
        if request.check_target_is_new and tests is None:
            raise _Stop(TicketCheckStatus.PROOF_PENDING, "check target does not exist on base")
        phase = CheckPhase.CONTROL if request.mutations else CheckPhase.PROOF
        outcome = self._repeat(phase, proof, tests)
        if outcome is RunOutcome.TARGET_MISSING:
            if tests is not None:
                reason = "proof target is missing even with test_patch"
                raise _Stop(TicketCheckStatus.PROOF_INVALID, reason)
            raise _Stop(TicketCheckStatus.PROOF_PENDING, "proof target does not exist on base")
        if not request.mutations:
            self._require_failure(phase, outcome, TicketCheckStatus.PROOF_NOT_FAILING)
        elif outcome is not RunOutcome.PASSED:
            reason = f"proof without a mutation: {outcome}"
            raise _Stop(TicketCheckStatus.PROOF_INVALID, reason)
        if request.check_target_is_new and check != proof:
            # The check runs the proof too, so it must reach the same outcome.
            found = self._repeat(CheckPhase.NEW_CHECK, check, tests)
            if found is not outcome:
                reason = f"check with test_patch: {found}, but proof: {outcome}"
                raise _Stop(TicketCheckStatus.PROOF_INVALID, reason)
        for number in range(len(request.mutations)):
            outcome = self._repeat(CheckPhase.MUTATION, proof, tests, number)
            name = f"{CheckPhase.MUTATION} {number}"
            self._require_failure(name, outcome, TicketCheckStatus.MUTATION_SURVIVED)

    @staticmethod
    def _require_failure(name: str, outcome: RunOutcome, passed: TicketCheckStatus) -> None:
        if outcome is RunOutcome.PASSED:
            raise _Stop(passed, f"{name} run passed, it must fail")
        if outcome is not RunOutcome.FAILED:
            # A collection error or crash is not a test catching something.
            raise _Stop(TicketCheckStatus.PROOF_INVALID, f"{name} run: {outcome}")


def _validate_test_patch(patch: str) -> None:
    guard = inspect_unified_diff(patch, _TEST_PATHS, ())
    if not guard.ok:
        raise TicketCheckError(f"test_patch: {guard.reason}")
    if any(map(is_frozen_path, guard.touched_paths)):
        raise TicketCheckError("test_patch: frozen path")


def _validate_mutations(mutations: tuple[TicketMutation, ...]) -> None:
    if len(set(mutations)) != len(mutations):
        raise TicketCheckError("mutations: listed more than once")
    for mutation in mutations:
        path = mutation.path
        if not is_repository_path(path):
            raise TicketCheckError(f"mutations: not an exact repository path: {path!r}")
        # A ticket may not own verifier source under src/, but its tests may prove they
        # catch a bug there: the mutated copy is thrown away. Files that configure or
        # gate a run stay frozen, because changing them would change what a failure means.
        if is_frozen_name(path) or (is_frozen_path(path) and not path.startswith("src/")):
            raise TicketCheckError(f"mutations: frozen path: {path!r}")
        if not path.startswith(_MUTATION_PATHS):
            raise TicketCheckError(f"mutations: outside allowed paths: {path!r}")
        if mutation.old == mutation.new:
            raise TicketCheckError(f"mutations: changes nothing: {path!r}")


def validate_request(request: TicketCheckRequest) -> tuple[CheckCommand, CheckCommand | None]:
    """Parse both commands and refuse any input that is wrong without looking at base."""
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", request.base_sha):
        raise TicketCheckError("base_sha must be a full commit ID")
    if (
        type(request.command_timeout_seconds) is not int
        or not 1 <= request.command_timeout_seconds <= MAX_COMMAND_SECONDS
    ):
        raise TicketCheckError("command timeout out of range")
    if (
        type(request.total_timeout_seconds) is not int
        or not request.command_timeout_seconds <= request.total_timeout_seconds <= MAX_TOTAL_SECONDS
    ):
        raise TicketCheckError("total timeout out of range")
    check = parse_check_command(request.check)
    proof = None if request.proof is None else parse_check_command(request.proof)
    if proof is None and (request.test_patch is not None or request.mutations):
        raise TicketCheckError("a test patch or mutation needs a proof command")
    if request.check_target_is_new:
        if proof is None:
            raise TicketCheckError("a new check target needs a proof command")
        if not (check.tool is proof.tool is CheckTool.PYTEST):
            raise TicketCheckError("a new check target needs a pytest check and proof")
        for node in proof.targets:
            if not any(covers_pytest_target(target, node) for target in check.targets):
                raise TicketCheckError(f"check does not run proof target {node!r}")
    if request.test_patch is not None:
        _validate_test_patch(request.test_patch)
    _validate_mutations(request.mutations)
    return check, proof


def run_base_check(
    repo_path: Path,
    request: TicketCheckRequest,
    backend: ExecutionBackend,
    *,
    python: str = GUEST_PYTHON,
    clock: Callable[[], float] = time.monotonic,
) -> TicketCheckResult:
    """Decide whether a ticket's check and proof behave as declared on ``base_sha``.

    The check must pass ``REPEATS`` times on untouched base. The proof must then fail
    every time, or with mutations pass every time on base and fail every time under each.
    Patches are untrusted input, so production callers must supply a microVM backend.
    """
    preflight: _Preflight | None = None
    status, reason = TicketCheckStatus.OK, "check and proof behave as declared"
    try:
        check, proof = validate_request(request)
        if not backend.is_available():
            raise RuntimeError("sandbox backend unavailable")
        files = _load_base(repo_path.resolve(), request.base_sha)
        preflight = _Preflight(request, files, backend, python, clock)
        preflight.execute(check, proof)
    except TicketCheckError as exc:
        status, reason = TicketCheckStatus.INVALID_REQUEST, str(exc)
    except _Stop as exc:
        status, reason = exc.status, exc.reason
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        # Type name only: messages can hold temporary paths, which change per run.
        status, reason = TicketCheckStatus.INFRA_ERROR, f"infrastructure: {type(exc).__name__}"
    return TicketCheckResult(
        status=status,
        reason=reason,
        base_sha=request.base_sha,
        runs=tuple(preflight.runs) if preflight else (),
        sandbox_kind=backend.sandbox_kind,
        security_acceptance=status is not TicketCheckStatus.INFRA_ERROR
        and preflight is not None
        and preflight.security_acceptance,
        request_sha256=_json_sha(
            [
                _normalized(request.check),
                _normalized(request.proof),
                request.check_target_is_new,
                request.command_timeout_seconds,
                request.total_timeout_seconds,
            ]
        ),
        test_patch_sha256=None if request.test_patch is None else _sha(request.test_patch),
        mutations_sha256=_json_sha([[m.path, m.old, m.new] for m in request.mutations])
        if request.mutations
        else None,
    )


def _pytest_node_outcomes(stdout: str) -> dict[str, str]:
    """Extract ``node_id -> status`` from pytest ``-v -o console_output_style=classic`` output."""
    nodes: dict[str, str] = {}
    for line in stdout.split("\n"):
        if _SECTION_STOP_RE.match(line):
            break
        if _SUMMARY.fullmatch(line.rstrip()):
            break
        match = _NODE_LINE_RE.match(line)
        if match is None:
            continue
        node = match["node"]
        status = match["status"]
        # Preserve non-PASSED status if a teardown line reports ERROR/FAILED for the same node.
        if node not in nodes or nodes[node] == "PASSED":
            nodes[node] = status
    return nodes


def _split_diff_sections(patch: str) -> tuple[tuple[str, str], ...]:
    """Split a guarded unified diff into ``(path, section_text)`` pairs strictly by hunk counts.

    Splits strictly on ``\\n`` (never ``splitlines()``) so Unicode line separators
    (U+2028/U+2029) and hunk body lines beginning with ``--- `` or ``+++ `` can never be
    misinterpreted as file headers.
    """
    if "\0" in patch or "\r" in patch:
        raise TicketCheckError("invalid control character in patch")
    if not patch:
        return ()
    lines = patch.removesuffix("\n").split("\n")
    sections: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        start = i
        if lines[i].startswith("diff --git "):
            i += 1
            while i < len(lines) and not lines[i].startswith("--- "):
                i += 1
        if i + 1 >= len(lines):
            raise TicketCheckError("malformed patch headers")
        old_line = lines[i]
        new_line = lines[i + 1]
        i += 2
        if not old_line.startswith("--- ") or not new_line.startswith("+++ "):
            raise TicketCheckError("invalid file headers in patch")
        if new_line != "+++ /dev/null" and new_line.startswith("+++ b/"):
            path = new_line[6:]
        elif old_line != "--- /dev/null" and old_line.startswith("--- a/"):
            path = old_line[6:]
        else:
            raise TicketCheckError("cannot determine patch section path")
        hunks = 0
        while i < len(lines) and lines[i].startswith("@@ "):
            match = _HUNK_HEADER_RE.fullmatch(lines[i])
            if match is None:
                raise TicketCheckError("invalid hunk header in patch")
            i += 1
            left = int(match[1]) if match[1] is not None else 1
            right = int(match[2]) if match[2] is not None else 1
            hunks += 1
            while left > 0 or right > 0:
                if i >= len(lines) or not lines[i]:
                    raise TicketCheckError("truncated hunk in patch")
                tag = lines[i][0]
                i += 1
                if tag == " ":
                    left -= 1
                    right -= 1
                elif tag == "-":
                    left -= 1
                elif tag == "+":
                    right -= 1
                else:
                    raise TicketCheckError("invalid hunk body line")
                if left < 0 or right < 0:
                    raise TicketCheckError("invalid hunk line counts")
                if i < len(lines) and lines[i] == r"\ No newline at end of file":
                    i += 1
        if hunks == 0:
            raise TicketCheckError("missing hunk in patch")
        text = "\n".join(lines[start:i]) + "\n"
        sections.append((path, text))
    return tuple(sections)


def _validate_candidate_scope(patch: str, ticket: WorkTicket) -> tuple[str, ...]:
    if not patch.strip():
        raise TicketCheckError("candidate patch is empty")
    guard = inspect_unified_diff(patch, ticket.owned_files, FROZEN_PATHS)
    if not guard.ok:
        raise TicketCheckError(f"candidate patch: {guard.reason}")
    owned_exact = set(ticket.owned_files)
    owned_folded = {p.casefold() for p in ticket.owned_files}
    for path in guard.touched_paths:
        if not is_repository_path(path):
            raise TicketCheckError(f"candidate patch: invalid repository path {path!r}")
        if is_frozen_path(path):
            raise TicketCheckError(f"candidate patch: frozen path {path!r}")
        if path not in owned_exact:
            if path.casefold() in owned_folded:
                raise TicketCheckError(f"candidate patch: case-colliding path {path!r}")
            raise TicketCheckError(f"candidate patch: outside owned_files {path!r}")
    return guard.touched_paths


@dataclass(frozen=True)
class _RunStats:
    outcome: RunOutcome
    counts: dict[str, int]
    nodes: dict[str, str]
    duration: float


def _assert_no_skips(counts: dict[str, int], nodes: dict[str, str], *, label: str) -> None:
    if counts.get("skipped", 0) > 0:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: skipped tests detected ({counts['skipped']})",
        )
    if counts.get("xfailed", 0) > 0:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: xfailed tests detected ({counts['xfailed']})",
        )
    bad_nodes = sorted(n for n, st in nodes.items() if st in {"SKIPPED", "XFAIL"})
    if bad_nodes:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: skipped/xfailed test node(s): {', '.join(bad_nodes[:5])}",
        )


def _assert_node_parity(
    base_counts: dict[str, int],
    base_nodes: dict[str, str],
    patched_counts: dict[str, int],
    patched_nodes: dict[str, str],
    *,
    label: str,
    require_exact_count: bool,
) -> None:
    """Enforce base vs patched pytest node-ID and skip/xfail parity fail-closed."""
    base_skipped = base_counts.get("skipped", 0)
    patched_skipped = patched_counts.get("skipped", 0)
    if patched_skipped > base_skipped:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: newly skipped tests ({patched_skipped} > {base_skipped})",
        )
    base_xfailed = base_counts.get("xfailed", 0)
    patched_xfailed = patched_counts.get("xfailed", 0)
    if patched_xfailed > base_xfailed:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: newly xfailed tests ({patched_xfailed} > {base_xfailed})",
        )

    base_passed = base_counts.get("passed", 0)
    patched_passed = patched_counts.get("passed", 0)
    if require_exact_count:
        if base_passed > 0 and patched_passed != base_passed:
            raise _Stop(
                TicketCheckStatus.CHECK_FAILED,
                f"{label}: patched test count changed ({patched_passed} != {base_passed})",
            )
        if patched_skipped != base_skipped or patched_xfailed != base_xfailed:
            raise _Stop(
                TicketCheckStatus.CHECK_FAILED,
                f"{label}: skip/xfail count changed between base and patched",
            )
    elif base_passed > 0 and patched_passed < base_passed:
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: patched passed count dropped ({patched_passed} < {base_passed})",
        )

    if bool(base_nodes) != bool(patched_nodes):
        raise _Stop(
            TicketCheckStatus.CHECK_FAILED,
            f"{label}: pytest node map mismatch "
            f"(base={len(base_nodes)}, patched={len(patched_nodes)})",
        )

    if base_nodes and patched_nodes:
        missing = sorted(set(base_nodes) - set(patched_nodes))
        if missing:
            raise _Stop(
                TicketCheckStatus.CHECK_FAILED,
                f"{label}: base test node(s) disappeared: {', '.join(missing[:5])}",
            )
        if require_exact_count and set(patched_nodes) != set(base_nodes):
            extra = sorted(set(patched_nodes) - set(base_nodes))
            raise _Stop(
                TicketCheckStatus.CHECK_FAILED,
                f"{label}: test node set changed: {', '.join(extra[:5])}",
            )
        newly_skipped = sorted(
            node
            for node, status in patched_nodes.items()
            if status in {"SKIPPED", "XFAIL"} and base_nodes.get(node) not in {"SKIPPED", "XFAIL"}
        )
        if newly_skipped:
            raise _Stop(
                TicketCheckStatus.CHECK_FAILED,
                f"{label}: newly skipped/xfailed node(s): {', '.join(newly_skipped[:5])}",
            )


class _PatchVerifier:
    def __init__(
        self,
        ticket: WorkTicket,
        patch: str,
        files: tuple[_BaseFile, ...],
        backend: ExecutionBackend,
        python: str,
        clock: Callable[[], float],
        *,
        repeats: int,
        command_timeout_seconds: int,
        total_timeout_seconds: int,
        verify_speedup: bool,
        cancel_check: Callable[[], bool] | None = None,
        deadline: float | None = None,
    ) -> None:
        self.ticket = ticket
        self.patch = patch
        self.files = files
        self.base_paths = frozenset(file.path for file in files)
        self.mutants = tuple(_mutate(files, mutation) for mutation in ticket.proof.mutations)
        self.backend = backend
        self.python = python
        self.clock = clock
        self.repeats = repeats
        self.command_timeout_seconds = command_timeout_seconds
        self.total_timeout_seconds = total_timeout_seconds
        self.verify_speedup = verify_speedup
        self.cancel_check = cancel_check
        policy_deadline = clock() + total_timeout_seconds
        self.deadline = policy_deadline if deadline is None else min(policy_deadline, deadline)
        self.runs: list[CheckRun] = []
        self.accepted = (
            backend.security_acceptance
            and backend.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        )

    @property
    def security_acceptance(self) -> bool:
        return self.accepted and any(run.exit_code is not None for run in self.runs)

    def _check_cancelled(self) -> None:
        if self.cancel_check is not None and self.cancel_check():
            raise _Stop(TicketCheckStatus.CANCELLED, "check cancelled")

    def _run_once(
        self,
        phase: CheckPhase,
        index: int,
        command: CheckCommand,
        patch: str | None,
        mutation: int | None,
    ) -> _RunStats:
        self._check_cancelled()
        remaining = self.deadline - self.clock()
        if remaining < 1.0:
            raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
        argv = command.argv(self.python, seed=index, verbose=command.tool is CheckTool.PYTEST)
        with tempfile.TemporaryDirectory(prefix="ticket-patch-check-") as temp:
            root = Path(temp) / "repo"
            try:
                files = self.files if mutation is None else self.mutants[mutation]
                _materialize(root, files, patch)
            except subprocess.CalledProcessError as exc:
                raise _Stop(
                    TicketCheckStatus.INVALID_REQUEST, "patch does not apply to base"
                ) from exc
            if not all((root / path).exists() for path in command.paths):
                missing = RunOutcome.TARGET_MISSING
                empty = _sha("")
                self.runs.append(
                    CheckRun(phase, index, argv, missing, None, 0.0, empty, empty, None, mutation)
                )
                return _RunStats(missing, {}, {}, 0.0)
            self._check_cancelled()
            remaining = self.deadline - self.clock()
            if remaining < 1.0:
                raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
            run_timeout = min(self.command_timeout_seconds, math.floor(remaining))
            accepted, self.accepted = self.accepted, False
            output = self.backend.run(
                ExecutionRequest(
                    root,
                    argv,
                    run_timeout,
                    {"LC_ALL": "C.UTF-8", "TZ": "UTC"},
                )
            )
        if output.sandbox_kind is not self.backend.sandbox_kind:
            raise RuntimeError("backend reported a different sandbox")
        if output.security_acceptance and not (
            self.backend.security_acceptance
            and output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        ):
            raise RuntimeError("backend label mismatch")
        self.accepted = accepted and output.security_acceptance
        outcome = classify(command, output)
        counts = _pytest_counts(output.stdout) if command.tool is CheckTool.PYTEST else {}
        nodes = _pytest_node_outcomes(output.stdout) if command.tool is CheckTool.PYTEST else {}
        self.runs.append(
            CheckRun(
                phase,
                index,
                argv,
                outcome,
                output.returncode,
                output.duration_seconds,
                _sha(output.stdout),
                _sha(output.stderr),
                output.environment_digest,
                mutation,
            )
        )
        self._check_cancelled()
        if self.clock() >= self.deadline:
            raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
        return _RunStats(outcome, counts, nodes, output.duration_seconds)

    def _repeat(
        self,
        phase: CheckPhase,
        command: CheckCommand,
        patch: str | None,
        mutation: int | None = None,
    ) -> tuple[RunOutcome, dict[str, int], dict[str, str], list[float]]:
        name = phase if mutation is None else f"{phase} {mutation}"
        first: _RunStats | None = None
        durations: list[float] = []
        for index in range(self.repeats):
            stats = self._run_once(phase, index, command, patch, mutation)
            if first is not None and stats.outcome is not first.outcome:
                raise _Stop(
                    TicketCheckStatus.FLAKY,
                    f"{name} runs disagree: {first.outcome}, then {stats.outcome}",
                )
            if stats.outcome is RunOutcome.TIMED_OUT:
                raise _Stop(TicketCheckStatus.TIMED_OUT, f"{name} timed out")
            if stats.outcome is RunOutcome.TARGET_MISSING:
                return stats.outcome, {}, {}, durations
            if (
                first is not None
                and command.tool is CheckTool.PYTEST
                and (stats.counts != first.counts or stats.nodes != first.nodes)
            ):
                raise _Stop(
                    TicketCheckStatus.FLAKY,
                    f"{name} pytest counts/nodes disagree across repeats",
                )
            durations.append(stats.duration)
            first = stats
        assert first is not None
        return first.outcome, first.counts, first.nodes, durations

    def _check_base_tests_on_source_patch(
        self,
        check: CheckCommand,
        base_check: _RunStats | None,
        sections: tuple[tuple[str, str], ...],
        *,
        proof: CheckCommand | None = None,
        base_proof: _RunStats | None = None,
    ) -> None:
        modified_base_tests = tuple(
            sorted(
                {
                    path
                    for path, _ in sections
                    if path.startswith("tests/") and path in self.base_paths
                }
            )
        )
        if not modified_base_tests:
            return
        source_sections = [sec for path, sec in sections if not path.startswith("tests/")]
        source_patch = "".join(source_sections) if source_sections else None

        # Each entry: (command, optional_base_stats, already_checked_on_full_patch)
        base_commands: list[tuple[CheckCommand, _RunStats | None, bool]] = []
        covered_targets: list[str] = []

        if (
            check.tool is CheckTool.PYTEST
            and all(path in self.base_paths for path in check.paths)
            and (base_check is None or base_check.outcome is not RunOutcome.TARGET_MISSING)
        ):
            base_commands.append((check, base_check, True))
            covered_targets.extend(check.targets)

        if (
            proof is not None
            and proof.tool is CheckTool.PYTEST
            and all(path in self.base_paths for path in proof.paths)
            and (base_proof is None or base_proof.outcome is not RunOutcome.TARGET_MISSING)
            and not all(
                any(covers_pytest_target(cov, target) for cov in covered_targets)
                for target in proof.targets
            )
        ):
            base_commands.append((proof, base_proof, True))
            covered_targets.extend(proof.targets)

        uncovered = tuple(
            path
            for path in modified_base_tests
            if is_pytest_target(path)
            and not any(covers_pytest_target(cov, path) for cov in covered_targets)
        )
        if uncovered:
            base_commands.append((CheckCommand(CheckTool.PYTEST, uncovered), None, False))

        for base_cmd, ref_stats, checked_on_full_patch in base_commands:
            if ref_stats is None:
                ref_stats = self._run_once(CheckPhase.CONTROL, 0, base_cmd, None, None)
                if ref_stats.outcome is RunOutcome.TIMED_OUT:
                    raise _Stop(TicketCheckStatus.TIMED_OUT, "base control timed out")
            b_out, b_counts, b_nodes, _ = self._repeat(
                CheckPhase.BASE_TESTS_ON_PATCH, base_cmd, source_patch
            )
            if b_out is not RunOutcome.PASSED:
                raise _Stop(
                    TicketCheckStatus.CHECK_FAILED,
                    f"base tests on source-only patch: {b_out}",
                )
            if ref_stats.outcome in (RunOutcome.PASSED, RunOutcome.FAILED):
                _assert_node_parity(
                    ref_stats.counts,
                    ref_stats.nodes,
                    b_counts,
                    b_nodes,
                    label="base_tests_on_patch",
                    require_exact_count=ref_stats.outcome is RunOutcome.PASSED,
                )
            else:
                _assert_no_skips(b_counts, b_nodes, label="base_tests_on_patch")

            if not checked_on_full_patch:
                p_out, p_counts, p_nodes, _ = self._repeat(
                    CheckPhase.PATCH_CHECK, base_cmd, self.patch
                )
                if p_out is not RunOutcome.PASSED:
                    raise _Stop(
                        TicketCheckStatus.CHECK_FAILED,
                        f"patched modified test file check: {p_out}",
                    )
                if ref_stats.outcome in (RunOutcome.PASSED, RunOutcome.FAILED):
                    _assert_node_parity(
                        ref_stats.counts,
                        ref_stats.nodes,
                        p_counts,
                        p_nodes,
                        label="modified_test_file",
                        require_exact_count=False,
                    )
                else:
                    _assert_no_skips(p_counts, p_nodes, label="modified_test_file")

    def execute(
        self,
        check: CheckCommand,
        proof: CheckCommand | None,
        extra_checks: tuple[CheckCommand, ...],
    ) -> None:
        outcome, patch_counts, patch_nodes, _ = self._repeat(
            CheckPhase.PATCH_CHECK, check, self.patch
        )
        if outcome is not RunOutcome.PASSED:
            raise _Stop(TicketCheckStatus.CHECK_FAILED, f"patched check: {outcome}")

        base_check: _RunStats | None = None
        if check.tool is CheckTool.PYTEST:
            if all(path in self.base_paths for path in check.paths):
                base_check = self._run_once(CheckPhase.CHECK, 0, check, None, None)
                if base_check.outcome is RunOutcome.TIMED_OUT:
                    raise _Stop(TicketCheckStatus.TIMED_OUT, "base check timed out")
                if base_check.outcome in (RunOutcome.PASSED, RunOutcome.FAILED):
                    _assert_node_parity(
                        base_check.counts,
                        base_check.nodes,
                        patch_counts,
                        patch_nodes,
                        label="check",
                        require_exact_count=False,
                    )
                else:
                    _assert_no_skips(patch_counts, patch_nodes, label="check")
            else:
                _assert_no_skips(patch_counts, patch_nodes, label="check")

        match self.ticket.proof.rule:
            case ProofRule.FAILS_ON_BASE:
                assert proof is not None
                sections = _split_diff_sections(self.patch)
                test_sections = [sec for path, sec in sections if path.startswith("tests/")]
                base_patch = "".join(test_sections) if test_sections else None
                base_out, _, _, _ = self._repeat(CheckPhase.PROOF, proof, base_patch)
                if base_out is RunOutcome.PASSED:
                    raise _Stop(
                        TicketCheckStatus.PROOF_NOT_FAILING,
                        "proof passed on base without fix",
                    )
                if base_out is not RunOutcome.FAILED:
                    raise _Stop(
                        TicketCheckStatus.PROOF_INVALID,
                        f"base proof run must fail: {base_out}",
                    )
                patched_out, pat_counts, pat_nodes, _ = self._repeat(
                    CheckPhase.PATCH_PROOF, proof, self.patch
                )
                if patched_out is not RunOutcome.PASSED:
                    raise _Stop(
                        TicketCheckStatus.CHECK_FAILED,
                        f"patched proof run: {patched_out}",
                    )
                if proof.tool is CheckTool.PYTEST:
                    _assert_no_skips(pat_counts, pat_nodes, label="proof")
                self._check_base_tests_on_source_patch(check, base_check, sections)
            case ProofRule.CATCHES_MUTATIONS:
                assert proof is not None
                for number in range(len(self.mutants)):
                    mut_out, _, _, _ = self._repeat(CheckPhase.MUTATION, proof, self.patch, number)
                    if mut_out is RunOutcome.PASSED:
                        raise _Stop(
                            TicketCheckStatus.MUTATION_SURVIVED,
                            f"mutation {number} survived patched tests",
                        )
                    if mut_out is not RunOutcome.FAILED:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"mutation {number} run: {mut_out}",
                        )
            case ProofRule.SAME_TESTS_FASTER:
                assert proof is not None
                base_first: _RunStats | None = None
                pat_first: _RunStats | None = None
                base_durs: list[float] = []
                pat_durs: list[float] = []
                for index in range(self.repeats):
                    base_stats = self._run_once(CheckPhase.CONTROL, index, proof, None, None)
                    if base_stats.outcome is RunOutcome.TIMED_OUT:
                        raise _Stop(TicketCheckStatus.TIMED_OUT, "control timed out")
                    if base_first is not None and base_stats.outcome is not base_first.outcome:
                        raise _Stop(
                            TicketCheckStatus.FLAKY,
                            f"control runs disagree: {base_first.outcome}, then {base_stats.outcome}",
                        )
                    if base_stats.outcome is not RunOutcome.PASSED:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"base proof run: {base_stats.outcome}",
                        )
                    if (
                        base_first is not None
                        and proof.tool is CheckTool.PYTEST
                        and (
                            base_stats.counts != base_first.counts
                            or base_stats.nodes != base_first.nodes
                        )
                    ):
                        raise _Stop(
                            TicketCheckStatus.FLAKY,
                            "control pytest counts/nodes disagree across repeats",
                        )
                    base_first = base_stats
                    base_durs.append(base_stats.duration)

                    pat_stats = self._run_once(
                        CheckPhase.PATCH_PROOF, index, proof, self.patch, None
                    )
                    if pat_stats.outcome is RunOutcome.TIMED_OUT:
                        raise _Stop(TicketCheckStatus.TIMED_OUT, "patch_proof timed out")
                    if pat_first is not None and pat_stats.outcome is not pat_first.outcome:
                        raise _Stop(
                            TicketCheckStatus.FLAKY,
                            f"patch_proof runs disagree: {pat_first.outcome}, then {pat_stats.outcome}",
                        )
                    if pat_stats.outcome is not RunOutcome.PASSED:
                        raise _Stop(
                            TicketCheckStatus.CHECK_FAILED,
                            f"patched proof run: {pat_stats.outcome}",
                        )
                    if (
                        pat_first is not None
                        and proof.tool is CheckTool.PYTEST
                        and (
                            pat_stats.counts != pat_first.counts
                            or pat_stats.nodes != pat_first.nodes
                        )
                    ):
                        raise _Stop(
                            TicketCheckStatus.FLAKY,
                            "patch_proof pytest counts/nodes disagree across repeats",
                        )
                    pat_first = pat_stats
                    pat_durs.append(pat_stats.duration)

                assert base_first is not None and pat_first is not None
                if proof.tool is CheckTool.PYTEST:
                    _assert_node_parity(
                        base_first.counts,
                        base_first.nodes,
                        pat_first.counts,
                        pat_first.nodes,
                        label="proof",
                        require_exact_count=True,
                    )
                min_pct = self.ticket.proof.min_speedup_percent
                if self.verify_speedup:
                    if not base_durs or not pat_durs:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            "missing timing measurements for speedup verification",
                        )
                    base_med = statistics.median(base_durs)
                    pat_med = statistics.median(pat_durs)
                    if not math.isfinite(base_med) or base_med <= 0.0:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"baseline duration must be positive for speedup check ({base_med!r})",
                        )
                    if not math.isfinite(pat_med) or pat_med < 0.0:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"patched duration invalid for speedup check ({pat_med!r})",
                        )
                    achieved_pct = (1.0 - (pat_med / base_med)) * 100.0
                    if achieved_pct + 1e-9 < min_pct:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"speedup {achieved_pct:.1f}% below required {min_pct}% threshold",
                        )
                for number in range(len(self.mutants)):
                    mut_out, _, _, _ = self._repeat(CheckPhase.MUTATION, proof, self.patch, number)
                    if mut_out is RunOutcome.PASSED:
                        raise _Stop(
                            TicketCheckStatus.MUTATION_SURVIVED,
                            f"mutation {number} survived patched tests",
                        )
                    if mut_out is not RunOutcome.FAILED:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"mutation {number} run: {mut_out}",
                        )
            case ProofRule.BEHAVIOR_UNCHANGED:
                assert proof is not None
                pat_out, pat_counts, pat_nodes, _ = self._repeat(
                    CheckPhase.PATCH_PROOF, proof, self.patch
                )
                if pat_out is not RunOutcome.PASSED:
                    raise _Stop(TicketCheckStatus.CHECK_FAILED, f"patched proof run: {pat_out}")
                base_proof: _RunStats | None = None
                if proof.tool is CheckTool.PYTEST and all(
                    path in self.base_paths for path in proof.paths
                ):
                    base_proof = self._run_once(CheckPhase.CONTROL, 0, proof, None, None)
                    if base_proof.outcome is RunOutcome.TIMED_OUT:
                        raise _Stop(TicketCheckStatus.TIMED_OUT, "base proof timed out")
                    if base_proof.outcome is not RunOutcome.PASSED:
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"base proof run: {base_proof.outcome}",
                        )
                    _assert_node_parity(
                        base_proof.counts,
                        base_proof.nodes,
                        pat_counts,
                        pat_nodes,
                        label="proof",
                        require_exact_count=False,
                    )
                self._check_base_tests_on_source_patch(
                    check,
                    base_check,
                    _split_diff_sections(self.patch),
                    proof=proof,
                    base_proof=base_proof,
                )
            case ProofRule.CLAIMS_MATCH_CODE:
                pass

        for extra in extra_checks:
            extra_out, _, _, _ = self._repeat(CheckPhase.EXTRA_CHECK, extra, self.patch)
            if extra_out is not RunOutcome.PASSED:
                raise _Stop(
                    TicketCheckStatus.CHECK_FAILED, f"extra check {extra.tool}: {extra_out}"
                )


def run_patch_check(
    repo_path: Path,
    ticket: WorkTicket,
    patch: str,
    backend: ExecutionBackend,
    *,
    python: str = GUEST_PYTHON,
    clock: Callable[[], float] = time.monotonic,
    repeats: int = REPEATS,
    command_timeout_seconds: int = 180,
    total_timeout_seconds: int = 1200,
    extra_checks: Sequence[Sequence[str]] = (),
    verify_speedup: bool = True,
    cancel_check: Callable[[], bool] | None = None,
    deadline: float | None = None,
) -> TicketCheckResult:
    """Verify a candidate ticket patch in fresh checkouts via ``ExecutionBackend``.

    Enforces patch scope against ``ticket.owned_files`` and ``FROZEN_PATHS``, runs the
    ticket's allowlisted ``check``, enforces the kind-specific ``proof`` (including base
    failure for bugfixes, paired speedup and mutation killing for test_speed, and base vs
    patched pytest node-ID parity), and runs any configured allowlisted ``extra_checks``.
    """
    verifier: _PatchVerifier | None = None
    status, reason = TicketCheckStatus.OK, "candidate patch passed check and proof"
    proof_argv: tuple[str, ...] | None = None
    match ticket.proof.rule:
        case ProofRule.FAILS_ON_BASE | ProofRule.SAME_TESTS_FASTER | ProofRule.BEHAVIOR_UNCHANGED:
            proof_argv = ticket.proof.command
        case ProofRule.CATCHES_MUTATIONS:
            proof_argv = ticket.check
        case ProofRule.CLAIMS_MATCH_CODE:
            proof_argv = None
    try:
        if type(repeats) is not int or repeats < 1 or repeats > REPEATS:
            raise TicketCheckError("repeats out of range")
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", ticket.base_sha):
            raise TicketCheckError("base_sha must be a full commit ID")
        if (
            type(command_timeout_seconds) is not int
            or not 1 <= command_timeout_seconds <= MAX_COMMAND_SECONDS
        ):
            raise TicketCheckError("command timeout out of range")
        if (
            type(total_timeout_seconds) is not int
            or not command_timeout_seconds <= total_timeout_seconds <= MAX_TOTAL_SECONDS
        ):
            raise TicketCheckError("total timeout out of range")
        check = parse_check_command(ticket.check)
        proof = None if proof_argv is None else parse_check_command(proof_argv)
        parsed_extras = tuple(parse_check_command(cmd) for cmd in extra_checks)
        _validate_mutations(ticket.proof.mutations)
        _validate_candidate_scope(patch, ticket)
        if not backend.is_available():
            raise RuntimeError("sandbox backend unavailable")
        files = _load_base(repo_path.resolve(), ticket.base_sha)
        verifier = _PatchVerifier(
            ticket,
            patch,
            files,
            backend,
            python,
            clock,
            repeats=repeats,
            command_timeout_seconds=command_timeout_seconds,
            total_timeout_seconds=total_timeout_seconds,
            verify_speedup=verify_speedup,
            cancel_check=cancel_check,
            deadline=deadline,
        )
        verifier.execute(check, proof, parsed_extras)
    except TicketCheckError as exc:
        status, reason = TicketCheckStatus.INVALID_REQUEST, str(exc)
    except _Stop as exc:
        status, reason = exc.status, exc.reason
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        status, reason = TicketCheckStatus.INFRA_ERROR, f"infrastructure: {type(exc).__name__}"
    return TicketCheckResult(
        status=status,
        reason=reason,
        base_sha=ticket.base_sha,
        runs=tuple(verifier.runs) if verifier else (),
        sandbox_kind=backend.sandbox_kind,
        security_acceptance=status is not TicketCheckStatus.INFRA_ERROR
        and verifier is not None
        and verifier.security_acceptance,
        request_sha256=_json_sha(
            [
                "patch_check",
                ticket.proof.rule.value,
                _normalized(ticket.check),
                _normalized(proof_argv),
                [_normalized(tuple(cmd)) for cmd in extra_checks],
                repeats,
                command_timeout_seconds,
                total_timeout_seconds,
                verify_speedup,
                ticket.proof.min_speedup_percent,
            ]
        ),
        test_patch_sha256=_sha(patch),
        mutations_sha256=_json_sha([[m.path, m.old, m.new] for m in ticket.proof.mutations])
        if ticket.proof.mutations
        else None,
    )
