"""Allowlisted ticket checks and proof that they mean something on the base commit.

A ticket names a ``check`` that shows its goal is met and a ``proof`` that the check can
fail. This module runs both against a fresh copy of the base commit for every run, on
whichever ``ExecutionBackend`` the caller supplies, and returns one structured verdict.
It never runs a shell and never accepts a free-form flag.
"""

from __future__ import annotations

import hashlib
import json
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

from .patch_guard import inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest

GUEST_PYTHON = "/opt/swarmlab-venv/bin/python"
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
# "1 failed, 2 passed in 0.12s", with " (0:01:05)" appended from one minute on.
_COUNT = r"[0-9]{1,9} [a-z]+(?: [a-z]+)*"
_SUMMARY = re.compile(
    rf"(?P<counts>{_COUNT}(?:, {_COUNT})*) in [0-9]+(?:\.[0-9]+)?s(?: \([0-9a-z:, ]+\))?"
)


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

    def argv(self, python: str = GUEST_PYTHON, *, seed: int = 0) -> tuple[str, ...]:
        """Exact argument list. All flags come from here, never from the ticket."""
        base = (python, "-B")
        match self.tool:
            case CheckTool.PYTEST:
                return (
                    *base,
                    "-m",
                    "pytest",
                    # Replace repo addopts so the summary line is always printed.
                    "-o",
                    "addopts=",
                    "-o",
                    "pythonpath=src",
                    "-q",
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
    return subprocess.run(
        ("git", *args),
        cwd=cwd,
        input=data,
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
    for entry in _git(repo, "ls-tree", "-rlz", base_sha).split(b"\0")[:-1]:
        header, name = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        path = os.fsdecode(name)
        if (
            kind != b"blob"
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
        dest.write_bytes(file.data)
        dest.chmod(file.mode)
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
    if not 1 <= request.command_timeout_seconds <= MAX_COMMAND_SECONDS:
        raise TicketCheckError("command timeout out of range")
    if not request.command_timeout_seconds <= request.total_timeout_seconds <= MAX_TOTAL_SECONDS:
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


def _split_diff_sections(patch: str) -> tuple[tuple[str, str], ...]:
    """Split a guarded unified diff into ``(path, section_text)`` pairs."""
    lines = patch.splitlines(keepends=True)
    sections: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        start = i
        if lines[i].startswith("diff --git "):
            i += 1
            while i < len(lines) and not lines[i].startswith("--- "):
                i += 1
        if i + 1 >= len(lines):
            break
        old_line = lines[i].rstrip("\n")
        new_line = lines[i + 1].rstrip("\n")
        i += 2
        if new_line != "+++ /dev/null" and new_line.startswith("+++ b/"):
            path = new_line[6:]
        elif old_line != "--- /dev/null" and old_line.startswith("--- a/"):
            path = old_line[6:]
        else:
            raise TicketCheckError("cannot determine patch section path")
        while i < len(lines) and not lines[i].startswith(("diff --git ", "--- ")):
            i += 1
        text = "".join(lines[start:i])
        if text and not text.endswith("\n"):
            text += "\n"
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
    ) -> None:
        self.ticket = ticket
        self.patch = patch
        self.files = files
        self.mutants = tuple(_mutate(files, mutation) for mutation in ticket.proof.mutations)
        self.backend = backend
        self.python = python
        self.clock = clock
        self.repeats = repeats
        self.command_timeout_seconds = command_timeout_seconds
        self.total_timeout_seconds = total_timeout_seconds
        self.verify_speedup = verify_speedup
        self.deadline = clock() + total_timeout_seconds
        self.runs: list[CheckRun] = []
        self.accepted = (
            backend.security_acceptance
            and backend.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        )

    @property
    def security_acceptance(self) -> bool:
        return self.accepted and any(run.exit_code is not None for run in self.runs)

    def _run_once(
        self,
        phase: CheckPhase,
        index: int,
        command: CheckCommand,
        patch: str | None,
        mutation: int | None,
    ) -> tuple[RunOutcome, int, float]:
        if self.deadline - self.clock() < self.command_timeout_seconds:
            raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
        argv = command.argv(self.python, seed=index)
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
                return missing, 0, 0.0
            accepted, self.accepted = self.accepted, False
            output = self.backend.run(
                ExecutionRequest(
                    root,
                    argv,
                    self.command_timeout_seconds,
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
        passed = (
            _pytest_counts(output.stdout).get("passed", 0)
            if command.tool is CheckTool.PYTEST
            else 0
        )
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
        return outcome, passed, output.duration_seconds

    def _repeat(
        self,
        phase: CheckPhase,
        command: CheckCommand,
        patch: str | None,
        mutation: int | None = None,
    ) -> tuple[RunOutcome, int, list[float]]:
        name = phase if mutation is None else f"{phase} {mutation}"
        first: RunOutcome | None = None
        min_passed = 0
        durations: list[float] = []
        for index in range(self.repeats):
            outcome, passed, duration = self._run_once(phase, index, command, patch, mutation)
            if first is not None and outcome is not first:
                raise _Stop(
                    TicketCheckStatus.FLAKY, f"{name} runs disagree: {first}, then {outcome}"
                )
            if outcome is RunOutcome.TIMED_OUT:
                raise _Stop(TicketCheckStatus.TIMED_OUT, f"{name} timed out")
            if outcome is RunOutcome.TARGET_MISSING:
                return outcome, 0, durations
            min_passed = passed if first is None else min(min_passed, passed)
            durations.append(duration)
            first = outcome
        assert first is not None
        return first, min_passed, durations

    def execute(
        self,
        check: CheckCommand,
        proof: CheckCommand | None,
        extra_checks: tuple[CheckCommand, ...],
    ) -> None:
        outcome, _, _ = self._repeat(CheckPhase.PATCH_CHECK, check, self.patch)
        if outcome is not RunOutcome.PASSED:
            raise _Stop(TicketCheckStatus.CHECK_FAILED, f"patched check: {outcome}")

        match self.ticket.proof.rule:
            case ProofRule.FAILS_ON_BASE:
                assert proof is not None
                sections = _split_diff_sections(self.patch)
                test_sections = [sec for path, sec in sections if path.startswith("tests/")]
                has_non_test = any(not path.startswith("tests/") for path, _ in sections)
                base_patch = "".join(test_sections) if (test_sections and has_non_test) else None
                base_out, _, _ = self._repeat(CheckPhase.PROOF, proof, base_patch)
                if base_out is RunOutcome.PASSED:
                    raise _Stop(
                        TicketCheckStatus.PROOF_NOT_FAILING,
                        "proof passed on base without fix",
                    )
                allowed_base = (
                    (RunOutcome.FAILED,)
                    if base_patch is not None
                    else (RunOutcome.FAILED, RunOutcome.TARGET_MISSING)
                )
                if base_out not in allowed_base:
                    raise _Stop(TicketCheckStatus.PROOF_INVALID, f"base proof run: {base_out}")
                patched_out, _, _ = self._repeat(CheckPhase.PATCH_PROOF, proof, self.patch)
                if patched_out is not RunOutcome.PASSED:
                    raise _Stop(
                        TicketCheckStatus.CHECK_FAILED,
                        f"patched proof run: {patched_out}",
                    )
            case ProofRule.CATCHES_MUTATIONS:
                assert proof is not None
                for number in range(len(self.mutants)):
                    mut_out, _, _ = self._repeat(CheckPhase.MUTATION, proof, self.patch, number)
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
                base_out, base_passed, base_durs = self._repeat(CheckPhase.CONTROL, proof, None)
                if base_out is not RunOutcome.PASSED:
                    raise _Stop(TicketCheckStatus.PROOF_INVALID, f"base proof run: {base_out}")
                pat_out, pat_passed, pat_durs = self._repeat(
                    CheckPhase.PATCH_PROOF, proof, self.patch
                )
                if pat_out is not RunOutcome.PASSED:
                    raise _Stop(TicketCheckStatus.CHECK_FAILED, f"patched proof run: {pat_out}")
                if proof.tool is CheckTool.PYTEST and pat_passed < base_passed:
                    raise _Stop(
                        TicketCheckStatus.CHECK_FAILED,
                        f"patched proof lowered test count ({pat_passed} < {base_passed})",
                    )
                min_pct = self.ticket.proof.min_speedup_percent
                if self.verify_speedup and min_pct > 0 and base_durs and pat_durs:
                    base_med = statistics.median(base_durs)
                    pat_med = statistics.median(pat_durs)
                    if base_med > 0 and pat_med > base_med * (1.0 - min_pct / 100.0):
                        raise _Stop(
                            TicketCheckStatus.PROOF_INVALID,
                            f"speedup below required {min_pct}% threshold",
                        )
                for number in range(len(self.mutants)):
                    mut_out, _, _ = self._repeat(CheckPhase.MUTATION, proof, self.patch, number)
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
                pat_out, _, _ = self._repeat(CheckPhase.PATCH_PROOF, proof, self.patch)
                if pat_out is not RunOutcome.PASSED:
                    raise _Stop(TicketCheckStatus.CHECK_FAILED, f"patched proof run: {pat_out}")
            case ProofRule.CLAIMS_MATCH_CODE:
                pass

        for extra in extra_checks:
            extra_out, _, _ = self._repeat(CheckPhase.EXTRA_CHECK, extra, self.patch)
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
    repeats: int = 1,
    command_timeout_seconds: int = 180,
    total_timeout_seconds: int = 1200,
    extra_checks: Sequence[Sequence[str]] = (),
    verify_speedup: bool = True,
) -> TicketCheckResult:
    """Verify a candidate ticket patch in fresh checkouts via ``ExecutionBackend``.

    Enforces patch scope against ``ticket.owned_files`` and ``FROZEN_PATHS``, runs the
    ticket's allowlisted ``check``, enforces the kind-specific ``proof`` (including base
    failure for bugfixes and mutation killing for new_test/test_speed), and runs any
    configured allowlisted ``extra_checks``.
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
        if not 1 <= command_timeout_seconds <= MAX_COMMAND_SECONDS:
            raise TicketCheckError("command timeout out of range")
        if not command_timeout_seconds <= total_timeout_seconds <= MAX_TOTAL_SECONDS:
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
                _normalized(ticket.check),
                _normalized(proof_argv),
                [_normalized(tuple(cmd)) for cmd in extra_checks],
                repeats,
                command_timeout_seconds,
                total_timeout_seconds,
            ]
        ),
        test_patch_sha256=_sha(patch),
        mutations_sha256=_json_sha([[m.path, m.old, m.new] for m in ticket.proof.mutations])
        if ticket.proof.mutations
        else None,
    )
