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
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from swarmlab.contracts.models import SandboxKind

from .patch_guard import inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest

GUEST_PYTHON = "/opt/swarmlab-venv/bin/python"
ARCH_LINT = "scripts/arch_lint.py"
REPEATS = 3
MAX_TARGETS = 64
MAX_TARGET_CHARS = 512
MAX_TREE_BYTES = 256 * 1024 * 1024
MAX_COMMAND_SECONDS = 900
MAX_TOTAL_SECONDS = 3600
# A test patch may add tests and a mutation may break code, never the reverse. Neither
# may touch the configuration or gates that decide what a pass means.
_TEST_PATHS = ("tests",)
_MUTATION_PATHS = ("src", "scripts")
_FROZEN_PATHS = (
    "**/conftest.py",
    # A nested config file would replace the repository's own settings.
    "**/pytest.ini",
    "**/.pytest.ini",
    "**/pytest.toml",
    "**/.pytest.toml",
    "**/pyproject.toml",
    "**/tox.ini",
    "**/setup.cfg",
    "**/ruff.toml",
    "**/.ruff.toml",
    "scripts/gate.py",
    ARCH_LINT,
)

_SEGMENT = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
_SOURCE_PATH = re.compile(rf"(?:src|tests|scripts)(?:/{_SEGMENT})*")
_PYTEST_TARGET = re.compile(
    rf"tests/(?:{_SEGMENT}/)*test_[A-Za-z0-9_]+\.py"
    r"(?:(?:::[A-Za-z_][A-Za-z0-9_]*)+(?:\[[A-Za-z0-9_.,:=+@/-]+\])?)?"
)
_MISSING_TARGET = re.compile(r"(?m)^ERROR: (?:not found|file or directory not found): ")
_SOME_PASSED = re.compile(r"\b[1-9][0-9]* passed\b")
_SOME_FAILED = re.compile(r"\b[1-9][0-9]* failed\b")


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
                allowed = _PYTEST_TARGET.fullmatch(target)
            else:
                allowed = target == "." or _SOURCE_PATH.fullmatch(target)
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


def classify(command: CheckCommand, output: ExecutionOutput) -> RunOutcome:
    """Separate a real failing check from a tool that never got to check anything."""
    if output.timed_out:
        return RunOutcome.TIMED_OUT
    code = output.returncode
    if command.tool is CheckTool.PYTEST:
        summary = output.stdout[-4096:]
        if code == 0:
            return RunOutcome.PASSED if _SOME_PASSED.search(summary) else RunOutcome.VACUOUS
        if code == 4 and _MISSING_TARGET.search(output.stderr):
            return RunOutcome.TARGET_MISSING
        # Backends also turn truncated output into exit 1, so require the summary.
        failed = code == 1 and _SOME_FAILED.search(summary)
        return RunOutcome.FAILED if failed else RunOutcome.ERROR
    if code == 0:
        return RunOutcome.PASSED
    # Findings go to stdout. A traceback or missing module also exits 1, on stderr only.
    return RunOutcome.FAILED if code == 1 and output.stdout.strip() else RunOutcome.ERROR


class CheckPhase(StrEnum):
    CHECK = "check"
    PROOF = "proof"
    # The proof on unmutated code. It must pass or a caught mutation means nothing.
    CONTROL = "control"
    MUTATION = "mutation"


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
    # Must fail on base, or with ``mutation_patch`` must pass on base and then fail.
    proof: tuple[str, ...] | None = None
    # Adds the new tests for the proof runs only. The check always sees untouched base.
    test_patch: str | None = None
    mutation_patch: str | None = None
    # Set when the ticket creates the check's test file, so it cannot pass on base yet.
    check_target_is_new: bool = False
    command_timeout_seconds: int = 180
    total_timeout_seconds: int = 1200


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


@dataclass(frozen=True)
class TicketCheckResult:
    status: TicketCheckStatus
    reason: str
    base_sha: str
    runs: tuple[CheckRun, ...]
    sandbox_kind: SandboxKind
    security_acceptance: bool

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
        """Digest of the decision and its evidence, without timing.

        Output and environment digests are left out too: pytest prints elapsed time, and
        some backends include a per-VM ID in the environment digest.
        """
        payload = [
            "swarmlab.ticket-check/v1",
            self.status,
            self.reason,
            self.base_sha,
            self.sandbox_kind,
            self.security_acceptance,
            [[r.phase, r.index, r.argv, r.outcome, r.exit_code] for r in self.runs],
        ]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def verdicts_identical(results: Sequence[TicketCheckResult]) -> bool:
    """True when at least two results exist and all reached the same verdict."""
    return len(results) > 1 and len({result.verdict_digest for result in results}) == 1


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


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


def _materialize(root: Path, files: tuple[_BaseFile, ...], patches: tuple[str, ...]) -> None:
    root.mkdir(mode=0o755)
    for file in files:
        dest = root / file.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(file.data)
        dest.chmod(file.mode)
    for patch in patches:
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
        self.backend = backend
        self.python = python
        self.clock = clock
        self.deadline = clock() + request.total_timeout_seconds
        self.runs: list[CheckRun] = []
        self.accepted = backend.security_acceptance

    def _run(
        self, phase: CheckPhase, index: int, command: CheckCommand, patches: tuple[str, ...]
    ) -> RunOutcome:
        # Never shorten a run to fit: that would turn a slow host into a flaky verdict.
        if self.deadline - self.clock() < self.request.command_timeout_seconds:
            raise _Stop(TicketCheckStatus.TIMED_OUT, "total time budget exhausted")
        argv = command.argv(self.python, seed=index)
        # A fresh tree per run, so nothing one run writes can reach the next.
        with tempfile.TemporaryDirectory(prefix="ticket-check-") as temp:
            root = Path(temp) / "repo"
            try:
                _materialize(root, self.files, patches)
            except subprocess.CalledProcessError as exc:
                reason = "patch does not apply to base"
                raise _Stop(TicketCheckStatus.INVALID_REQUEST, reason) from exc
            if not all((root / path).exists() for path in command.paths):
                missing = RunOutcome.TARGET_MISSING
                empty = _sha("")
                self.runs.append(
                    CheckRun(phase, index, argv, missing, None, 0.0, empty, empty, None)
                )
                return missing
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
        self.accepted = self.accepted and output.security_acceptance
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
            )
        )
        return outcome

    def _repeat(
        self, phase: CheckPhase, command: CheckCommand, patches: tuple[str, ...] = ()
    ) -> RunOutcome:
        """The outcome all repeats agree on. Disagreement means flaky."""
        first: RunOutcome | None = None
        for index in range(REPEATS):
            outcome = self._run(phase, index, command, patches)
            if first is not None and outcome is not first:
                reason = f"{phase} runs disagree: {first}, then {outcome}"
                raise _Stop(TicketCheckStatus.FLAKY, reason)
            if outcome is RunOutcome.TIMED_OUT:
                raise _Stop(TicketCheckStatus.TIMED_OUT, f"{phase} timed out")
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
        tests = () if request.test_patch is None else (request.test_patch,)
        phase = CheckPhase.PROOF if request.mutation_patch is None else CheckPhase.CONTROL
        outcome = self._repeat(phase, proof, tests)
        if outcome is RunOutcome.TARGET_MISSING:
            if tests:
                reason = "proof target is missing even with test_patch"
                raise _Stop(TicketCheckStatus.PROOF_INVALID, reason)
            raise _Stop(TicketCheckStatus.PROOF_PENDING, "proof target does not exist on base")
        survived = TicketCheckStatus.PROOF_NOT_FAILING
        if request.mutation_patch is not None:
            if outcome is not RunOutcome.PASSED:
                reason = f"proof without the mutation: {outcome}"
                raise _Stop(TicketCheckStatus.PROOF_INVALID, reason)
            phase = CheckPhase.MUTATION
            outcome = self._repeat(phase, proof, (*tests, request.mutation_patch))
            survived = TicketCheckStatus.MUTATION_SURVIVED
        if outcome is RunOutcome.PASSED:
            raise _Stop(survived, f"{phase} run passed, it must fail")
        if outcome is not RunOutcome.FAILED:
            # A collection error or crash is not a test catching something.
            raise _Stop(TicketCheckStatus.PROOF_INVALID, f"{phase} run: {outcome}")


def _guard(name: str, patch: str | None, allowed: tuple[str, ...]) -> None:
    if patch is not None:
        guard = inspect_unified_diff(patch, allowed, _FROZEN_PATHS)
        if not guard.ok:
            raise TicketCheckError(f"{name}: {guard.reason}")


def _validate(request: TicketCheckRequest) -> tuple[CheckCommand, CheckCommand | None]:
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", request.base_sha):
        raise TicketCheckError("base_sha must be a full commit ID")
    if not 1 <= request.command_timeout_seconds <= MAX_COMMAND_SECONDS:
        raise TicketCheckError("command timeout out of range")
    if not request.command_timeout_seconds <= request.total_timeout_seconds <= MAX_TOTAL_SECONDS:
        raise TicketCheckError("total timeout out of range")
    check = parse_check_command(request.check)
    proof = None if request.proof is None else parse_check_command(request.proof)
    if proof is None and (request.test_patch is not None or request.mutation_patch is not None):
        raise TicketCheckError("a test patch or mutation needs a proof command")
    if proof is None and request.check_target_is_new:
        raise TicketCheckError("a new check target needs a proof command")
    _guard("test_patch", request.test_patch, _TEST_PATHS)
    _guard("mutation_patch", request.mutation_patch, _MUTATION_PATHS)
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
    every time, or with a mutation pass every time without it and fail every time with it.
    Patches are untrusted input, so production callers must supply a microVM backend.
    """
    preflight: _Preflight | None = None
    status, reason = TicketCheckStatus.OK, "check and proof behave as declared"
    try:
        check, proof = _validate(request)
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
        security_acceptance=bool(preflight and preflight.runs and preflight.accepted),
    )
