import contextlib
import gc
import hashlib
import operator
import os
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Generator, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from swarmlab.contracts.fp2 import fp2_rejection_reason
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
)
from swarmlab.core.sandbox_witness import Attempt as State
from swarmlab.core.sandbox_witness import Run, attempt_step
from swarmlab.sandbox import (
    AntiVacuityConfig,
    DockerBackend,
    ExecutionBackend,
    ExecutionOutput,
    ExecutionRequest,
    LocalProcessBackend,
    OpenSwarmBackend,
    Witness,
    build_docker_command,
    render_openswarm_spec,
    verify_attempt,
    verify_receipt_integrity,
)
from swarmlab.sandbox import docker as docker_module
from swarmlab.sandbox import local as local_module
from swarmlab.sandbox.local import execute
from swarmlab.sandbox.protocol import TRUNCATION_MARKER
from swarmlab.sandbox.scan import ScanError
from witness_signing import ACCEPT, CHECKER_FAILURES, FLAG, REJECT, broken_checker, checker


def test_replay(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=tmp_path, text=True).strip()

    git("init", "-q")
    (tmp_path / "value").write_text("0\n")
    (tmp_path / "check.py").write_text(
        "import json,pathlib\nassert not pathlib.Path('.git').exists()\nprint(json.dumps({'score':int(pathlib.Path('value').read_text()),'other':3}))\n"
    )
    (tmp_path / ".gitattributes").write_text("value export-ignore\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
    sha = git("rev-parse", "HEAD")
    spec = VerifierSpec(
        command=(sys.executable, "check.py"),
        timeout_seconds=3,
        direction=MetricDirection.MAXIMIZE,
        metric_key="score",
    )
    problem = ProblemSpec(
        problem_id="test",
        title="test",
        description="test",
        repo_url="fixture",
        base_sha=sha,
        allowed_paths=("value",),
        verifier=spec,
    )
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id="test",
        base_sha=sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="increment",
        patch_diff="--- a/value\n+++ b/value\n@@ -1 +1 @@\n-0\n+1\n",
        created_at=datetime.now(UTC),
    )
    (tmp_path / "value").write_text("99\n")
    backend = LocalProcessBackend("trusted fixture")
    receipt = verify_attempt(problem, attempt, tmp_path, backend)
    assert (
        receipt.verdict == Verdict.PASS
        and receipt.metrics == {"score": 1, "other": 3}
        # Unsandboxed local PASS is capped below the oracle level.
        and receipt.evidence_level == EvidenceLevel.LIMITED
    )
    assert verify_receipt_integrity(receipt) and not verify_receipt_integrity(
        receipt.model_copy(update={"metric_value": 99})
    )
    assert verify_attempt(problem, attempt, tmp_path, backend).receipt_id == receipt.receipt_id
    assert Witness.verify(problem, attempt, tmp_path, backend).receipt_id == receipt.receipt_id
    for script, outcome in [
        ("pass", Verdict.PASS),
        ("raise SystemExit(1)", Verdict.FAIL),
        ("import time;time.sleep(10)", Verdict.TIMEOUT),
    ]:
        updated = spec.model_copy(
            update={
                "command": (sys.executable, "-c", script),
                "timeout_seconds": 1,
                "parse_mode": "exit_code",
            }
        )
        graded = verify_attempt(
            problem.model_copy(update={"verifier": updated}), attempt, tmp_path, backend
        )
        assert graded.verdict == outcome
        expected = EvidenceLevel.LIMITED if outcome is Verdict.PASS else EvidenceLevel.UNTESTED
        assert graded.evidence_level == expected
    wide = problem.model_copy(update={"allowed_paths": ("*",)})
    target = attempt.model_copy(
        update={"patch_diff": attempt.patch_diff.replace("value", "check.py")}
    )
    assert verify_attempt(wide, target, tmp_path, backend).verdict == Verdict.REJECTED_HOSTILE
    spoof = spec.model_copy(
        update={"command": (sys.executable, "-c", """print('{"score":0}');print('{"score":9}')""")}
    )
    assert (
        verify_attempt(
            problem.model_copy(update={"verifier": spoof}), attempt, tmp_path, backend
        ).verdict
        == Verdict.ERROR
    )
    short = {"base_sha": sha[:12]}
    assert (
        verify_attempt(
            problem.model_copy(update=short), attempt.model_copy(update=short), tmp_path, backend
        ).verdict
        == Verdict.ERROR
    )
    broken = attempt.model_copy(update={"patch_diff": attempt.patch_diff.replace("-0", "-9")})
    assert verify_attempt(problem, broken, tmp_path, backend).verdict == Verdict.ERROR
    hostile = attempt.model_copy(
        update={"patch_diff": attempt.patch_diff.replace("value", "../other")}
    )
    assert (
        verify_attempt(problem, hostile, tmp_path / "absent", backend).verdict
        == Verdict.REJECTED_HOSTILE
    )


def test_backends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req = ExecutionRequest(tmp_path, ("true",), 3, {})
    cmd = build_docker_command(req)
    assert {
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--memory=2g",
        "--memory-swap=2g",
        "--user=65532:65532",
        "--cpus=2",
        "/tmp:rw,noexec,nosuid,size=256m",
    } <= set(cmd)
    assert tomllib.loads(render_openswarm_spec(req))["sandbox"]["kind"] == "firecracker"
    monkeypatch.setenv("PATH", "")
    backend = OpenSwarmBackend()
    assert not backend.is_available()
    with pytest.raises(RuntimeError):
        backend.run(req)


# Hostile mutants and receipts through verify_attempt ---------------------------

SCORE = (sys.executable, "-c", "print('{\"score\":1}')")


class Jailed:
    """Reports a security-accepted Firecracker run and keeps every field of the real one."""

    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance = True

    def __init__(self, edit: Callable[[int, ExecutionOutput], ExecutionOutput] | None = None):
        self.edit = edit
        self.commands: list[tuple[str, ...]] = []

    def is_available(self) -> bool:
        return True

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        self.commands.append(request.command)
        out = replace(
            execute(request, request.command, SandboxKind.LOCAL_PROCESS, "double", "host"),
            sandbox_kind=self.sandbox_kind,
            security_acceptance=True,
            allow_unsandboxed_reason=None,
        )
        return self.edit(len(self.commands), out) if self.edit else out


@pytest.fixture
def pinned(tmp_path: Path) -> tuple[Path, ProblemSpec, Attempt]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        user = ("-c", "user.name=Test", "-c", "user.email=test@example.org")
        return subprocess.check_output(("git", *user, *args), cwd=repo, text=True).strip()

    git("init", "-q")
    (repo / "value").write_text("0\n")
    git("add", ".")
    git("commit", "-qm", "fixture")
    problem = ProblemSpec(
        problem_id="test",
        title="test",
        description="test",
        repo_url="fixture",
        base_sha=git("rev-parse", "HEAD"),
        allowed_paths=("value",),
        verifier=VerifierSpec(
            command=SCORE,
            timeout_seconds=30,
            direction=MetricDirection.MAXIMIZE,
            metric_key="score",
        ),
    )
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id="test",
        base_sha=problem.base_sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="increment",
        patch_diff="--- a/value\n+++ b/value\n@@ -1 +1 @@\n-0\n+1\n",
        created_at=datetime.now(UTC),
    )
    return repo, problem, attempt


def challenge(
    pinned: tuple[Path, ProblemSpec, Attempt],
    backend: ExecutionBackend,
    *mutants: tuple[str, ...],
    command: tuple[str, ...] = SCORE,
) -> VerificationReceipt:
    repo, problem, attempt = pinned
    verifier = problem.verifier.model_copy(update={"command": command})
    receipt = verify_attempt(
        problem.model_copy(update={"verifier": verifier}),
        attempt,
        repo,
        backend,
        anti_vacuity=AntiVacuityConfig(hostile_commands=mutants),
    )
    assert verify_receipt_integrity(receipt)
    return receipt


@pytest.mark.slow
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("code", [0, 1, 3, 42])
def test_mutant_with_cut_output_is_inconclusive(
    pinned: tuple[Path, ProblemSpec, Attempt], stream: str, code: int
) -> None:
    script = f"import sys; sys.{stream}.write('x' * (2 << 20)); sys.exit({code})"
    receipt = challenge(pinned, Jailed(), REJECT, checker(script))
    assert receipt.verdict is Verdict.ERROR
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert receipt.failure_reason is not None and "#1 output was cut" in receipt.failure_reason


@pytest.mark.parametrize("run", [1, 2])
def test_guest_truncation_marker_never_scores(
    pinned: tuple[Path, ProblemSpec, Attempt], run: int
) -> None:
    def edit(index: int, out: ExecutionOutput) -> ExecutionOutput:
        return replace(out, stderr=f"\n{TRUNCATION_MARKER}\n") if index == run else out

    receipt = challenge(pinned, Jailed(edit), REJECT)
    assert receipt.verdict is (Verdict.FAIL if run == 1 else Verdict.ERROR)
    assert "cut" in (receipt.failure_reason or "")


@pytest.mark.parametrize("script", ["kill -9 $$", "exit 137"])
def test_killed_mutant_is_inconclusive(
    pinned: tuple[Path, ProblemSpec, Attempt], script: str
) -> None:
    receipt = challenge(pinned, Jailed(), broken_checker(script))
    assert receipt.verdict is Verdict.ERROR
    assert receipt.failure_reason is not None and "was killed" in receipt.failure_reason
    aborted = challenge(pinned, Jailed(), broken_checker("kill -6 $$"))
    assert aborted.verdict is Verdict.ERROR
    assert aborted.evidence_level is EvidenceLevel.UNTESTED


@pytest.mark.slow
def test_checker_failure_is_not_proof(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    for script in CHECKER_FAILURES:
        backend = Jailed()
        broken = broken_checker(script)
        r = challenge(pinned, backend, REJECT, broken, ACCEPT)
        assert r.verdict is Verdict.ERROR, (script, r.failure_reason)
        assert (
            r.evidence_level is EvidenceLevel.UNTESTED and not r.metrics and r.metric_value is None
        )
        assert "hostile mutant #1" in (r.failure_reason or "")
        assert backend.commands == [SCORE, REJECT, broken]


@pytest.mark.parametrize("field", ["timed_out", "truncated"])
@pytest.mark.parametrize("command", [REJECT, ACCEPT])
def test_record_cannot_override_incomplete_run(
    pinned: tuple[Path, ProblemSpec, Attempt], field: str, command: tuple[str, ...]
) -> None:
    def edit(index: int, out: ExecutionOutput) -> ExecutionOutput:
        if index == 1:
            return out
        return replace(out, timed_out=field == "timed_out", truncated=field == "truncated")

    receipt = challenge(pinned, Jailed(edit), command)
    assert receipt.verdict is Verdict.ERROR and receipt.evidence_level is EvidenceLevel.UNTESTED


def test_missing_metric_drops_the_others(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    receipt = challenge(pinned, Jailed(), command=(sys.executable, "-c", "print('{\"other\":3}')"))
    assert receipt.verdict is Verdict.ERROR
    assert receipt.metric_value is None and receipt.metrics == {}


# Process groups ---------------------------------------------------------------

# Without waitid a normal exit reaps the leader first, and then nobody signals its group.
# test_platform_without_waitid covers what holds there.
needs_waitid = pytest.mark.skipif(not hasattr(os, "waitid"), reason="needs os.waitid")

# The leader and a child share the write end of one FIFO, so end of file proves both are gone.
# Both wait on a second FIFO and end when the test closes it. No test signals a PID: the
# leader may be reaped already, and its number may belong to someone else.
SPAWN = """import os, select, subprocess, sys
alive = os.open({alive!r}, os.O_WRONLY)
release = os.open({release!r}, os.O_RDONLY | os.O_NONBLOCK)
def wait():
    select.select([release], [], [], 60)
child = subprocess.Popen(
    [sys.executable, "-c", "import select; select.select([%d], [], [], 60)" % release],
    pass_fds=[alive, release], stdin=-3, stdout={out}, stderr=-3,
)
os.write(alive, b"up")
"""


class Family:
    def __init__(self, root: Path) -> None:
        self.paths = root / "alive", root / "release"
        for path in self.paths:
            os.mkfifo(path)
        self.alive = os.open(self.paths[0], os.O_RDONLY | os.O_NONBLOCK)
        self.held = [os.open(self.paths[1], os.O_RDWR)]
        self.up = False

    def script(self, tail: str = "", *, hold: bool = False) -> tuple[str, ...]:
        alive, release = map(str, self.paths)
        body = SPAWN.format(alive=alive, release=release, out="None" if hold else "-3")
        return (sys.executable, "-c", body + tail)

    def started(self, seconds: float = 20) -> bool:
        if not self.up and select.select([self.alive], [], [], seconds)[0]:
            self.up = os.read(self.alive, 2) == b"up"
        return self.up

    def gone(self, seconds: float = 5) -> bool:
        assert self.started()
        return bool(select.select([self.alive], [], [], seconds)[0]) and not os.read(self.alive, 1)

    def release(self) -> None:
        while self.held:
            os.close(self.held.pop())

    def close(self) -> None:
        self.release()
        try:
            assert not self.started(0) or self.gone(20)
        finally:
            os.close(self.alive)


@pytest.fixture
def family(tmp_path: Path) -> Iterator[Family]:
    made = Family(tmp_path)
    try:
        yield made
    finally:
        made.close()


class Stop(Exception):
    pass


@contextlib.contextmanager
def automatic_gc(enabled: bool) -> Generator[None]:
    """Switch automatic garbage collection on or off, then restore the earlier state."""
    before = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        yield
    finally:
        (gc.enable if before else gc.disable)()


@contextlib.contextmanager
def interrupted(
    family: Family, error: type[BaseException], notes: list[str] | None = None
) -> Generator[None]:
    """Raise ``error`` in this thread by a real signal once the family has started.

    Python ignores an exception raised inside a GC callback, and Hypothesis installs one. So
    automatic collection is off while the handler is installed, or the interrupt could be lost.
    """

    def handler(_sig: int, _frame: object) -> None:
        raise error

    main = threading.get_ident()

    def send() -> None:
        if family.started():
            signal.pthread_kill(main, signal.SIGUSR1)

    sender = threading.Thread(target=send)
    with automatic_gc(False):
        before = signal.signal(signal.SIGUSR1, handler)
        try:
            with pytest.raises(error) as caught:
                sender.start()
                yield
            assert getattr(caught.value, "__notes__", []) == (notes or [])
        finally:
            try:
                sender.join()  # a late signal can raise here
            finally:
                signal.signal(signal.SIGUSR1, before)


def test_interrupt_is_not_lost_in_a_gc_callback(family: Family) -> None:
    alive = os.open(family.paths[0], os.O_WRONLY)
    announced: list[str] = []

    def announce(source: str) -> None:
        if not announced:
            announced.append(source)
            os.write(alive, b"up")
            time.sleep(2)  # the signal arrives here

    def callback(_phase: str, _info: dict[str, int]) -> None:
        announce("gc")

    with automatic_gc(True):
        try:
            with interrupted(family, Stop):
                gc.callbacks.append(callback)
                junk: list[list[int]] = [[] for _ in range(100_000)]  # enough for a collection
                announce(f"body {len(junk)}")
        finally:
            gc.callbacks.remove(callback)
            os.close(alive)
    assert announced == ["body 100000"]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("late", [True, False])
def test_interrupted_restores_gc_and_handler_when_the_body_fails(
    family: Family, monkeypatch: pytest.MonkeyPatch, enabled: bool, late: bool
) -> None:
    alive = [os.open(family.paths[0], os.O_WRONLY)]
    join = threading.Thread.join

    def joining(thread: threading.Thread, timeout: float | None = None) -> None:
        if late:
            os.write(alive[0], b"up")  # the signal arrives before the join returns
        else:
            os.close(alive.pop())  # end of file: the sender sends nothing
        join(thread, timeout)

    handler = signal.getsignal(signal.SIGUSR1)
    try:
        with automatic_gc(enabled):
            with monkeypatch.context() as patch:
                patch.setattr(threading.Thread, "join", joining)
                with pytest.raises(Stop if late else ValueError), interrupted(family, Stop):
                    assert not gc.isenabled()
                    raise ValueError
            assert gc.isenabled() is enabled
        assert signal.getsignal(signal.SIGUSR1) is handler
    finally:
        for fd in alive:
            os.close(fd)


def local(root: Path, command: tuple[str, ...], timeout: int = 30) -> ExecutionOutput:
    return LocalProcessBackend("fixture").run(ExecutionRequest(root, command, timeout, {}))


@pytest.mark.slow
@pytest.mark.parametrize("code", [0, 3])
@needs_waitid
def test_survivor_of_a_normal_exit_is_killed(tmp_path: Path, family: Family, code: int) -> None:
    out = local(tmp_path, family.script(f"sys.exit({code})"))
    assert (out.returncode, out.timed_out) == (code, False)
    assert family.gone()


@pytest.mark.slow
def test_timeout_kills_the_group(tmp_path: Path, family: Family) -> None:
    out = local(tmp_path, family.script("wait()"), 2)
    assert (out.returncode, out.timed_out) == (-signal.SIGKILL, True)
    assert family.gone()


@pytest.mark.slow
def test_held_pipe_is_a_timeout_even_after_exit_zero(tmp_path: Path, family: Family) -> None:
    out = local(tmp_path, family.script(hold=True), 2)
    assert (out.returncode, out.timed_out) == (0, True)
    assert family.gone()


@pytest.mark.slow
@pytest.mark.parametrize("error", [KeyboardInterrupt, Stop])
def test_interrupt_kills_the_group(
    tmp_path: Path, family: Family, error: type[BaseException]
) -> None:
    with interrupted(family, error):
        local(tmp_path, family.script("wait()"))
    assert family.gone()


@pytest.mark.slow
@needs_waitid
def test_group_is_never_signalled_after_the_leader_was_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.killpg
    signalled: list[int] = []

    def checked(pid: int, sig: int) -> None:
        # ChildProcessError here means that the group ID was already free for reuse.
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        signalled.append(sig)
        real(pid, sig)

    monkeypatch.setattr(os, "killpg", checked)
    assert local(tmp_path, ("true",)).returncode == 0
    assert local(tmp_path, ("sleep", "60"), 1).timed_out
    assert signalled == [signal.SIGKILL] * 2


@pytest.mark.slow
def test_platform_without_waitid(
    tmp_path: Path, family: Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.killpg
    signalled: list[int] = []

    def record(pid: int, sig: int) -> None:
        signalled.append(pid)
        real(pid, sig)

    monkeypatch.setattr(os, "killpg", record)
    monkeypatch.delattr(os, "waitid", raising=False)
    try:
        assert local(tmp_path, family.script()).returncode == 0
        assert signalled == []  # the leader was reaped, so its group ID is off limits
        assert not family.gone(0)  # the documented limit
    finally:
        family.release()
    assert family.gone()  # the survivor ended by itself
    assert local(tmp_path, ("sleep", "60"), 1).timed_out
    assert len(signalled) == 1


@pytest.mark.slow
def test_interrupt_without_waitid_kills_the_group(
    tmp_path: Path, family: Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "waitid", raising=False)
    with interrupted(family, KeyboardInterrupt):
        local(tmp_path, family.script("wait()"))
    assert family.gone()


# Docker with a fake client -----------------------------------------------------


class FakeDocker:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bin = root / "bin"
        self.bin.mkdir()
        self.log = root / "docker.log"
        monkeypatch.setattr(os, "defpath", f"{self.bin}:{os.defpath}")
        monkeypatch.setattr(docker_module, "_CLIENT_SECONDS", 1, raising=False)

    def answer(self, run: str, rm: str = "exit 0", ls: str = "exit 0") -> DockerBackend:
        path = self.bin / "docker"
        path.write_text(
            f'#!/bin/sh\necho "$*" >> {self.log}\n'
            f'case "$1" in\nrun) {run} ;;\nrm) {rm} ;;\ncontainer) {ls} ;;\nesac\n'
        )
        path.chmod(0o755)
        return DockerBackend("img")

    def calls(self) -> list[str]:
        lines = [line.split() for line in self.log.read_text().splitlines()]
        name = ""
        for line in lines:
            if line[0] == "run":
                name = line[line.index("--name") + 1]
            elif line[0] == "rm":
                assert line[1:] == ["--force", name]
            else:
                assert line[-1] == "name=" + name
        return [line[0] for line in lines]


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    return FakeDocker(tmp_path, monkeypatch)


RUN_SCORE = """echo '{"score":1}'"""


def test_docker_that_exits_normally_needs_no_removal(tmp_path: Path, docker: FakeDocker) -> None:
    for code in (0, 1, 126, 137):
        out = docker.answer(f"exit {code}").run(ExecutionRequest(tmp_path, ("true",), 30, {}))
        assert (out.returncode, out.timed_out) == (code, False)
    assert docker.calls() == ["run"] * 4


@pytest.mark.parametrize("run", ["exit 125", "kill -9 $$"])
@pytest.mark.parametrize("mutant", [False, True])
def test_docker_run_without_an_outcome_is_an_error(
    pinned: tuple[Path, ProblemSpec, Attempt], docker: FakeDocker, run: str, mutant: bool
) -> None:
    script = f'case "$*" in *MUTANT*) {run} ;; *) {RUN_SCORE} ;; esac' if mutant else run
    receipt = challenge(pinned, docker.answer(script), ("MUTANT", FLAG))
    assert receipt.verdict is Verdict.ERROR
    assert receipt.failure_reason == "replay error: RuntimeError"
    assert receipt.metrics == {}
    assert docker.calls() == ["run"] * (2 if mutant else 1) + ["rm"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("rm", "ls", "clean"),
    [
        ("exit 0", "exit 1", True),
        ("exit 1", "exit 0", True),
        ("exec sleep 60", "exit 0", True),
        ("exit 1", "echo 0123456789ab", False),
        # A daemon that does not answer has not said that the container is gone.
        ("exit 1", "echo 'Cannot connect to the Docker daemon' >&2; exit 1", False),
        ("exec sleep 60", "exec sleep 60", False),
    ],
)
def test_docker_timeout_needs_a_confirmed_removal(
    pinned: tuple[Path, ProblemSpec, Attempt], docker: FakeDocker, rm: str, ls: str, clean: bool
) -> None:
    repo, problem, attempt = pinned
    verifier = problem.verifier.model_copy(update={"timeout_seconds": 1})
    receipt = verify_attempt(
        problem.model_copy(update={"verifier": verifier}),
        attempt,
        repo,
        docker.answer("exec sleep 60", rm, ls),
    )
    assert receipt.verdict is (Verdict.TIMEOUT if clean else Verdict.ERROR)
    calls = docker.calls()
    assert calls[:2] == ["run", "rm"]
    assert ("container" in calls) == (rm != "exit 0")


@pytest.mark.slow
@pytest.mark.parametrize("code", [0, 3])
@pytest.mark.parametrize("confirmed", [True, False])
def test_docker_timeout_removes_the_container_even_if_the_client_exited(
    tmp_path: Path, docker: FakeDocker, family: Family, code: int, confirmed: bool
) -> None:
    # The client reports a known code, but its child holds the pipes until the deadline.
    client = "exec " + shlex.join(family.script(f"sys.exit({code})", hold=True))
    backend = docker.answer(client, "exit 0" if confirmed else "exit 1", "exit 1")
    request = ExecutionRequest(tmp_path, ("true",), 3, {})
    if confirmed:
        out = backend.run(request)
        assert (out.returncode, out.timed_out) == (code, True)
        assert docker.calls() == ["run", "rm"]
    else:
        with pytest.raises(RuntimeError, match="not confirmed"):
            backend.run(request)
        assert docker.calls() == ["run", "rm", "container"]
    assert family.gone()


@pytest.mark.slow
@pytest.mark.parametrize("rm", ["exit 0", "exit 1"])
def test_docker_interrupt_removes_the_container_once(
    tmp_path: Path, docker: FakeDocker, family: Family, rm: str
) -> None:
    run = "exec " + shlex.join(family.script("wait()"))
    backend = docker.answer(run, rm, "exit 1")
    notes = ["container removal not confirmed"] if rm == "exit 1" else []
    with interrupted(family, KeyboardInterrupt, notes):
        backend.run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert family.gone()
    assert docker.calls().count("rm") == 1


# Decisions of core.sandbox_witness, seen through the running code --------------


def test_receipt_names_the_patch_that_ran(
    pinned: tuple[Path, ProblemSpec, Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    show = (sys.executable, "-c", "print('{\"score\":%s}' % open('value').read().strip())")
    receipt = challenge(pinned, Jailed(), command=show)
    assert receipt.metric_value == 1.0
    assert receipt.patch_sha256 == hashlib.sha256(pinned[2].patch_diff.encode()).hexdigest()

    def swap(fn: Callable[..., object], *args: object) -> object:
        # Another patch reaches git apply; both are valid on this base.
        return fn(*(a.replace(b"+1", b"+7") if isinstance(a, bytes) else a for a in args))

    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", swap)
    backend = Jailed()
    receipt = challenge(pinned, backend, command=show)
    assert receipt.verdict is Verdict.ERROR and backend.commands == []
    assert receipt.failure_reason == "replay error: another patch was applied"


def test_first_failure_decides(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    repo, problem, attempt = pinned
    lost = attempt.model_copy(update={"base_sha": "1" * 40})
    outside = attempt.patch_diff.replace("value", "other")
    stale = attempt.patch_diff.replace("-0", "-7")
    for patch, verdict, reason in (
        (outside, Verdict.REJECTED_HOSTILE, "outside allowed paths"),
        (stale, Verdict.ERROR, "replay error: ValueError"),  # the base, not git apply
    ):
        backend = Jailed()
        both = lost.model_copy(update={"patch_diff": patch})
        receipt = verify_attempt(problem, both, repo, backend)
        assert (receipt.verdict, receipt.failure_reason) == (verdict, reason)
        assert backend.commands == []


def test_scan_failure_after_apply_is_an_error(
    pinned: tuple[Path, ProblemSpec, Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def second_fails(fn: Callable[..., object], *args: object) -> object:
        calls.append(fn.__name__)
        if len(calls) == 2:
            raise ScanError("scan broke")
        return fn(*args)

    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", second_fails)
    backend = Jailed()
    receipt = challenge(pinned, backend)
    assert (receipt.verdict, receipt.failure_reason) == (Verdict.ERROR, "scan broke")
    assert calls == ["_static_checks", "_apply_checks"] and backend.commands == []


def test_every_mutant_must_be_proven_even_for_unsigned_pass(
    pinned: tuple[Path, ProblemSpec, Attempt],
) -> None:
    for mutants, level in (
        ((), EvidenceLevel.LIMITED),
        ((REJECT,) * 2, EvidenceLevel.LIMITED),
    ):
        backend = Jailed()
        receipt = challenge(pinned, backend, *mutants)
        assert receipt.verdict is Verdict.PASS and receipt.evidence_level is level
        assert len(backend.commands) == 1 + len(mutants)
    assert challenge(pinned, LocalProcessBackend("fixture"), REJECT).evidence_level is (
        EvidenceLevel.LIMITED
    )


@pytest.mark.parametrize(
    "ceiling", [EvidenceLevel.VERIFIED_ORACLE, EvidenceLevel.LIMITED, EvidenceLevel.EXPLORATORY]
)
def test_evidence_needs_both_the_reducer_and_the_ceiling(
    pinned: tuple[Path, ProblemSpec, Attempt],
    monkeypatch: pytest.MonkeyPatch,
    ceiling: EvidenceLevel,
) -> None:
    def fixed(*_args: object) -> EvidenceLevel:
        return ceiling

    monkeypatch.setattr("swarmlab.sandbox.witness.max_evidence_level", fixed)
    weak = challenge(pinned, LocalProcessBackend("fixture"), REJECT)
    strong = challenge(pinned, Jailed(), REJECT)
    assert weak.verdict is Verdict.PASS and strong.verdict is Verdict.PASS
    expected = min(ceiling, EvidenceLevel.LIMITED)
    assert weak.evidence_level is expected
    assert strong.evidence_level is expected


def test_primary_output_is_judged_before_a_refused_mutant(
    pinned: tuple[Path, ProblemSpec, Attempt],
) -> None:
    repo, problem, attempt = pinned
    config = AntiVacuityConfig(expected_targets=("T",), hostile_commands=(ACCEPT, REJECT))
    backend = Jailed()
    receipt = verify_attempt(problem, attempt, repo, backend, anti_vacuity=config)
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason == "anti-vacuity: expected target T missing"
    assert backend.commands == [SCORE, ACCEPT]  # stops at the first refused mutant


@pytest.mark.slow
def test_primary_timeout_and_cut_are_not_passes(
    pinned: tuple[Path, ProblemSpec, Attempt], tmp_path: Path
) -> None:
    def late(_index: int, out: ExecutionOutput) -> ExecutionOutput:
        return replace(out, timed_out=True)

    assert challenge(pinned, Jailed(late), REJECT).verdict is Verdict.TIMEOUT
    big = (sys.executable, "-c", "print('x' * (2 << 20))")
    assert challenge(pinned, Jailed(), command=big).verdict is Verdict.FAIL
    out = local(tmp_path, big)
    assert (out.returncode, out.truncated, len(out.stdout)) == (1, True, 1 << 20)


@pytest.mark.slow
@needs_waitid
def test_interrupt_during_cleanup_still_stops_the_group(
    tmp_path: Path, family: Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.killpg
    calls: list[int] = []

    def once(pid: int, sig: int) -> None:
        calls.append(sig)
        if len(calls) == 1:
            raise KeyboardInterrupt
        real(pid, sig)

    monkeypatch.setattr(os, "killpg", once)
    with pytest.raises(KeyboardInterrupt):
        local(tmp_path, family.script())
    assert family.gone() and len(calls) == 2


@pytest.mark.slow
@pytest.mark.parametrize("waitid", [True, False])
def test_leader_that_cannot_be_reaped_gives_no_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waitid: bool
) -> None:
    started: list[subprocess.Popen[bytes]] = []
    real = subprocess.Popen[bytes].wait
    waits: list[float | None] = []

    def stuck(self: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        started.append(self)
        waits.append(timeout)
        raise subprocess.TimeoutExpired("stuck", timeout or 0)

    monkeypatch.setattr(subprocess.Popen, "wait", stuck)
    if not waitid:
        monkeypatch.delattr(os, "waitid", raising=False)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            local(tmp_path, ("true",))
    finally:
        monkeypatch.undo()
        real(started[0], timeout=20)
    # Two attempts to reap. Without waitid the wait for the exit comes on top.
    assert waits.count(local_module._REAP_SECONDS) == 2


def test_docker_interrupt_during_removal_is_bounded(
    tmp_path: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def interrupt(name: str, _env: dict[str, str]) -> bool:
        calls.append(name)
        raise KeyboardInterrupt

    monkeypatch.setattr(docker_module, "_remove", interrupt)
    with pytest.raises(KeyboardInterrupt):
        docker.answer("exit 125").run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert len(calls) == 2


def test_spawn_failure_needs_no_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_pid: int, _sig: int) -> None:
        raise AssertionError("nothing was started")

    monkeypatch.setattr(os, "killpg", refuse)
    with pytest.raises(FileNotFoundError):
        local(tmp_path, ("/nonexistent",))


@pytest.mark.slow
def test_interrupt_between_two_steps_still_stops_the_group(
    tmp_path: Path, family: Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = local_module.execution_step

    def step(run: Run, event: str, value: str = "") -> Run:
        if event == "spawned" and family.started():
            monkeypatch.setattr(local_module, "execution_step", real)
            raise KeyboardInterrupt  # the child runs, but its state was not stored
        return real(run, event, value)

    monkeypatch.setattr(local_module, "execution_step", step)
    with pytest.raises(KeyboardInterrupt):
        local(tmp_path, family.script("wait()"))
    assert family.gone()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("lost", "code"),
    [
        *((lost, 125) for lost in ("exit", "signalled", "reaped", "removed")),
        # With a known code the interrupt is the only reason to remove the container.
        *((lost, code) for lost in ("exit", "signalled", "reaped") for code in (0, 3)),
    ],
)
@needs_waitid
def test_interrupt_after_each_step_cleans_up_and_comes_out(
    tmp_path: Path,
    docker: FakeDocker,
    family: Family,
    monkeypatch: pytest.MonkeyPatch,
    lost: str,
    code: int,
) -> None:
    original = KeyboardInterrupt(lost)
    lose(monkeypatch, lost, original)
    # The client leaves a child in its group. Code 125 says that the outcome is unknown.
    client = "exec " + shlex.join(family.script(f"sys.exit({code})"))
    with pytest.raises(KeyboardInterrupt) as caught:
        docker.answer(client).run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert caught.value is original
    assert family.gone()
    assert docker.calls() == ["run"] + ["rm"] * (2 if lost == "removed" else 1)


@pytest.mark.slow
@needs_waitid
def test_refused_execution_events_end_in_an_error(
    tmp_path: Path, family: Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = local_module.execution_step
    events: list[str] = []

    def step(run: Run, event: str, value: str = "") -> Run:
        events.append(event)
        if event not in ("spawned", "raised"):
            raise ValueError("refused " + event)
        return real(run, event, value)

    monkeypatch.setattr(local_module, "execution_step", step)
    with pytest.raises(ValueError, match="refused exit"):
        local(tmp_path, family.script())
    assert family.gone()
    assert events == ["spawned", "exit", "raised", "signalled", "raised", "reaped", "raised"]


@pytest.mark.parametrize("phase", ["bind", "apply", "primary", "mutant", "judge"])
def test_refused_attempt_event_is_an_error_receipt(
    pinned: tuple[Path, ProblemSpec, Attempt], monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    def step(s: State, event: str, value: str = "") -> State:
        if s.phase == phase and event != "raised":
            raise ValueError("refused")
        return attempt_step(s, event, value)

    monkeypatch.setattr("swarmlab.sandbox.witness.attempt_step", step)
    receipt = challenge(pinned, Jailed(), REJECT)
    assert (receipt.verdict, receipt.failure_reason) == (Verdict.ERROR, "replay error: ValueError")
    assert receipt.metric_value is None and receipt.metrics == {}
    assert receipt.evidence_level is EvidenceLevel.UNTESTED


@pytest.mark.parametrize("finished", [False, True])
def test_failed_removal_of_the_work_tree_is_never_a_pass(
    pinned: tuple[Path, ProblemSpec, Attempt], monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    class Stuck(tempfile.TemporaryDirectory[str]):
        def __exit__(self, *_: object) -> None:
            self.cleanup()
            raise OSError("cannot remove")

    def other(fn: Callable[..., object], *args: object) -> object:
        result = fn(*args)
        return "0" * 64 if isinstance(result, str) else result

    monkeypatch.setattr(tempfile, "TemporaryDirectory", Stuck)
    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", other if finished else operator.call)
    backend = Jailed()
    receipt = challenge(pinned, backend, REJECT)
    # The verdict is final before the removal only if another patch was applied.
    assert backend.commands == ([] if finished else [SCORE, REJECT])
    assert (receipt.verdict, receipt.failure_reason) == (Verdict.ERROR, "replay error: OSError")
    assert receipt.metric_value is None and receipt.metrics == {}


@pytest.mark.parametrize("bad", ["fp2", "metric"])
def test_unusable_primary_output_wins_over_a_refused_mutant(
    pinned: tuple[Path, ProblemSpec, Attempt], monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    # Missing targets: test_primary_output_is_judged_before_a_refused_mutant.
    backend = Jailed()
    if bad == "fp2":

        def invalid(*_args: object, **_kwargs: object) -> bool:
            return True

        monkeypatch.setattr("swarmlab.sandbox.witness.fp2_invalid_output", invalid)
        receipt = challenge(pinned, backend, ACCEPT)
        reason = "anti-vacuity: " + fp2_rejection_reason("test")
        assert (receipt.verdict, receipt.failure_reason) == (Verdict.REJECTED_VACUOUS, reason)
    else:
        other = (sys.executable, "-c", "print('{\"other\":3}')")
        receipt = challenge(pinned, backend, ACCEPT, command=other)
        assert receipt.verdict is Verdict.ERROR
        assert receipt.failure_reason == "replay error: ValueError"
    assert len(backend.commands) == 2  # the accepted mutant did run


def test_local_backend_runs_every_mutant(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    receipt = challenge(pinned, LocalProcessBackend("fixture"), REJECT, ACCEPT)
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason == "anti-vacuity: hostile mutant #1 was accepted (exit 0)"
    # The primary did report a score, but only a pass may carry it.
    assert receipt.metric_value is None and receipt.metrics == {}


def test_exit_code_failure_scores_zero(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    repo, problem, attempt = pinned
    update = {"command": (sys.executable, "-c", "raise SystemExit(1)"), "parse_mode": "exit_code"}
    verifier = problem.verifier.model_copy(update=update)
    receipt = verify_attempt(
        problem.model_copy(update={"verifier": verifier}), attempt, repo, Jailed()
    )
    assert receipt.verdict is Verdict.FAIL
    assert receipt.metric_value == 0.0 and receipt.metrics == {}


def test_receipt_carries_the_environment_of_the_primary(
    pinned: tuple[Path, ProblemSpec, Attempt],
) -> None:
    def label(index: int, out: ExecutionOutput) -> ExecutionOutput:
        return replace(out, environment_digest=str(index) * 64)

    receipt = challenge(pinned, Jailed(label), REJECT)
    assert receipt.verdict is Verdict.PASS and receipt.environment_digest == "1" * 64


@pytest.mark.parametrize("change", [{"base_sha": "1" * 40}, {"problem_id": "other"}])
def test_wrong_identity_is_refused_before_a_work_tree_exists(
    pinned: tuple[Path, ProblemSpec, Attempt],
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, str],
) -> None:
    repo, problem, attempt = pinned
    created: list[object] = []

    def refuse(*args: object, **_kwargs: object) -> None:
        created.append(args)
        raise OSError("no space")

    monkeypatch.setattr("swarmlab.sandbox.witness.bounded", operator.call)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", refuse)
    backend = Jailed()
    receipt = verify_attempt(problem, attempt.model_copy(update=change), repo, backend)
    assert (receipt.verdict, receipt.failure_reason) == (Verdict.ERROR, "replay error: ValueError")
    assert created == [] and backend.commands == []
    assert receipt.environment_digest == hashlib.sha256(b"not executed").hexdigest()


def lose(monkeypatch: pytest.MonkeyPatch, event: str, error: BaseException) -> None:
    """Raise ``error`` instead of storing the first ``event`` of a run."""
    real = local_module.execution_step

    def step(run: Run, seen: str, value: str = "") -> Run:
        if seen == event:
            monkeypatch.setattr(local_module, "execution_step", real)
            raise error
        return real(run, seen, value)

    monkeypatch.setattr(local_module, "execution_step", step)


def test_confirmed_removal_stays_confirmed(
    tmp_path: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [True, False]

    def remove(_name: str, _env: dict[str, str]) -> bool:
        return results.pop(0)

    original = KeyboardInterrupt()
    monkeypatch.setattr(docker_module, "_remove", remove)
    lose(monkeypatch, "removed", original)
    with pytest.raises(KeyboardInterrupt) as caught:
        docker.answer("exit 125").run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert caught.value is original and results == []
    assert not hasattr(original, "__notes__")


class Unnotable(Exception):
    def add_note(self, note: str, /) -> None:
        raise RuntimeError("no notes: " + note)


class Falsy(Exception):
    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize("original", [Unnotable(), Falsy()])
def test_original_exception_is_never_replaced(
    tmp_path: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch, original: Exception
) -> None:
    calls: list[str] = []

    def broken(name: str, _env: dict[str, str]) -> bool:
        calls.append(name)
        raise OSError("a later failure")

    monkeypatch.setattr(docker_module, "_remove", broken)
    lose(monkeypatch, "reaped", original)
    with pytest.raises(type(original)) as caught:
        docker.answer("exit 125").run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert caught.value is original and len(calls) == 1
