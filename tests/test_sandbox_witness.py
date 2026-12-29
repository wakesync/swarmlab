import contextlib
import os
import select
import signal
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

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
from swarmlab.sandbox.local import execute
from swarmlab.sandbox.protocol import TRUNCATION_MARKER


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
FAILS = (sys.executable, "-c", "raise SystemExit(1)")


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
@pytest.mark.parametrize("code", [0, 3])
def test_mutant_with_cut_output_is_inconclusive(
    pinned: tuple[Path, ProblemSpec, Attempt], stream: str, code: int
) -> None:
    script = f"import sys; sys.{stream}.write('x' * (2 << 20)); sys.exit({code})"
    receipt = challenge(pinned, Jailed(), FAILS, (sys.executable, "-c", script))
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert receipt.failure_reason is not None and "#1 output was cut" in receipt.failure_reason


@pytest.mark.parametrize("run", [1, 2])
def test_guest_truncation_marker_never_scores(
    pinned: tuple[Path, ProblemSpec, Attempt], run: int
) -> None:
    def edit(index: int, out: ExecutionOutput) -> ExecutionOutput:
        return replace(out, stderr=f"\n{TRUNCATION_MARKER}\n") if index == run else out

    receipt = challenge(pinned, Jailed(edit), FAILS)
    assert receipt.verdict is (Verdict.FAIL if run == 1 else Verdict.REJECTED_VACUOUS)
    assert "cut" in (receipt.failure_reason or "")


@pytest.mark.parametrize("script", ["kill -9 $$", "exit 137"])
def test_killed_mutant_is_inconclusive(
    pinned: tuple[Path, ProblemSpec, Attempt], script: str
) -> None:
    receipt = challenge(pinned, Jailed(), ("/bin/sh", "-c", script))
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason is not None and "was killed" in receipt.failure_reason
    # Any other signal stays a rejection: a checker may abort on purpose.
    aborted = challenge(pinned, Jailed(), ("/bin/sh", "-c", "kill -6 $$"))
    assert aborted.verdict is Verdict.PASS
    assert aborted.evidence_level is EvidenceLevel.VERIFIED_ORACLE


def test_missing_metric_drops_the_others(pinned: tuple[Path, ProblemSpec, Attempt]) -> None:
    receipt = challenge(pinned, Jailed(), command=(sys.executable, "-c", "print('{\"other\":3}')"))
    assert receipt.verdict is Verdict.ERROR
    assert receipt.metric_value is None and receipt.metrics == {}


# Process groups ---------------------------------------------------------------

# The leader and a child share the write end of a FIFO, so end of file proves both are gone.
SPAWN = """import os, subprocess, sys, time
fd = os.open({fifo!r}, os.O_WRONLY)
child = subprocess.Popen(["sleep", "60"], pass_fds=[fd], stdin=-3, stdout={out}, stderr=-3)
os.write(fd, b"%d %d\\n" % (os.getpid(), child.pid))
"""


class Family:
    def __init__(self, root: Path) -> None:
        self.fifo = root / "alive"
        os.mkfifo(self.fifo)
        self.fd = os.open(self.fifo, os.O_RDONLY | os.O_NONBLOCK)
        self.pids: list[int] = []

    def script(self, tail: str = "", *, hold: bool = False) -> tuple[str, ...]:
        body = SPAWN.format(fifo=str(self.fifo), out="None" if hold else "-3")
        return (sys.executable, "-c", body + tail)

    def started(self, seconds: float = 20) -> bool:
        """Wait until the PIDs were written."""
        if not self.pids and select.select([self.fd], [], [], seconds)[0]:
            self.pids = [int(pid) for pid in os.read(self.fd, 64).split()]
        return bool(self.pids)

    def gone(self, seconds: float = 5) -> bool:
        assert self.started()
        return bool(select.select([self.fd], [], [], seconds)[0]) and not os.read(self.fd, 1)

    def close(self) -> None:
        if self.started(0) and not self.gone(0):
            for pid in self.pids:  # still ours: the FIFO shows that one of them lives
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        os.close(self.fd)


@pytest.fixture
def family(tmp_path: Path) -> Iterator[Family]:
    made = Family(tmp_path)
    yield made
    made.close()


class Stop(Exception):
    pass


@contextlib.contextmanager
def interrupted(family: Family, error: type[BaseException]) -> Iterator[None]:
    """Raise ``error`` in this thread by a real signal once the family has started."""

    def handler(_sig: int, _frame: object) -> None:
        raise error

    main = threading.get_ident()

    def send() -> None:
        if family.started():
            signal.pthread_kill(main, signal.SIGUSR1)

    before = signal.signal(signal.SIGUSR1, handler)
    sender = threading.Thread(target=send)
    try:
        with pytest.raises(error):
            sender.start()
            yield
    finally:
        sender.join()
        signal.signal(signal.SIGUSR1, before)


def local(root: Path, command: tuple[str, ...], timeout: int = 30) -> ExecutionOutput:
    return LocalProcessBackend("fixture").run(ExecutionRequest(root, command, timeout, {}))


@pytest.mark.slow
@pytest.mark.parametrize("code", [0, 3])
def test_survivor_of_a_normal_exit_is_killed(tmp_path: Path, family: Family, code: int) -> None:
    out = local(tmp_path, family.script(f"sys.exit({code})"))
    assert (out.returncode, out.timed_out) == (code, False)
    assert family.gone()


@pytest.mark.slow
def test_timeout_kills_the_group(tmp_path: Path, family: Family) -> None:
    out = local(tmp_path, family.script("time.sleep(60)"), 2)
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
        local(tmp_path, family.script("time.sleep(60)"))
    assert family.gone()


@pytest.mark.slow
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
def test_platform_without_waitid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.killpg
    signalled: list[int] = []

    def record(pid: int, sig: int) -> None:
        signalled.append(pid)
        real(pid, sig)

    monkeypatch.setattr(os, "killpg", record)
    monkeypatch.delattr(os, "waitid")
    assert local(tmp_path, ("true",)).returncode == 0
    assert signalled == []  # the leader was reaped, so its group ID is off limits
    assert local(tmp_path, ("sleep", "60"), 1).timed_out
    assert len(signalled) == 1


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
    receipt = challenge(pinned, docker.answer(script), ("MUTANT",))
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
@pytest.mark.parametrize("rm", ["exit 0", "exit 1"])
def test_docker_interrupt_removes_the_container_once(
    tmp_path: Path, docker: FakeDocker, family: Family, rm: str
) -> None:
    run = f"echo $$ $$ > {family.fifo}; exec sleep 60 3> {family.fifo}"
    backend = docker.answer(run, rm, "exit 1")
    with interrupted(family, KeyboardInterrupt):
        backend.run(ExecutionRequest(tmp_path, ("true",), 30, {}))
    assert family.gone()
    assert docker.calls().count("rm") == 1
