"""scripts/lane_check.py runs every check, fails closed and cleans up its process groups."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import swarmlab

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "lane_check.py"
STEPS = [
    "shadow-stack hygiene",
    "shadow-stack drift",
    "python -B scripts/check_spec_drift.py",
    "python -B scripts/arch_lint.py",
    "ruff check --no-cache {root}/a.py",
    "ruff format --check --no-cache {root}/a.py",
    "pyright --pythonpath {venv}/python {root}/a.py",
    "python -B -m pytest -q -o pythonpath=src -p no:cacheprovider {root}/test_a.py::test_x",
]
ARGS = ["--files", "a.py", "notes.md", "--tests", "test_a.py::test_x"]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("lane_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up by name.
    sys.modules["lane_check"] = module
    spec.loader.exec_module(module)
    return module


lane_check = _load()


class Lane:
    """A fake checkout whose tools log how they were called."""

    def __init__(self, base: Path) -> None:
        self.root = base / "repo"
        self.venv = base / "venv"
        self.log = base / "log"
        self.storage = base / "storage"
        self.root.mkdir()
        self.venv.mkdir()
        for name in ("a.py", "test_a.py", "notes.md"):
            (self.root / name).touch()
        for name in ("python", "ruff", "pyright", "shadow-stack"):
            self.tool(name)

    def tool(self, name: str, then: str = "") -> None:
        path = self.venv / name
        path.write_text(
            "#!/bin/sh\n"
            f'echo "{name} $*" >> "{self.log}"\n'
            f'echo "$PYTHONDONTWRITEBYTECODE $HYPOTHESIS_STORAGE_DIRECTORY" >> "{self.storage}"\n'
            f'[ -d "$HYPOTHESIS_STORAGE_DIRECTORY" ] || exit 9\n'
            f'touch "$HYPOTHESIS_STORAGE_DIRECTORY/example"\n{then}\n'
        )
        path.chmod(0o755)

    def run(self, *args: str) -> int:
        return lane_check.main(["--venv", str(self.venv), *args], root=self.root)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lane:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    return Lane(tmp_path)


def test_pytest_imports_this_checkout() -> None:
    """An editable install of another checkout must not shadow this worktree's src/."""
    assert Path(swarmlab.__file__).resolve().is_relative_to(ROOT / "src")


@pytest.mark.parametrize("inherit", [True, False])
def test_processes_started_by_tests_import_this_checkout(
    lane: Lane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inherit: bool
) -> None:
    """Runs the real pytest, whose test starts a real interpreter in another directory."""
    other = tmp_path / "other"
    seen = tmp_path / "seen"
    for base in (lane.root / "src", other):
        (base / "swarmlab").mkdir(parents=True)
        (base / "swarmlab" / "__init__.py").touch()
    (other / "only_inherited.py").touch()
    (lane.root / "scripts").mkdir()
    for name in ("check_spec_drift.py", "arch_lint.py"):
        (lane.root / "scripts" / name).touch()
    imports = "import swarmlab" + (", only_inherited" if inherit else "")
    (lane.root / "test_a.py").write_text(
        "import subprocess, sys\n"
        "def test_x():\n"
        f"    code = {imports + '; print(swarmlab.__file__)'!r}\n"
        "    out = subprocess.check_output([sys.executable, '-c', code], cwd='/', text=True)\n"
        f"    open({str(seen)!r}, 'w').write(out)\n"
    )
    lane.tool("python", f'exec "{sys.executable}" "$@"')
    if inherit:
        monkeypatch.setenv("PYTHONPATH", str(other))
    else:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    # Relative on purpose: the child runs in another directory, so the entry must be absolute.
    monkeypatch.chdir(tmp_path)
    args = ["--venv", str(lane.venv), "--skip-shadow-stack", *ARGS]
    assert lane_check.main(args, root=Path("repo")) == 0
    assert Path(seen.read_text().strip()) == lane.root / "src" / "swarmlab" / "__init__.py"


@pytest.mark.parametrize("inherited", [None, "", "/x", f"/x{os.pathsep}/y"])
def test_source_directory_comes_first_and_inherited_entries_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inherited: str | None
) -> None:
    if inherited is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", inherited)
    # No empty entry: Python would read it as the current directory.
    expected = [str(tmp_path / "src"), *(inherited.split(os.pathsep) if inherited else [])]
    assert lane_check._child_env(tmp_path, "h")["PYTHONPATH"].split(os.pathsep) == expected


def test_runs_every_step_in_order_and_cleans_up(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    before = signal.getsignal(signal.SIGTERM)
    assert lane.run(*ARGS) == 0
    assert lane.calls() == [step.format(venv=lane.venv, root=lane.root) for step in STEPS]
    assert "lane check: PASSED" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) == before

    (seen,) = set(lane.storage.read_text().splitlines())
    flag, storage = seen.split(" ", 1)
    assert flag == "1"
    assert not Path(storage).exists()
    assert not Path(storage).is_relative_to(lane.root)
    assert sorted(p.name for p in lane.root.iterdir()) == ["a.py", "notes.md", "test_a.py"]


def test_defaults_check_everything_but_run_no_tests(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    assert lane.run("--skip-shadow-stack") == 0
    assert lane.calls() == [
        "python -B scripts/check_spec_drift.py",
        "python -B scripts/arch_lint.py",
        "ruff check --no-cache .",
        "ruff format --check --no-cache .",
        f"pyright --pythonpath {lane.venv}/python",
    ]
    out = capsys.readouterr().out
    assert out.count("SKIPPED (--skip-shadow-stack)") == 2
    assert "SKIPPED (no --tests)" in out


def test_other_file_types_never_widen_the_check(lane: Lane) -> None:
    assert lane.run("--skip-shadow-stack", "--files", "notes.md") == 0
    assert not [call for call in lane.calls() if call.startswith(("ruff", "pyright"))]


def test_missing_shadow_stack_is_reported_as_skipped(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    (lane.venv / "shadow-stack").unlink()
    assert lane.run() == 0
    assert capsys.readouterr().out.count("SKIPPED (shadow-stack not found)") == 2


@pytest.mark.parametrize("name", ["python", "ruff", "pyright", "shadow-stack"])
def test_any_failure_fails_the_run_but_later_steps_still_run(
    lane: Lane, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    lane.tool(name, "exit 3")
    assert lane.run(*ARGS) == 1
    assert len(lane.calls()) == len(STEPS)
    out = capsys.readouterr().out
    assert "FAILED (exit 3)" in out and "lane check: FAILED" in out


def test_missing_tool_fails(lane: Lane, capsys: pytest.CaptureFixture[str]) -> None:
    (lane.venv / "pyright").unlink()
    assert lane.run(*ARGS) == 1
    assert "FAILED (cannot start" in capsys.readouterr().out


def test_timeout_fails_and_kills_the_process_group(
    lane: Lane,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pid_file = tmp_path / "pid"
    lane.tool("pyright", f'sleep 60 &\necho $! > "{pid_file}"\nwait')
    monkeypatch.setattr(lane_check, "PYRIGHT_TIMEOUT_SECONDS", 1.0)
    assert lane.run(*ARGS) == 1
    assert "FAILED (timed out after 1s)" in capsys.readouterr().out
    _assert_gone(int(pid_file.read_text()))


def test_detached_child_is_outside_the_cleanup_guarantee(lane: Lane, tmp_path: Path) -> None:
    """Pins the documented limit: a child in its own session outlives its step."""
    pid_file = tmp_path / "pid"
    code = "import subprocess; print(subprocess.Popen(['sleep', '60'], start_new_session=True).pid)"
    lane.tool("ruff", f'[ -e "{pid_file}" ] || "{sys.executable}" -c "{code}" > "{pid_file}"')
    assert lane.run("--skip-shadow-stack", "--files", "a.py") == 0
    pid = int(pid_file.read_text())
    try:
        assert os.getpgid(pid) == pid
    finally:
        os.kill(pid, signal.SIGKILL)
    _assert_gone(pid)


def _assert_gone(pid: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        # A container without an init process may never reap the killed orphan.
        # The file is missing without procfs, or if the process disappears right now. Either
        # way the next os.kill decides.
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            if ") Z " in Path(f"/proc/{pid}/stat").read_text():
                return
        time.sleep(0.02)
    pytest.fail(f"process {pid} is still running")


@pytest.mark.parametrize("error", [FileNotFoundError, ProcessLookupError])
def test_assert_gone_accepts_a_process_that_disappears_between_its_checks(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    alive = [True, False]

    def kill(_pid: int, _signum: int) -> None:
        if not alive.pop(0):
            raise ProcessLookupError

    def read_text(_path: Path) -> str:
        raise error

    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(Path, "read_text", read_text)
    # This process, so that its /proc entry exists.
    _assert_gone(os.getpid())
    assert not alive


@pytest.fixture
def callable_sigint() -> Iterator[None]:
    """Installs a callable SIGINT handler, even if pytest inherited an ignored SIGINT.

    lane_check leaves an ignored SIGINT alone, so there would be no handler to call.
    """
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def _deliver(*signums: signal.Signals) -> None:
    """Calls the installed handlers like the interpreter would. No signal is sent."""
    for signum in signums:
        handler = signal.getsignal(signum)
        assert callable(handler)
        handler(signum, None)


@pytest.mark.usefixtures("callable_sigint")
@pytest.mark.parametrize(
    "signums",
    [
        (signal.SIGTERM,),
        (signal.SIGINT,),
        (signal.SIGINT, signal.SIGINT),
        (signal.SIGINT, signal.SIGTERM),
        (signal.SIGTERM, signal.SIGINT),
    ],
)
@pytest.mark.parametrize(
    "moments",
    [
        ("start",),
        ("failed start",),
        ("wait",),
        ("cleanup",),
        ("reap",),
        ("start", "cleanup", "reap"),
        ("wait", "cleanup", "reap"),
    ],
)
def test_signals_at_any_moment_never_skip_the_cleanup(
    lane: Lane,
    monkeypatch: pytest.MonkeyPatch,
    moments: tuple[str, ...],
    signums: tuple[signal.Signals, ...],
) -> None:
    """Calls the installed handlers at exact points. No process and no signal is real."""
    events: list[str] = []
    storage: list[Path] = []
    before = [signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)]
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])

    def reach(moment: str) -> None:
        events.append(moment)
        if moment in moments:
            _deliver(*signums)

    class FakePopen:
        pid = 12345
        locked = False

        def __init__(self, *_args: object, env: dict[str, str], **_kwargs: object) -> None:
            storage.append(Path(env["HYPOTHESIS_STORAGE_DIRECTORY"]))
            # A child inherits blocked and ignored signals, but not a handler.
            assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == mask
            assert callable(signal.getsignal(signal.SIGINT))
            assert callable(signal.getsignal(signal.SIGTERM))
            if "failed start" in moments:
                reach("failed start")
                raise FileNotFoundError(2, "gone")
            reach("start")

        def wait(self, timeout: float | None = None) -> int:
            # CPython 3.12 can be interrupted between taking _waitpid_lock and the try that
            # releases it. An exception from the handler would leave the lock held.
            assert not self.locked, "the real wait would hang here"
            self.locked = True
            reach("reap" if timeout is None else "wait")
            self.locked = False
            if timeout is not None and "wait" in moments:
                raise subprocess.TimeoutExpired("fake", timeout)
            return 0

    def killpg(pid: int, signum: int) -> None:
        assert (pid, signum) == (FakePopen.pid, signal.SIGKILL)
        reach("cleanup")

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(os, "killpg", killpg)
    with pytest.raises(SystemExit) as exc:
        lane.run("--skip-shadow-stack")
    # The first signal decides.
    assert exc.value.code == 128 + signums[0]
    expected = {
        "start": ["start", "cleanup", "reap"],
        "failed start": ["failed start"],
    }
    # Exactly one step was started, and its process group was killed and reaped.
    assert events == expected.get(moments[0], ["start", "wait", "cleanup", "reap"])
    assert not storage[0].exists()
    assert [signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)] == before


@pytest.mark.parametrize("finishes_after", [None, 0.25])
def test_short_waits_keep_the_timeout_of_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finishes_after: float | None
) -> None:
    """Runs on a fake clock that only advances inside the waits."""
    now = 1000.0
    waits: list[float] = []
    events: list[str] = []

    def monotonic() -> float:
        return now

    class FakePopen:
        pid = 12345

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            nonlocal now
            if timeout is None:
                events.append("reap")
                return -signal.SIGKILL
            waits.append(timeout)
            now += timeout
            if finishes_after is not None and now >= 1000.0 + finishes_after:
                return 0
            raise subprocess.TimeoutExpired("fake", timeout)

    def killpg(_pid: int, _signum: int) -> None:
        events.append("cleanup")

    monkeypatch.setattr(lane_check, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(os, "killpg", killpg)
    step = lane_check.Step("only", ("only",), timeout=1.05)
    result = lane_check._run(step, tmp_path, {}, lane_check._Termination())
    if finishes_after is None:
        assert result == "FAILED (timed out after 1.05s)"
        assert abs(sum(waits) - 1.05) < 1e-6
    else:
        assert result == "PASSED"
        assert len(waits) == 3
    assert max(waits) <= lane_check.WAIT_SLICE_SECONDS
    assert events == ["cleanup", "reap"]


def _prior_handler(_signum: int, _frame: object) -> None:
    pytest.fail("the prior handler must not be called during the run")


@pytest.mark.parametrize("prior", [_prior_handler, signal.SIG_DFL, signal.SIG_IGN])
@pytest.mark.parametrize("outcome", ["passed", "cancelled", "crashed"])
def test_prior_handlers_come_back_and_ignored_sigint_stays_ignored(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, prior: Any, outcome: str
) -> None:
    during: list[Any] = []
    changed: list[int] = []
    install = signal.signal

    def plan(*_args: object, **_kwargs: object) -> list[Any]:
        return [lane_check.Step("only", ("only",))]

    def run(*_args: object) -> str:
        during.append(signal.getsignal(signal.SIGINT))
        if outcome == "cancelled":
            _deliver(signal.SIGTERM)
        if outcome == "crashed":
            raise RuntimeError
        return "PASSED"

    def record(signum: int, handler: Any) -> Any:
        changed.append(signum)
        return install(signum, handler)

    monkeypatch.setattr(lane_check, "_plan", plan)
    monkeypatch.setattr(lane_check, "_run", run)
    before = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        install(signal.SIGINT, prior)
        install(signal.SIGTERM, _prior_handler)
        monkeypatch.setattr(signal, "signal", record)
        if outcome == "passed":
            assert lane.run() == 0
        else:
            with pytest.raises(SystemExit if outcome == "cancelled" else RuntimeError):
                lane.run()
        assert signal.getsignal(signal.SIGINT) == prior
        assert signal.getsignal(signal.SIGTERM) == _prior_handler
    finally:
        for signum, handler in before.items():
            install(signum, handler)
    term, interrupt = signal.SIGTERM, signal.SIGINT
    if prior == signal.SIG_IGN:
        assert during == [signal.SIG_IGN]
        assert changed == [term, term]
    else:
        assert callable(during[0]) and during[0] != prior
        # SIGINT last: its restored handler may raise and must not skip the other one.
        assert changed == [interrupt, term, term, interrupt]


@pytest.mark.usefixtures("callable_sigint")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_during_the_last_step_is_not_lost(
    lane: Lane,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signum: signal.Signals,
) -> None:
    def plan(*_args: object, **_kwargs: object) -> list[Any]:
        return [lane_check.Step("only", ("only",))]

    def run(*_args: object) -> str:
        _deliver(signum)
        return "PASSED"

    monkeypatch.setattr(lane_check, "_plan", plan)
    monkeypatch.setattr(lane_check, "_run", run)
    with pytest.raises(SystemExit) as exc:
        lane.run()
    assert exc.value.code == 128 + signum
    assert "lane check: PASSED" not in capsys.readouterr().out


def test_sigterm_still_cleans_up(lane: Lane, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    lane.tool("ruff", f'echo $$ > "{pid_file}.new"\nmv "{pid_file}.new" "{pid_file}"\nsleep 60')
    # The real script and root: only the tools are fake.
    proc = subprocess.Popen(
        [sys.executable, "-B", str(SCRIPT), "--venv", str(lane.venv), "--skip-shadow-stack"],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not pid_file.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        proc.terminate()
        assert proc.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        proc.kill()
        proc.wait()
    _assert_gone(int(pid_file.read_text()))
    storage = lane.storage.read_text().splitlines()[0].split(" ", 1)[1]
    assert not Path(storage).exists()


@pytest.mark.parametrize("disposition", ["SIG_DFL", "SIG_IGN"])
def test_inherited_ignored_sigchld_never_hides_a_failure(lane: Lane, disposition: str) -> None:
    """The real script inherits the disposition through exec. The default is the control."""
    lane.tool("ruff", "exit 7")
    launch = (
        "import os, signal, sys\n"
        f"signal.signal(signal.SIGCHLD, signal.{disposition})\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
    )
    script = ["-B", str(SCRIPT), "--venv", str(lane.venv), "--skip-shadow-stack"]
    done = subprocess.run(
        [sys.executable, "-c", launch, *script], capture_output=True, text=True, timeout=60
    )
    assert "lane check: PASSED" not in done.stdout
    if disposition == "SIG_IGN":
        assert done.returncode == 2
        assert "SIGCHLD is ignored" in done.stderr
        assert not lane.log.exists()
    else:
        assert done.returncode == 1
        assert done.stdout.count("FAILED (exit 7)") == 2


def test_ignored_sigchld_is_rejected_before_any_child_and_stays_ignored(
    lane: Lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    def popen(*_args: object, **_kwargs: object) -> None:
        pytest.fail("no process may be started")

    monkeypatch.setattr(subprocess, "Popen", popen)
    before = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        with pytest.raises(SystemExit) as exc:
            # Without --venv, the search for the environment would start git.
            lane_check.main([], root=lane.root)
        assert exc.value.code == 2
        assert signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGCHLD, before)


@pytest.mark.parametrize("reaper", [False, True])
def test_sigchld_reaper_in_the_same_process_never_hides_a_failure(lane: Lane, reaper: bool) -> None:
    """Runs main() in its own interpreter, so the reaper cannot reach pytest's children."""
    # The delay lets the reaper collect the exit status before the runner polls for it.
    lane.tool("ruff", "sleep 0.2\nexit 7")
    host = (
        "import contextlib, os, runpy, signal, sys\n"
        "def reap(_signum, _frame):\n"
        "    with contextlib.suppress(ChildProcessError):\n"
        "        while os.waitpid(-1, os.WNOHANG)[0]:\n"
        "            pass\n"
        f"handler = reap if {reaper} else signal.SIG_DFL\n"
        "signal.signal(signal.SIGCHLD, handler)\n"
        "sys.argv = sys.argv[1:]\n"
        "try:\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "finally:\n"
        "    assert signal.getsignal(signal.SIGCHLD) is handler\n"
        "    print('disposition unchanged')\n"
    )
    script = [str(SCRIPT), "--venv", str(lane.venv), "--skip-shadow-stack"]
    done = subprocess.run(
        [sys.executable, "-B", "-c", host, *script], capture_output=True, text=True, timeout=60
    )
    assert "lane check: PASSED" not in done.stdout
    assert "disposition unchanged" in done.stdout
    if reaper:
        assert done.returncode == 2
        assert "SIGCHLD is handled by other code" in done.stderr
        assert not lane.log.exists()
    else:
        assert done.returncode == 1
        assert done.stdout.count("FAILED (exit 7)") == 2


@pytest.mark.parametrize("disposition", [_prior_handler, None], ids=["callable", "unknown"])
def test_other_sigchld_dispositions_are_rejected_before_any_child(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, disposition: object
) -> None:
    """None is what getsignal returns for a handler that was not installed from Python."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("no process may be started and no signal state changed")

    def getsignal(_signum: int) -> object:
        return disposition

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", forbidden)
        patch.setattr(signal, "signal", forbidden)
        patch.setattr(signal, "getsignal", getsignal)
        with pytest.raises(SystemExit) as exc:
            # Without --venv, the search for the environment would start git.
            lane_check.main([], root=lane.root)
    assert exc.value.code == 2


def test_platform_without_sigchld_still_runs(lane: Lane, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(signal, "SIGCHLD")
    assert lane.run(*ARGS) == 0


@pytest.mark.parametrize(
    "args",
    [["--files", "gone.py"], ["--tests", "gone.py::test_x"], ["--files"], ["--venv", "gone"]],
)
def test_bad_arguments_are_rejected_before_anything_runs(lane: Lane, args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        lane.run(*args)
    assert exc.value.code == 2
    assert not lane.log.exists()


@pytest.mark.parametrize(
    "args", [["--skip"], ["--skip-shadow"], ["--file", "a.py"], ["--test", "test_a.py"]]
)
def test_abbreviated_options_are_rejected(lane: Lane, args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        lane.run(*args)
    assert exc.value.code == 2
    assert not lane.log.exists()


@pytest.mark.parametrize("option", ["--files", "--tests"])
@pytest.mark.parametrize(
    "name",
    [
        "../outside/b.py",
        "sub/../../outside/b.py",
        "{base}/outside/b.py",
        "../repo-sibling/b.py",
        "link.py",
        "linkdir/b.py",
        "linkdir",
        "chain.py",
        "linkdir/../outside/b.py",
        "..",
        "loop.py",
        "dangling.py",
        "",
    ],
)
def test_paths_that_leave_the_checkout_are_rejected(
    lane: Lane, tmp_path: Path, option: str, name: str
) -> None:
    for directory in ("outside", "repo-sibling"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "b.py").touch()
    (lane.root / "sub").mkdir()
    (lane.root / "link.py").symlink_to(tmp_path / "outside" / "b.py")
    (lane.root / "linkdir").symlink_to(tmp_path / "outside")
    (lane.root / "chain.py").symlink_to("link.py")
    (lane.root / "loop.py").symlink_to("loop.py")
    (lane.root / "dangling.py").symlink_to("gone.py")
    path = name.format(base=tmp_path)
    with pytest.raises(SystemExit) as exc:
        lane.run(option, "a.py", f"{path}::test_x" if option == "--tests" else path)
    assert exc.value.code == 2
    assert not lane.log.exists()


def test_paths_that_stay_in_the_checkout_are_accepted(lane: Lane, tmp_path: Path) -> None:
    (lane.root / "sub").mkdir()
    (lane.root / "inner.py").symlink_to("a.py")
    alias = tmp_path / "alias"
    alias.symlink_to(lane.root)
    names = ["inner.py", "sub/../a.py", str(lane.root / "a.py")]
    args = ["--venv", str(lane.venv), "--files", *names, "--tests", "sub/../test_a.py::test_x"]
    # The checkout itself may be reached through a symlink.
    for root in (lane.root, alias):
        assert lane_check.main(args, root=root) == 0
    assert {call for call in lane.calls() if call.startswith("ruff check")} == {
        f"ruff check --no-cache {' '.join([str(lane.root / 'a.py')] * 3)}"
    }


@pytest.mark.parametrize("node", ["", "::test_x", "::TestA::test_x[a::b/../c]"])
def test_tools_get_the_path_that_was_checked(lane: Lane, tmp_path: Path, node: str) -> None:
    """Collapsing ".." before following the symlink would name a file outside the checkout."""
    (lane.root / "deep" / "er").mkdir(parents=True)
    (lane.root / "link").symlink_to("deep/er")
    name = "link/../../test_a.py"
    decoy = tmp_path / "test_a.py"
    decoy.touch()
    assert (lane.root / name).samefile(lane.root / "test_a.py")
    assert Path(os.path.normpath(lane.root / name)) == decoy

    assert lane.run("--skip-shadow-stack", "--files", name, "--tests", name + node) == 0
    path = lane.root / "test_a.py"
    assert lane.calls()[2:] == [
        f"ruff check --no-cache {path}",
        f"ruff format --check --no-cache {path}",
        f"pyright --pythonpath {lane.venv}/python {path}",
        f"python -B -m pytest -q -o pythonpath=src -p no:cacheprovider {path}{node}",
    ]


@pytest.mark.parametrize("option", ["--files", "--tests"])
def test_path_that_only_looks_inside_the_checkout_is_rejected(
    lane: Lane, tmp_path: Path, option: str
) -> None:
    """The inverse case: collapsing ".." names a file of the checkout, opening it does not."""
    (tmp_path / "outside" / "sub").mkdir(parents=True)
    (tmp_path / "outside" / "test_a.py").touch()
    (lane.root / "link").symlink_to(tmp_path / "outside" / "sub")
    name = "link/../test_a.py"
    assert Path(os.path.normpath(lane.root / name)) == lane.root / "test_a.py"
    assert (lane.root / name).samefile(tmp_path / "outside" / "test_a.py")
    with pytest.raises(SystemExit) as exc:
        lane.run(option, f"{name}::test_x" if option == "--tests" else name)
    assert exc.value.code == 2
    assert not lane.log.exists()


@pytest.mark.parametrize("target", ["test_a[1].py", "test_a::b.py"])
def test_test_paths_that_pytest_would_split_are_rejected(lane: Lane, target: str) -> None:
    (lane.root / target).touch()
    (lane.root / "test_link.py").symlink_to(target)
    with pytest.raises(SystemExit) as exc:
        lane.run("--tests", "test_link.py::test_x")
    assert exc.value.code == 2
    assert not lane.log.exists()


def test_worktree_falls_back_to_the_main_checkouts_environment(tmp_path: Path) -> None:
    main, worktree = tmp_path / "main", tmp_path / "worktree"
    git = ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    subprocess.run([*git, "worktree", "add", "-q", str(worktree)], check=True, capture_output=True)
    assert lane_check._default_venv(worktree) == main.resolve() / ".venv" / "bin"
    (worktree / ".venv" / "bin").mkdir(parents=True)
    assert lane_check._default_venv(worktree) == worktree / ".venv" / "bin"


def test_repeated_files_reach_all_static_checks(lane: Lane) -> None:
    assert lane.run("--files", "a.py", "notes.md", "--files", "test_a.py") == 0
    paths = f"{lane.root}/a.py {lane.root}/test_a.py"
    assert lane.calls()[4:] == [
        f"ruff check --no-cache {paths}",
        f"ruff format --check --no-cache {paths}",
        f"pyright --pythonpath {lane.venv}/python {paths}",
    ]


def test_repeated_tests_reach_pytest_in_order(lane: Lane) -> None:
    assert lane.run("--tests", "test_a.py::test_x", "--tests", "test_a.py::test_y") == 0
    assert lane.calls()[-1] == (
        "python -B -m pytest -q -o pythonpath=src -p no:cacheprovider "
        f"{lane.root}/test_a.py::test_x {lane.root}/test_a.py::test_y"
    )


def test_child_env_removes_inherited_pytest_addopts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    assert "PYTEST_ADDOPTS" not in lane_check._child_env(tmp_path, "h")
    assert os.environ["PYTEST_ADDOPTS"] == "--collect-only"
