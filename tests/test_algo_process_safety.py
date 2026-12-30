"""Inert process-group safety tests for the child runners of the four packs.

No test starts a process, sends a signal or changes a signal action. Each adapter's ``os``,
``signal``, ``subprocess``, ``selectors`` and ``time`` names are replaced with namespaces that hold
only the calls the runner may make, so any other call raises ``AttributeError`` instead of reaching
the host.
"""

from __future__ import annotations

import importlib.util
import os
import re
import selectors
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.adapters import rust_perf_pack as rust

ROOT = Path(__file__).resolve().parents[1]
PID = 424_242
PARENT_GROUP = 777
CMD = ["inert-worker"]
# Ignored, installed by native code, and handled by Python.
UNSAFE_ACTIONS = [signal.SIG_IGN, None, Mock()]


@pytest.fixture(params=[algo, cpu, oss, rust], ids=["algo", "cpu", "oss", "rust"])
def pack(request: pytest.FixtureRequest) -> Any:
    return request.param


class _Stream:
    def __init__(self, fd: int) -> None:
        self._fd = fd

    def fileno(self) -> int:
        return self._fd

    def close(self) -> None:
        return None


class _Proc:
    """Only the ``Popen`` surface the runner may use: no context manager and no ``wait``."""

    def __init__(self, pid: object, has_stdin: bool) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stdin = _Stream(10) if has_stdin else None
        self.stdout = _Stream(11)
        self.kill = Mock()


class _Selector:
    """Report every registered stream as ready, or nothing at all for a hung worker."""

    def __init__(self, hang: bool) -> None:
        self._hang = hang
        self._keys: dict[int, selectors.SelectorKey] = {}

    def __enter__(self) -> _Selector:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def register(self, stream: _Stream, event: int) -> None:
        fd = stream.fileno()
        self._keys[fd] = selectors.SelectorKey(stream, fd, event, None)

    def unregister(self, stream: _Stream) -> None:
        del self._keys[stream.fileno()]

    def get_map(self) -> dict[int, selectors.SelectorKey]:
        return self._keys

    def select(self, _timeout: float) -> list[tuple[selectors.SelectorKey, int]]:
        return [] if self._hang else [(key, key.events) for key in self._keys.values()]


class _Host:
    """Fake host whose defaults describe a healthy worker in its own group.

    The child is running, exited or reaped, and the fake waits and signals follow that state.
    A hung worker runs until it is killed.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, pack: Any, *, pid: object = PID, hang: bool = False
    ) -> None:
        self.pack = pack
        self.now = 0.0
        self.events: list[str] = []
        self.proc = _Proc(pid, has_stdin=pack is not rust)
        self.popen = Mock(return_value=self.proc)
        self.proc.kill.side_effect = self._on_kill
        self.exited = not hang
        self.reaped = False
        self.getsignal = Mock(return_value=signal.SIG_DFL)
        self.waitid = Mock(side_effect=self._on_waitid)
        self.waitpid = Mock(side_effect=self._on_waitpid)
        self.getpgid = Mock(return_value=PID)
        self.getpgrp = Mock(return_value=PARENT_GROUP)
        self.killpg = Mock(side_effect=self._on_killpg)
        self.read = Mock(side_effect=[b"report", b""])
        fake_os = SimpleNamespace(
            P_PID=os.P_PID,
            WEXITED=os.WEXITED,
            WNOWAIT=os.WNOWAIT,
            WNOHANG=os.WNOHANG,
            set_blocking=Mock(return_value=None),
            write=Mock(side_effect=self._on_write),
            read=self.read,
            waitid=self.waitid,
            waitpid=self.waitpid,
            waitstatus_to_exitcode=os.waitstatus_to_exitcode,
            getpgid=self.getpgid,
            getpgrp=self.getpgrp,
            killpg=self.killpg,
        )
        fake_signal = SimpleNamespace(
            SIGCHLD=signal.SIGCHLD,
            SIGKILL=signal.SIGKILL,
            SIG_DFL=signal.SIG_DFL,
            getsignal=self.getsignal,
        )
        fake_subprocess = SimpleNamespace(
            PIPE=subprocess.PIPE,
            DEVNULL=subprocess.DEVNULL,
            Popen=self.popen,
            TimeoutExpired=subprocess.TimeoutExpired,
            CalledProcessError=subprocess.CalledProcessError,
            SubprocessError=subprocess.SubprocessError,
        )
        fake_selectors = SimpleNamespace(
            DefaultSelector=Mock(return_value=_Selector(hang)),
            EVENT_READ=selectors.EVENT_READ,
            EVENT_WRITE=selectors.EVENT_WRITE,
        )
        fake_time = SimpleNamespace(monotonic=self._tick, sleep=Mock(return_value=None))
        monkeypatch.setattr(pack, "os", fake_os)
        monkeypatch.setattr(pack, "signal", fake_signal)
        monkeypatch.setattr(pack, "subprocess", fake_subprocess)
        monkeypatch.setattr(pack, "selectors", fake_selectors)
        monkeypatch.setattr(pack, "time", fake_time)

    def _tick(self) -> float:
        self.now += 0.25
        return self.now

    def _on_killpg(self, _pgid: int, _signum: int) -> None:
        self.events.append("killpg")
        self.exited = True

    def _on_kill(self) -> None:
        """Like CPython's ``Popen.kill``: poll, then signal only without a return code."""
        if self.proc.returncode is None:
            try:
                pid, status = self.waitpid(self.proc.pid, os.WNOHANG)
            except ChildProcessError:
                self.proc.returncode = 0
            else:
                if pid:
                    self.proc.returncode = os.waitstatus_to_exitcode(status)
        if self.proc.returncode is None:
            self.events.append("kill")
            self.exited = True

    def _on_waitid(self, _idtype: int, _pid: int, _options: int) -> object | None:
        if self.reaped:
            raise ChildProcessError
        return object() if self.exited else None

    def _on_waitpid(self, pid: int, _options: int) -> tuple[int, int]:
        if self.reaped:
            raise ChildProcessError
        if not self.exited:
            return 0, 0
        self.reaped = True
        self.events.append("reap")
        return pid, 0

    def _on_write(self, _fd: int, data: memoryview) -> int:
        return len(data)

    def run(self) -> str:
        if self.pack is algo:
            return algo._run_bench(CMD, "source", timeout_s=5.0)
        if self.pack is rust:
            return rust._run_driver(CMD, "/inert", 5.0).decode()
        return self.pack._run_bounded(CMD, b"source", 5.0, 100).decode()


@pytest.mark.parametrize("pid", [None, True, "424242", 424_242.0, -PID, -1, 0, 1, Mock()])
def test_invalid_pid_is_never_waited_for_or_signalled(
    monkeypatch: pytest.MonkeyPatch, pack: Any, pid: object
) -> None:
    host = _Host(monkeypatch, pack, pid=pid)
    with pytest.raises(ValueError, match="invalid child process group"):
        host.run()
    for call in (host.killpg, host.proc.kill, host.waitid, host.waitpid, host.getpgid):
        call.assert_not_called()


@pytest.mark.parametrize("hang", [False, True])
@pytest.mark.parametrize(
    ("child_group", "own_group"),
    [
        (PARENT_GROUP, PARENT_GROUP),
        (PID + 1, PARENT_GROUP),
        (1, PARENT_GROUP),
        (0, PARENT_GROUP),
        (PID, PID),
        (ProcessLookupError, PARENT_GROUP),
        (PermissionError, PARENT_GROUP),
    ],
)
def test_unverified_group_kills_only_the_owned_child_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, pack: Any, child_group: Any, own_group: int, hang: bool
) -> None:
    host = _Host(monkeypatch, pack, hang=hang)
    host.getpgid.side_effect = [child_group]
    host.getpgrp.return_value = own_group
    with pytest.raises(pack._CleanupError, match="unverified child process group"):
        host.run()
    host.killpg.assert_not_called()
    host.proc.kill.assert_called_once_with()
    # The poll in ``Popen.kill`` reaps an exited child instead of signalling it.
    assert host.events == (["kill", "reap"] if hang else ["reap"])


@pytest.mark.parametrize("seen_exit", [False, True])
def test_child_reaped_elsewhere_is_never_signalled(
    monkeypatch: pytest.MonkeyPatch, pack: Any, seen_exit: bool
) -> None:
    host = _Host(monkeypatch, pack)
    lost: list[Any] = [ChildProcessError] * 9
    host.waitid.side_effect = [object(), *lost] if seen_exit else lost
    host.waitpid.side_effect = ChildProcessError
    with pytest.raises(pack._CleanupError, match="unverified child process group"):
        host.run()
    host.killpg.assert_not_called()
    host.proc.kill.assert_not_called()


@pytest.mark.parametrize("hang", [False, True])
@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_failed_group_kill_falls_back_to_the_child_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, pack: Any, error: type[OSError], hang: bool
) -> None:
    host = _Host(monkeypatch, pack, hang=hang)
    host.killpg.side_effect = error
    with pytest.raises(pack._CleanupError, match=f"group kill failed: {error.__name__}"):
        host.run()
    host.killpg.assert_called_once_with(PID, signal.SIGKILL)
    host.proc.kill.assert_called_once_with()
    assert host.events == (["kill", "reap"] if hang else ["reap"])


def test_no_fallback_kill_once_the_child_is_lost(
    monkeypatch: pytest.MonkeyPatch, pack: Any
) -> None:
    host = _Host(monkeypatch, pack)
    # Exit check, group ownership check, then the ownership check of the fallback.
    host.waitid.side_effect = [object(), object(), ChildProcessError]
    host.killpg.side_effect = PermissionError
    with pytest.raises(pack._CleanupError, match="group kill failed"):
        host.run()
    host.proc.kill.assert_not_called()


@pytest.mark.parametrize("hang", [False, True])
def test_child_lost_before_the_poll_in_kill_is_not_success(
    monkeypatch: pytest.MonkeyPatch, pack: Any, hang: bool
) -> None:
    host = _Host(monkeypatch, pack, hang=hang)

    def reaped_elsewhere(_pid: int, _options: int) -> tuple[int, int]:
        host.reaped = True
        raise ChildProcessError

    host.killpg.side_effect = PermissionError
    host.waitpid.side_effect = reaped_elsewhere
    with pytest.raises(pack._CleanupError, match="group kill failed"):
        host.run()
    host.proc.kill.assert_called_once_with()
    # CPython records status 0 for a lost child, and no signal was sent to its old PID.
    assert host.proc.returncode == 0
    assert host.events == []


@pytest.mark.parametrize("action", UNSAFE_ACTIONS, ids=["ignored", "native", "handled"])
def test_no_child_is_started_unless_sigchld_has_its_default_action(
    monkeypatch: pytest.MonkeyPatch, pack: Any, action: object
) -> None:
    host = _Host(monkeypatch, pack)
    host.getsignal.return_value = action
    with pytest.raises(pack._CleanupError, match="SIGCHLD"):
        host.run()
    host.getsignal.assert_called_once_with(signal.SIGCHLD)
    for call in (host.popen, host.killpg, host.proc.kill, host.waitid, host.waitpid):
        call.assert_not_called()


@pytest.mark.parametrize("hang", [False, True])
@pytest.mark.parametrize("action", UNSAFE_ACTIONS, ids=["ignored", "native", "handled"])
def test_sigchld_action_changed_after_the_spawn_blocks_the_group_kill(
    monkeypatch: pytest.MonkeyPatch, pack: Any, action: object, hang: bool
) -> None:
    host = _Host(monkeypatch, pack, hang=hang)
    host.getsignal.side_effect = [signal.SIG_DFL, action]
    with pytest.raises(pack._CleanupError, match="unverified child process group"):
        host.run()
    host.popen.assert_called_once()
    host.killpg.assert_not_called()
    assert host.events == (["kill", "reap"] if hang else ["reap"])


def _rust_build(monkeypatch: pytest.MonkeyPatch) -> tuple[_Host, Mock]:
    """Fake the compiler as well, and log each ``SIGCHLD`` check and child start in order."""
    host = _Host(monkeypatch, rust)

    def read(path: Path, _digest: str) -> bytes:
        return b'{"bench.rs": "digest"}' if path.name == "lock.json" else b"driver"

    def record_compile(*_args: object, **_kwargs: object) -> None:
        host.events.append("compile")

    compiler = Mock(side_effect=record_compile)
    monkeypatch.setattr(rust, "_read", read)
    monkeypatch.setattr(rust, "shutil", SimpleNamespace(which=Mock(return_value="/inert/rustc")))
    monkeypatch.setattr(rust.subprocess, "run", compiler, raising=False)
    return host, compiler


def test_rust_checks_sigchld_right_before_every_compiler_and_the_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, compiler = _rust_build(monkeypatch)

    def check(_signum: int) -> signal.Handlers:
        host.events.append("check")
        return signal.SIG_DFL

    def spawn(*_args: object, **_kwargs: object) -> _Proc:
        host.events.append("driver")
        return host.proc

    host.getsignal.side_effect = check
    host.popen.side_effect = spawn
    assert rust._run("", "", 1, 1) == "report"
    # The last check precedes the group kill.
    assert host.events == ["check", "compile"] * 4 + ["check", "driver", "check", "killpg", "reap"]
    last_args = [call.args[0][-1] for call in compiler.call_args_list]
    assert last_args == ["cfg", "candidate.rs", "baseline.rs", "baseline=libbaseline.rlib"]


@pytest.mark.parametrize("started", range(5))
@pytest.mark.parametrize("action", UNSAFE_ACTIONS, ids=["ignored", "native", "handled"])
def test_rust_build_stops_once_sigchld_loses_its_default_action(
    monkeypatch: pytest.MonkeyPatch, action: object, started: int
) -> None:
    host, compiler = _rust_build(monkeypatch)
    host.getsignal.side_effect = [signal.SIG_DFL] * started + [action]
    # Not a toolchain error, even if the flag probe is the compiler that may not start.
    with pytest.raises(rust._CleanupError, match="SIGCHLD"):
        rust._run("", "", 1, 1)
    assert compiler.call_count == started
    host.popen.assert_not_called()


@pytest.mark.parametrize(
    "entrypoint",
    [
        algo.verify_candidate,
        cpu.verify_candidate,
        oss.materialize_ticket,
        oss.verify_visible_cases,
        oss.verify_ticket_patch,
        rust.verify_candidate,
    ],
    ids=lambda f: f"{f.__module__.rpartition('.')[2]}.{f.__name__}",
)
def test_public_entrypoints_document_exclusive_reaping(entrypoint: Any) -> None:
    text = " ".join((entrypoint.__doc__ or "").split())
    assert "must reap its children exclusively" in text
    for term in ("SIGCHLD", "waitpid(-1)", "SA_NOCLDWAIT", "cannot detect"):
        assert term in text


# Direct calls only, but also inside embedded scripts. An alias or a computed PID is not recognised.
_ANY_CHILD_WAIT = re.compile(
    r"\bos\.(?:wait\(|wait3\(|(?:waitpid|wait4)\(\s*[-0]|waitid\(\s*os\.P_(?:ALL|PGID))"
)


def _files_matching(pattern: re.Pattern[str]) -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for folder in ("src", "scripts")
        for path in (ROOT / folder).rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    }


def test_only_dedicated_supervisor_processes_wait_for_any_child() -> None:
    """Such a wait in the process of a pack could reap its child, see ``_exclusive_reaping``."""
    for call in ("os.wait()", "os.waitpid(-1, 0)", "os.wait4(-1, 0)", "os.waitid(os.P_ALL, 0, 4)"):
        assert _ANY_CHILD_WAIT.search(call)
    assert not _ANY_CHILD_WAIT.search("os.waitpid(pid, 0)")
    # Each of these runs its wait in a process of its own.
    assert _files_matching(_ANY_CHILD_WAIT) <= {
        "scripts/swarm_ci_runner.py",
        "src/swarmlab/harness/_subreaper.py",
        "src/swarmlab/harness/reference_bench.py",
        "src/swarmlab/sandbox/_oracle.py",
    }


def test_ci_runner_waits_for_any_child_only_in_a_process_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The shim is the parent of pytest, and pytest is the parent of the pack children."""
    path = ROOT / "scripts/swarm_ci_runner.py"
    spec = importlib.util.spec_from_file_location("swarm_ci_runner_boundary", path)
    assert spec and spec.loader
    runner: Any = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, runner)
    spec.loader.exec_module(runner)
    shim = runner._SUBREAPER_SHIM_CODE
    source = path.read_text(encoding="utf-8")
    assert source.count(shim) == 1
    assert _ANY_CHILD_WAIT.search(shim)
    assert not _ANY_CHILD_WAIT.search(source.replace(shim, ""))
    # The shim starts its target as a new process instead of running it in its own.
    assert "subprocess.Popen(target_cmd, start_new_session=True)" in shim

    popen = Mock(side_effect=OSError("inert"))
    fake = SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
    monkeypatch.setattr(runner, "subprocess", fake)
    outcome = runner.run_command_bounded(
        CMD, cwd=tmp_path, env={"PYTHONPYCACHEPREFIX": str(tmp_path)}, timeout_s=5.0
    )
    assert outcome.exit_code == 127
    popen.assert_called_once()
    argv = popen.call_args.args[0]
    assert argv == [sys.executable, "-P", "-B", "-c", shim, str(os.getpid()), "--", *CMD]


@pytest.mark.parametrize("kill_fails", [False, True])
def test_unkillable_child_is_waited_for_in_bounded_time(
    monkeypatch: pytest.MonkeyPatch, pack: Any, kill_fails: bool
) -> None:
    host = _Host(monkeypatch, pack)
    host.waitpid.side_effect = None
    host.waitpid.return_value = (0, 0)
    if kill_fails:
        host.killpg.side_effect = PermissionError
        host.proc.kill.side_effect = PermissionError
    message = "group kill failed" if kill_fails else "could not be reaped"
    with pytest.raises(pack._CleanupError, match=message):
        host.run()
    assert host.now < 15
    assert all(call.args == (PID, os.WNOHANG) for call in host.waitpid.call_args_list)


def test_lost_exit_status_is_not_success(monkeypatch: pytest.MonkeyPatch, pack: Any) -> None:
    host = _Host(monkeypatch, pack)
    host.waitpid.side_effect = ChildProcessError
    with pytest.raises(pack._CleanupError, match="exit status was lost"):
        host.run()
    # Without a return code, ``Popen.__del__`` would wait for the old PID again.
    assert host.proc.returncode == pack._LOST_STATUS


def test_failed_cleanup_does_not_mask_an_interrupt(
    monkeypatch: pytest.MonkeyPatch, pack: Any
) -> None:
    host = _Host(monkeypatch, pack)
    host.waitid.side_effect = [KeyboardInterrupt, object(), object()]
    host.killpg.side_effect = PermissionError
    with pytest.raises(KeyboardInterrupt):
        host.run()
    host.proc.kill.assert_called_once_with()


@pytest.mark.parametrize("hang", [False, True])
def test_verified_group_is_killed_once_before_the_leader_is_reaped(
    monkeypatch: pytest.MonkeyPatch, pack: Any, hang: bool
) -> None:
    host = _Host(monkeypatch, pack, hang=hang)
    if hang:
        with pytest.raises(subprocess.TimeoutExpired):
            host.run()
    else:
        assert host.run() == "report"
    host.killpg.assert_called_once_with(PID, signal.SIGKILL)
    host.proc.kill.assert_not_called()
    assert host.events == ["killpg", "reap"]
    host.popen.assert_called_once()
    assert host.popen.call_args.kwargs["start_new_session"] is True


def test_rust_driver_never_buffers_more_than_one_byte_over_its_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _Host(monkeypatch, rust)
    sizes: list[int] = []

    def flood(_fd: int, size: int) -> bytes:
        sizes.append(min(size, 20_000))
        return b"\xff" * sizes[-1]

    host.read.side_effect = flood
    with pytest.raises(subprocess.SubprocessError, match="exceeds its limit"):
        host.run()
    assert sum(sizes) == rust._LIMIT + 1
    assert host.events == ["killpg", "reap"]
