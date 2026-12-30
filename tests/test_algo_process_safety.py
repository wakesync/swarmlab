"""Inert process-group safety tests for the child runners of the four packs.

No test starts a process or sends a signal. Each adapter's ``os``, ``subprocess``, ``selectors``
and ``time`` names are replaced with namespaces that hold only the calls the runner may make, so
any other call raises ``AttributeError`` instead of reaching the host.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.adapters import rust_perf_pack as rust

PID = 424_242
PARENT_GROUP = 777
CMD = ["inert-worker"]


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
        self.kill = Mock(return_value=None)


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
    """Fake host whose defaults describe a healthy worker in its own group."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, pack: Any, *, pid: object = PID, hang: bool = False
    ) -> None:
        self.pack = pack
        self.now = 0.0
        self.events: list[str] = []
        self.proc = _Proc(pid, has_stdin=pack is not rust)
        self.popen = Mock(return_value=self.proc)
        self.waitid = Mock(return_value=object())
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
        monkeypatch.setattr(pack, "subprocess", fake_subprocess)
        monkeypatch.setattr(pack, "selectors", fake_selectors)
        monkeypatch.setattr(pack, "time", fake_time)

    def _tick(self) -> float:
        self.now += 0.25
        return self.now

    def _on_killpg(self, _pgid: int, _signum: int) -> None:
        self.events.append("killpg")

    def _on_waitpid(self, pid: int, _options: int) -> tuple[int, int]:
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
    assert host.events == ["reap"]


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
    assert host.events == ["reap"]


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
