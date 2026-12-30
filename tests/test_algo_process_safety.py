"""Inert process-group safety tests for ``algo_opt_pack._run_bench``.

No test starts a process or sends a signal. The adapter's ``os``, ``subprocess``, ``selectors``
and ``time`` names are replaced with namespaces that hold only the calls the runner may make, so
any other call raises ``AttributeError`` instead of reaching the host.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from swarmlab.adapters import algo_opt_pack as algo

PID = 424_242
PARENT_GROUP = 777
CMD = ["inert-worker"]


class _Stream:
    def __init__(self, fd: int) -> None:
        self._fd = fd

    def fileno(self) -> int:
        return self._fd

    def close(self) -> None:
        return None


class _Proc:
    """Only the ``Popen`` surface the runner may use; leaving the context is the reap."""

    def __init__(self, pid: object, events: list[str]) -> None:
        self.pid = pid
        self.returncode = 0
        self.stdin = _Stream(10)
        self.stdout = _Stream(11)
        self.kill = Mock(return_value=None)
        self._events = events

    def __enter__(self) -> _Proc:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._events.append("reap")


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
        self, monkeypatch: pytest.MonkeyPatch, *, pid: object = PID, hang: bool = False
    ) -> None:
        self.events: list[str] = []
        self.proc = _Proc(pid, self.events)
        self.popen = Mock(return_value=self.proc)
        self.waitid = Mock(return_value=object())
        self.getpgid = Mock(return_value=PID)
        self.getpgrp = Mock(return_value=PARENT_GROUP)
        self.killpg = Mock(side_effect=self._on_killpg)
        self._reads = {11: [b"report", b""]}
        self._now = 0.0
        fake_os = SimpleNamespace(
            P_PID=os.P_PID,
            WEXITED=os.WEXITED,
            WNOWAIT=os.WNOWAIT,
            WNOHANG=os.WNOHANG,
            set_blocking=Mock(return_value=None),
            write=Mock(side_effect=self._on_write),
            read=Mock(side_effect=self._on_read),
            waitid=self.waitid,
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
        monkeypatch.setattr(algo, "os", fake_os)
        monkeypatch.setattr(algo, "subprocess", fake_subprocess)
        monkeypatch.setattr(algo, "selectors", fake_selectors)
        monkeypatch.setattr(algo, "time", fake_time)

    def _tick(self) -> float:
        self._now += 0.25
        return self._now

    def _on_killpg(self, _pgid: int, _signum: int) -> None:
        self.events.append("killpg")

    def _on_write(self, _fd: int, data: memoryview) -> int:
        return len(data)

    def _on_read(self, fd: int, _size: int) -> bytes:
        return self._reads[fd].pop(0)

    def run(self) -> str:
        return algo._run_bench(CMD, "source", timeout_s=5.0)


@pytest.mark.parametrize("pid", [None, True, "424242", 424_242.0, -PID, -1, 0, 1, Mock()])
def test_invalid_pid_is_never_signalled(monkeypatch: pytest.MonkeyPatch, pid: object) -> None:
    host = _Host(monkeypatch, pid=pid)
    with pytest.raises(ValueError, match="invalid child process group"):
        host.run()
    host.killpg.assert_not_called()
    host.proc.kill.assert_not_called()
    host.waitid.assert_not_called()
    host.getpgid.assert_not_called()


@pytest.mark.parametrize(
    ("child_group", "own_group"),
    [
        (PARENT_GROUP, PARENT_GROUP),
        (PID + 1, PARENT_GROUP),
        (1, PARENT_GROUP),
        (0, PARENT_GROUP),
        (PID, PID),
    ],
)
def test_unverified_group_fails_closed_despite_a_clean_report(
    monkeypatch: pytest.MonkeyPatch, child_group: int, own_group: int
) -> None:
    host = _Host(monkeypatch)
    host.getpgid.return_value = child_group
    host.getpgrp.return_value = own_group
    with pytest.raises(ValueError, match="unverified child process group"):
        host.run()
    host.killpg.assert_not_called()
    host.proc.kill.assert_called_once_with()


@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_failed_group_lookup_fails_closed(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    host = _Host(monkeypatch)
    host.getpgid.side_effect = error
    with pytest.raises(ValueError, match="unverified child process group"):
        host.run()
    host.killpg.assert_not_called()


def test_child_reaped_elsewhere_is_not_signalled_as_a_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _Host(monkeypatch)
    host.waitid.side_effect = ChildProcessError
    with pytest.raises(ChildProcessError):
        host.run()
    host.killpg.assert_not_called()


def test_child_lost_between_exit_and_cleanup_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _Host(monkeypatch)
    host.waitid.side_effect = [object(), ChildProcessError]
    with pytest.raises(ValueError, match="unverified child process group"):
        host.run()
    host.killpg.assert_not_called()


def test_verified_group_is_killed_once_before_the_leader_is_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _Host(monkeypatch)
    assert host.run() == "report"
    host.killpg.assert_called_once_with(PID, signal.SIGKILL)
    host.proc.kill.assert_not_called()
    assert host.events == ["killpg", "reap"]
    host.popen.assert_called_once()
    assert host.popen.call_args.kwargs["start_new_session"] is True


def test_timeout_kills_the_verified_group(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host(monkeypatch, hang=True)
    with pytest.raises(subprocess.TimeoutExpired):
        host.run()
    host.killpg.assert_called_once_with(PID, signal.SIGKILL)
    assert host.events == ["killpg", "reap"]


def test_timeout_with_unverified_group_kills_only_the_direct_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _Host(monkeypatch, hang=True)
    host.getpgid.return_value = PARENT_GROUP
    with pytest.raises(subprocess.TimeoutExpired):
        host.run()
    host.killpg.assert_not_called()
    host.proc.kill.assert_called_once_with()
