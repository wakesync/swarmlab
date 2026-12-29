"""Focused runtime regressions for model_adapter and _subreaper invariants."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.harness import _subreaper
from swarmlab.harness import model_adapter as ma
from swarmlab.harness.model_adapter import ExternalCommandAdapter, ModelAdapterError

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
_SUBREAPER_PATH = Path(_subreaper.__file__)


def _make_problem() -> ProblemSpec:
    return ProblemSpec(
        problem_id="p-subreaper",
        title="Subreaper regression test",
        description="Verify pipe lifecycle, exit status, and descendant drain.",
        repo_url="https://example.invalid/repo.git",
        base_sha="0" * 40,
        verifier=VerifierSpec(
            command=("true",),
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )


def _open_fd_count() -> int:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    raise AssertionError("no fd directory available")  # pragma: no cover


def _pid_gone(pid: int) -> bool:
    if os.path.isdir("/proc"):
        return not os.path.exists(f"/proc/{pid}")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _wait_for_file(path: Path, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path}")


@posix_only
@pytest.mark.parametrize(
    ("exc", "expected_exc"),
    [
        (OSError(errno.ENOENT, "missing"), ModelAdapterError),
        (ValueError("embedded null byte"), ModelAdapterError),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ],
)
def test_pipe_fds_closed_exactly_once_on_spawn_failure(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
    expected_exc: type[BaseException],
) -> None:
    """Both pipe ends must close exactly once even when Popen raises any exception."""
    real_pipe = os.pipe
    real_close = os.close
    created: list[int] = []
    closed: list[int] = []

    def _tracked_pipe() -> tuple[int, int]:
        r, w = real_pipe()
        created.extend((r, w))
        return r, w

    def _tracked_close(fd: int) -> None:
        if fd in created:
            closed.append(fd)
        real_close(fd)

    def _failing_popen(*args: object, **kwargs: object) -> object:
        raise exc

    monkeypatch.setattr(ma.os, "pipe", _tracked_pipe)
    monkeypatch.setattr(ma.os, "close", _tracked_close)
    monkeypatch.setattr(ma.subprocess, "Popen", _failing_popen)

    before_fds = _open_fd_count()
    adapter = ExternalCommandAdapter([sys.executable, "-c", "pass"], timeout_seconds=5.0)
    with pytest.raises(expected_exc):
        adapter.propose(_make_problem(), "none")

    assert len(created) == 4
    assert sorted(closed) == sorted(created)
    assert len(closed) == 4
    assert _open_fd_count() == before_fds


@posix_only
def test_pipe_fds_closed_exactly_once_on_timeout_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No control-pipe leak or double-close across timeout and KeyboardInterrupt cancel."""
    real_pipe = os.pipe
    real_close = os.close
    control_fds: list[int] = []
    closed: list[int] = []

    def _tracked_pipe() -> tuple[int, int]:
        r, w = real_pipe()
        # Capture both control pipes, the first two allocations per run;
        # subprocess.Popen also invokes os.pipe() for stdio/errpipe and closes
        # those via C FileIO rather than Python os.close().
        if len(control_fds) < 4:
            control_fds.extend((r, w))
        return r, w

    def _tracked_close(fd: int) -> None:
        if fd in control_fds:
            closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(ma.os, "pipe", _tracked_pipe)
    monkeypatch.setattr(ma.os, "close", _tracked_close)

    before_fds = _open_fd_count()
    slow = ExternalCommandAdapter(
        [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.3,
    )
    with pytest.raises(ModelAdapterError, match="timed out"):
        slow.propose(_make_problem(), "none")
    assert sorted(closed) == sorted(control_fds) and len(closed) == 4

    control_fds.clear()
    closed.clear()

    original = subprocess.Popen[str].communicate

    def interrupt(proc: subprocess.Popen[str], input: str, timeout: float) -> tuple[str, str]:
        # Interrupt an already-running command, not just interpreter startup.
        try:
            original(proc, input=input, timeout=0.3)
        except subprocess.TimeoutExpired:
            raise KeyboardInterrupt("simulated cancel") from None
        raise AssertionError("expected a live supervisor")

    monkeypatch.setattr(ma.subprocess.Popen, "communicate", interrupt)
    with pytest.raises(KeyboardInterrupt, match="simulated cancel") as caught:
        slow.propose(_make_problem(), "none")
    assert "child returncode -15" in caught.value.__notes__[0]
    assert sorted(closed) == sorted(control_fds) and len(closed) == 4
    assert _open_fd_count() == before_fds


def test_command_returncode_rejects_negative_zero_and_preserves_nonzero() -> None:
    """Malformed X-0 must fail closed; non-zero and signal codes survive auto-reap."""
    with pytest.raises(ModelAdapterError, match="without reporting an exit status"):
        ma._command_returncode("X-0", 0)
    assert ma._command_returncode("X42", 0) == 42
    assert ma._command_returncode("X-15", 0) == -15
    assert ma._command_returncode("X-15", 143) == -15


@posix_only
def test_child_catching_sigterm_exiting_zero_cannot_mask_stop_signal(tmp_path: Path) -> None:
    """A child that catches SIGTERM and exits 0 still reports 128+SIGTERM when stopped."""
    ready = tmp_path / "ready.txt"
    script = (
        "import pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
        f"pathlib.Path({str(ready)!r}).write_text('ready'); "
        "time.sleep(30)"
    )
    read_fd, write_fd = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(_SUBREAPER_PATH),
                    str(write_fd),
                    sys.executable,
                    "-B",
                    "-c",
                    script,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                pass_fds=(write_fd,),
            )
        finally:
            os.close(write_fd)

        _wait_for_file(ready)
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=15.0)
        raw_status = ma._read_spawn_status(read_fd)
    finally:
        os.close(read_fd)

    expected_rc = 128 + int(signal.SIGTERM)
    assert raw_status == f"S{int(signal.SIGTERM)}:X0"
    assert proc.returncode == expected_rc
    with pytest.raises(ModelAdapterError, match="child returncode 0"):
        ma._command_returncode(raw_status, proc.returncode)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux adoption")
def test_competing_signals_drain_in_group_and_setsid_descendants(tmp_path: Path) -> None:
    """Competing SIGTERM/SIGINT/SIGHUP cannot abort teardown or leave live descendants."""
    pids_file = tmp_path / "pids.json"
    # Both descendants ignore SIGTERM so teardown must escalate to SIGKILL and reap both.
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    script = (
        "import json, pathlib, signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"g1 = subprocess.Popen([sys.executable, '-B', '-c', {stubborn!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"g2 = subprocess.Popen([sys.executable, '-B', '-c', {stubborn!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True); "
        f"pathlib.Path({str(pids_file)!r}).write_text(json.dumps([g1.pid, g2.pid])); "
        "time.sleep(60)"
    )
    read_fd, write_fd = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(_SUBREAPER_PATH),
                    str(write_fd),
                    sys.executable,
                    "-B",
                    "-c",
                    script,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                pass_fds=(write_fd,),
            )
        finally:
            os.close(write_fd)

        g1_pid, g2_pid = json.loads(_wait_for_file(pids_file))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(sig)
            time.sleep(0.02)

        proc.communicate(timeout=15.0)
        raw_status = ma._read_spawn_status(read_fd)
    finally:
        os.close(read_fd)

    assert raw_status.endswith(":X-9")
    with pytest.raises(ModelAdapterError, match="child returncode -9"):
        ma._command_returncode(raw_status, proc.returncode)
    assert _pid_gone(g1_pid)
    if sys.platform.startswith("linux"):
        assert _pid_gone(g2_pid)


@posix_only
def test_competing_signal_during_normal_exit_drain_preserves_exit_code(tmp_path: Path) -> None:
    """A competing SIGTERM arriving after target exit must not mask exit code 5."""
    pid_file = tmp_path / "grandchild.pid"
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    script = (
        "import pathlib, subprocess, sys; "
        f"g = subprocess.Popen([sys.executable, '-B', '-c', {stubborn!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(g.pid)); "
        "sys.exit(5)"
    )
    read_fd, write_fd = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(_SUBREAPER_PATH),
                    str(write_fd),
                    sys.executable,
                    "-B",
                    "-c",
                    script,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                pass_fds=(write_fd,),
            )
        finally:
            os.close(write_fd)

        g_pid = int(_wait_for_file(pid_file))
        # Give target a moment to exit so supervisor is inside _terminate_and_reap.
        time.sleep(0.25)
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=15.0)
        raw_status = ma._read_spawn_status(read_fd)
    finally:
        os.close(read_fd)

    rc = ma._command_returncode(raw_status, proc.returncode)
    assert rc == 5
    assert _pid_gone(g_pid)


def test_reap_loop_clears_target_exclusion_after_leader_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the leader is reaped, _live_children must not exclude the old leader PID."""
    excludes: list[int] = []
    killed_groups: list[tuple[int, int]] = []
    waits = iter([(424242, 7 << 8), (424242, 0)])

    def _fake_live_children(exclude: int) -> list[int]:
        excludes.append(exclude)
        return []

    def _fake_killpg(pgid: int, sig: int) -> None:
        killed_groups.append((pgid, sig))

    def _fake_waitpid(pid: int, options: int) -> tuple[int, int]:
        del pid, options
        try:
            return next(waits)
        except StopIteration:
            raise ChildProcessError from None

    def _fake_leader_state(pid: int) -> str:
        del pid
        return "exited"

    monkeypatch.setattr(_subreaper, "_TERM_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(_subreaper, "_leader_state", _fake_leader_state)
    monkeypatch.setattr(_subreaper, "_live_children", _fake_live_children)
    monkeypatch.setattr(_subreaper.os, "killpg", _fake_killpg)
    monkeypatch.setattr(_subreaper.os, "waitpid", _fake_waitpid)

    status, complete = _subreaper._terminate_and_reap(424242)
    assert (status, complete) == (7 << 8, True)
    assert excludes[0] == 424242
    assert all(val == -1 for val in excludes[1:])
    # Group signalled for TERM + SIGKILL before reap, plus once before first waitpid;
    # never again after waitpid reaped 424242.
    assert len(killed_groups) == 3


@posix_only
def test_timeout_preserves_handler_exit() -> None:
    script = (
        "import signal,time,sys;signal.signal(signal.SIGTERM,lambda *_:sys.exit(37));time.sleep(30)"
    )
    with pytest.raises(ModelAdapterError, match=r"timed out.*child returncode 37"):
        ma._run_in_process_group(
            [sys.executable, "-c", script], "", timeout_seconds=1, cwd=None, env=None
        )


def test_partial_record_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = iter([b"X0"])

    def failed_read(fd: int, size: int) -> bytes:
        try:
            return next(chunks)
        except StopIteration:
            raise OSError from None

    monkeypatch.setattr(os, "read", failed_read)
    assert ma._read_spawn_status(42) == ""


@posix_only
def test_boot_cancel_with_ignored_sigterm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "spawned"
    script = f"import pathlib,time; pathlib.Path({str(marker)!r}).touch(); time.sleep(30)"
    adapter = ExternalCommandAdapter([sys.executable, "-c", script], timeout_seconds=5)

    def cancel(proc: subprocess.Popen[str], input: str, timeout: float) -> tuple[str, str]:
        raise KeyboardInterrupt("cancel immediately after Popen")

    monkeypatch.setattr(subprocess.Popen, "communicate", cancel)
    before = _open_fd_count()
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            adapter.propose(_make_problem(), "none")
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert "before target launch" in caught.value.__notes__[0]
    assert not marker.exists()
    assert _open_fd_count() == before


@posix_only
@pytest.mark.parametrize("flush", [True, False])
def test_timeout_handler_output_retains_exit_code(flush: bool) -> None:
    script = f"""
import signal, sys, time
def stop(*args):
    for stream in (sys.stdout, sys.stderr):
        print('x' * {262144 if flush else 10}, file=stream, flush={flush})
    sys.exit(37)
signal.signal(signal.SIGTERM, stop)
time.sleep(30)
"""
    with pytest.raises(ModelAdapterError, match=r"timed out.*child returncode 37\)"):
        ma._run_in_process_group(
            [sys.executable, "-c", script], "", timeout_seconds=1, cwd=None, env={}
        )


@posix_only
def test_isolated_supervisor_without_site_packages(tmp_path: Path) -> None:
    reader, writer = os.pipe()
    try:
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(_SUBREAPER_PATH),
                    str(writer),
                    sys.executable,
                    "-c",
                    "raise SystemExit(37)",
                ],
                pass_fds=(writer,),
                cwd=tmp_path,
                env={},
                timeout=15,
                capture_output=True,
                check=False,
            )
        finally:
            os.close(writer)
        assert result.returncode == 37, result.stderr
        assert ma._read_spawn_status(reader) == "X37"
    finally:
        os.close(reader)


@posix_only
def test_pipe_fds_closed_exactly_once_on_cancel_pipe_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status pipe ends must close exactly once when the cancel os.pipe() fails."""
    real_pipe = os.pipe
    real_close = os.close
    created: list[int] = []
    closed: list[int] = []

    def _pipe_fail_second() -> tuple[int, int]:
        if created:
            raise OSError(errno.EMFILE, "too many open files")
        r, w = real_pipe()
        created.extend((r, w))
        return r, w

    def _tracked_close(fd: int) -> None:
        if fd in created:
            closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(ma.os, "pipe", _pipe_fail_second)
    monkeypatch.setattr(ma.os, "close", _tracked_close)

    before_fds = _open_fd_count()
    adapter = ExternalCommandAdapter([sys.executable, "-c", "pass"], timeout_seconds=5.0)
    with pytest.raises(OSError, match="too many open files"):
        adapter.propose(_make_problem(), "none")

    assert len(created) == 2
    assert sorted(closed) == sorted(created)
    assert len(closed) == 2
    assert _open_fd_count() == before_fds


@posix_only
@pytest.mark.parametrize("slow", [False, True], ids=["status_eof", "timeout_cancel"])
def test_fork_during_communicate_does_not_delay_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow: bool
) -> None:
    """An unrelated fork keeps inherited writers open past the command deadline."""
    pid_file = tmp_path / "target.pid"
    script = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "time.sleep(10)"
        if slow
        else "print('ok')"
    )
    original = subprocess.Popen[str].communicate
    holder: int | None = None

    def communicate_with_fork(
        proc: subprocess.Popen[str], input: str, timeout: float
    ) -> tuple[str, str]:
        nonlocal holder
        if slow:
            _wait_for_file(pid_file)
        holder = os.fork()
        if holder == 0:
            try:
                time.sleep(5)
            finally:
                os._exit(0)
        return original(proc, input=input, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate_with_fork)
    command = [sys.executable, "-B", "-c", script]
    started = time.monotonic()
    try:
        if slow:
            with pytest.raises(ModelAdapterError, match=r"timed out.*child returncode -15"):
                ma._run_in_process_group(command, "", timeout_seconds=0.3, cwd=None, env=None)
            assert _pid_gone(int(pid_file.read_text()))
        else:
            result = ma._run_in_process_group(command, "", timeout_seconds=1, cwd=None, env=None)
            assert result == (0, "ok\n", "")
        assert time.monotonic() - started < 2.0
        assert holder is not None
    finally:
        if holder is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(holder, signal.SIGKILL)
            os.waitpid(holder, 0)


@posix_only
def test_fork_before_popen_does_not_delay_status_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fork between os.pipe() and Popen inherits status_write; reading must not block."""
    real_popen = subprocess.Popen
    holder: int | None = None

    def popen_with_pre_fork(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        nonlocal holder
        if holder is None:
            holder = os.fork()
            if holder == 0:
                try:
                    time.sleep(5)
                finally:
                    os._exit(0)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(ma.subprocess, "Popen", popen_with_pre_fork)
    command = [sys.executable, "-B", "-c", "print('ok')"]
    started = time.monotonic()
    try:
        result = ma._run_in_process_group(command, "", timeout_seconds=1.0, cwd=None, env=None)
        assert result == (0, "ok\n", "")
        assert time.monotonic() - started < 1.5
        assert holder is not None
    finally:
        if holder is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(holder, signal.SIGKILL)
            os.waitpid(holder, 0)
