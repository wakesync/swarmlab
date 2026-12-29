"""Subreaper supervisor for external model commands.

On POSIX, ``ExternalCommandAdapter`` never runs a command directly. It runs this
file as a script with
``sys.executable -I -B <this file> [--cancel-fd <fd>] <status_fd> <command...>``,
so the supervisor imports only the standard library and loads the pure-stdlib
``core/adapter_subreaper.py`` reducer directly by file path, ignoring ``PYTHON*``
variables, user site-packages, and any stale installed package on ``sys.path``,
and never writing bytecode. The supervisor:

1. Marks itself a child subreaper on Linux (``PR_SET_CHILD_SUBREAPER``), so any
   descendant orphaned under the command is reparented to it instead of init. If
   that fails on Linux, the command is NOT spawned: ``R<errno>`` is written to the
   status pipe and the supervisor exits with code 125.
2. Resets ``SIGCHLD`` to ``SIG_DFL``. An inherited ``SIG_IGN`` would make the kernel
   auto-reap children, so an exited command would no longer reserve its PID and
   process group ID, and ``ECHILD`` would stop meaning "every descendant is reaped".
   Blocks stop signals and checks both pending stop signals and the parent-to-
   supervisor cancellation pipe before launching the command. If cancellation
   already arrived during bootstrap (even when the parent ignored ``SIGTERM`` and
   an early signal was dropped), the command is NOT spawned: ``S<N>`` is written
   to the status pipe and the supervisor exits with ``128 + N``.
3. Spawns the command in a new process group with inherited stdin, stdout, and
   stderr (byte streams pass through untouched) and default signal dispositions.
4. Waits for the command to exit, for SIGTERM/SIGINT/SIGHUP from the parent (kept
   blocked and collected with ``sigtimedwait``), or for EOF on the cancellation
   pipe, without reaping the command first, so its process group ID cannot be
   recycled while it is still signalled. The group is only ever signalled while
   the leader is a confirmed, unreaped child of this process; once ownership of
   the leader is lost (it was reaped, or ``ECHILD`` was observed) its numeric
   group ID is never signalled again.
5. Signals the command's process group (SIGTERM, short grace, SIGKILL), SIGKILLs
   any other adopted children, and loops ``waitpid(-1)`` until ``ECHILD`` so every
   descendant is reaped before the supervisor exits.
6. Mirrors the command's exit status (exit code, or the same terminating signal)
   only when cleanup completed, and first writes it explicitly to the status pipe as
   ``X<returncode>`` (``subprocess`` convention: exit code, or ``-N`` for signal N;
   prefixed by ``S<N>:`` when stopped by a parent signal or cancel pipe). The parent
   treats that record as authoritative and fails closed without it, because a caller
   that ignores ``SIGCHLD`` makes the kernel auto-reap this supervisor and CPython
   then reports its own exit status as 0. If the reap deadline expires while
   children are still alive (``waitpid`` keeps returning 0), ``C`` is written to the
   status pipe and the supervisor exits with code 124; success is never reported in
   that case.

If the command cannot be spawned, ``E<ExceptionName> <errno>`` is written to the
status pipe and the supervisor exits with code 127. Both control pipes are marked
close-on-exec, so the command never inherits them, and the parent reads the status
pipe after the supervisor exits.

Non-Linux contract (weaker): there is no portable subreaper, so on macOS and other
POSIX systems only the command's own process group is signalled and reaped. A
descendant that leaves that group (for example with ``setsid``) is reparented to
init and is not killed or reaped by this supervisor. ``/proc`` is also unavailable
there, so the grace period always runs to its full length.
"""

from __future__ import annotations

import contextlib
import errno
import importlib.util
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast


class _ReportRecord(Protocol):
    def __call__(
        self,
        child: int | None,
        stop_signal: int | None,
        *,
        complete: bool,
        spawned: bool = True,
    ) -> str: ...


def _load_core_reducer() -> tuple[_ReportRecord, Callable[[str], bool]]:
    """Load core/adapter_subreaper.py directly so python -I never depends on sys.path."""
    core_path = Path(__file__).resolve().parents[1] / "core" / "adapter_subreaper.py"
    spec = importlib.util.spec_from_file_location("_swarmlab_adapter_subreaper_core", core_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {core_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return (
        cast(_ReportRecord, module.report_record),
        cast(Callable[[str], bool], module.should_signal_group),
    )


report_record, should_signal_group = _load_core_reducer()

_PR_SET_CHILD_SUBREAPER = 36
_TERM_GRACE_SECONDS = 2.0
_REAP_DEADLINE_SECONDS = 10.0
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_POLL_SECONDS = 0.05

EXIT_CLEANUP_INCOMPLETE = 124
EXIT_SUBREAPER_FAILED = 125
EXIT_SPAWN_FAILED = 127


def _enable_child_subreaper() -> bool:
    """Enable subreaping on Linux.

    Returns True once enabled and False on platforms without a subreaper (the weaker
    non-Linux contract). Raises ``OSError`` if enabling fails on Linux.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
    except (OSError, AttributeError) as exc:
        raise OSError(errno.ENOSYS, "prctl unavailable") from exc
    if int(prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)) != 0:
        err = ctypes.get_errno() or errno.EPERM
        raise OSError(err, os.strerror(err))
    return True


def _proc_stat_fields(pid: int) -> list[str] | None:
    """Return the /proc stat fields after ``comm`` (state is index 0), or None."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError:
        return None
    _, sep, rest = raw.rpartition(")")
    return rest.split() if sep else None


def _proc_pids() -> list[int]:
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    return [int(name) for name in names if name.isdigit()]


def _live_children(exclude: int) -> list[int]:
    """Unreaped, non-zombie direct children of this process (Linux /proc scan)."""
    me = os.getpid()
    found: list[int] = []
    for pid in _proc_pids():
        if pid == exclude:
            continue
        fields = _proc_stat_fields(pid)
        if fields is None or len(fields) < 2:
            continue
        if fields[0] not in ("Z", "X") and fields[1] == str(me):
            found.append(pid)
    return found


def _group_has_live_members(pgid: int) -> bool:
    if not os.path.isdir("/proc"):
        return True
    for pid in _proc_pids():
        fields = _proc_stat_fields(pid)
        if fields is None or len(fields) < 3:
            continue
        if fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            return True
    return False


def _leader_state(pid: int) -> str:
    """Classify the leader without reaping it.

    ``"running"`` and ``"exited"`` mean ``pid`` is still an unreaped child of this
    process, so its PID and process group ID are reserved. ``"lost"`` means it is no
    longer our child (``ECHILD``) and its numeric IDs may already be recycled.
    """
    try:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return "lost"
    return "running" if info is None else "exited"


def _target_exited(pid: int) -> bool:
    """True once ``pid`` has exited or is no longer our child; it is left unreaped."""
    return _leader_state(pid) != "running"


def _signal_owned_group(leader: int, signum: int) -> bool:
    """Signal ``leader``'s process group only while the leader is an unreaped child.

    Single-threaded and with ``SIGCHLD`` at ``SIG_DFL``, nothing else can reap the
    leader between the ownership check and ``killpg``, so the group ID cannot be
    recycled in between. Returns False (and sends nothing) once ownership is lost.
    """
    if not should_signal_group(_leader_state(leader)):
        return False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(leader, signum)
    return True


def _terminate_and_reap(target: int) -> tuple[int | None, bool]:
    """Kill the command's group and every adopted child; reap all.

    Returns ``(target_status, complete)``. ``complete`` is True only when
    ``waitpid(-1)`` reported ``ECHILD`` (no children left); it is False when the reap
    deadline expired while children were still alive.
    """
    leader_owned = _signal_owned_group(target, signal.SIGTERM)
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while leader_owned and time.monotonic() < deadline:
        if _target_exited(target) and not _group_has_live_members(target):
            break
        time.sleep(0.02)
    if leader_owned:
        leader_owned = _signal_owned_group(target, signal.SIGKILL)

    target_status: int | None = None
    leader_reaped = not leader_owned
    reap_deadline = time.monotonic() + _REAP_DEADLINE_SECONDS
    while True:
        # Orphans adopted through the subreaper bit are our children; pids taken
        # from our own unreaped children cannot have been recycled. Once the leader
        # is reaped, pass -1 so a recycled PID is never excluded.
        exclude_pid = target if not leader_reaped else -1
        for child in _live_children(exclude=exclude_pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(child, signal.SIGKILL)
        if not leader_reaped and not _signal_owned_group(target, signal.SIGKILL):
            # Group members that are not our children (non-Linux) only die by group
            # signal; stop signalling as soon as leader ownership is lost.
            leader_reaped = True
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return target_status, True
        if pid == 0:
            if time.monotonic() > reap_deadline:
                return target_status, False
            time.sleep(0.01)
            continue
        if pid == target and not leader_reaped:
            target_status = status
            leader_reaped = True


def _exit_like(status: int | None, stop_signal: int | None) -> None:
    if stop_signal is not None:
        os._exit(128 + stop_signal)
    if status is None:
        os._exit(1)
    if os.WIFSIGNALED(status):
        sig = os.WTERMSIG(status)
        with contextlib.suppress(OSError, ValueError):
            signal.signal(sig, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {sig})
            os.kill(os.getpid(), sig)
        os._exit(128 + sig)
    os._exit(os.waitstatus_to_exitcode(status))


def _cancel_signalled(cancel_fd: int | None) -> bool:
    """True once the parent closes or writes to the cancellation pipe."""
    if cancel_fd is None:
        return False
    try:
        os.read(cancel_fd, 1)
    except BlockingIOError:
        return False
    return True


def _poll_pending_stop_signal() -> int | None:
    sigtimedwait = getattr(signal, "sigtimedwait", None)
    if sigtimedwait is None:
        return None
    info = sigtimedwait(_STOP_SIGNALS, 0.0)
    return int(info.si_signo) if info is not None else None


def _wait_for_exit_or_stop(target: int, cancel_fd: int | None = None) -> int | None:
    """Block until ``target`` exits (left unreaped), a stop signal arrives, or cancel_fd closes."""
    sigtimedwait = getattr(signal, "sigtimedwait", None)
    if sigtimedwait is not None:
        while not _target_exited(target):
            pending = _poll_pending_stop_signal()
            if pending is not None:
                return pending
            if _cancel_signalled(cancel_fd):
                return int(signal.SIGTERM)
            info = sigtimedwait(_STOP_SIGNALS, _POLL_SECONDS)
            if info is not None:
                return int(info.si_signo)
        return None
    # Platforms without sigtimedwait (macOS): record signals in a flag and poll.
    received: list[int] = []
    for signum in _STOP_SIGNALS:
        signal.signal(signum, lambda num, _frame: received.append(num))
    signal.pthread_sigmask(signal.SIG_UNBLOCK, set(_STOP_SIGNALS))
    while not received and not _target_exited(target):
        if _cancel_signalled(cancel_fd):
            received.append(int(signal.SIGTERM))
            break
        time.sleep(_POLL_SECONDS)
    signal.pthread_sigmask(signal.SIG_BLOCK, set(_STOP_SIGNALS))
    return received[0] if received else None


def _report(status_fd: int, message: str) -> None:
    with contextlib.suppress(OSError):
        os.write(status_fd, message.encode("ascii", "replace"))


def _finish_status_fd(status_fd: int, message: str, cancel_fd: int | None = None) -> None:
    """Emit the final status record and close supervisor pipe ends once."""
    _report(status_fd, message)
    with contextlib.suppress(OSError):
        os.close(status_fd)
    if cancel_fd is not None:
        with contextlib.suppress(OSError):
            os.close(cancel_fd)


def _parse_args(argv: list[str]) -> tuple[int, int | None, list[str]]:
    if len(argv) >= 5 and argv[1] == "--cancel-fd":
        return int(argv[3]), int(argv[2]), argv[4:]
    return int(argv[1]), None, argv[2:]


def main(argv: list[str]) -> None:
    status_fd, cancel_fd, command = _parse_args(argv)
    os.set_inheritable(status_fd, False)
    if cancel_fd is not None:
        os.set_inheritable(cancel_fd, False)
        os.set_blocking(cancel_fd, False)

    try:
        _enable_child_subreaper()
    except OSError as exc:
        # Refuse to run the command without descendant-reaping guarantees.
        _finish_status_fd(status_fd, f"R{exc.errno or 0}", cancel_fd)
        os._exit(EXIT_SUBREAPER_FAILED)

    # An inherited SIG_IGN would let the kernel auto-reap the command, releasing its
    # PID and process group ID behind our back. Restore default handling first.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)

    # Stop signals stay blocked and are collected synchronously with sigtimedwait,
    # so no handler can interrupt the reap sequence.
    signal.pthread_sigmask(signal.SIG_BLOCK, set(_STOP_SIGNALS))
    for signum in _STOP_SIGNALS:
        signal.signal(signum, signal.SIG_DFL)

    # Check both pending stop signals and the level-triggered cancellation pipe
    # before spawning the target, so a parent with SIGTERM=SIG_IGN cannot lose a
    # bootstrap cancel and leave an orphan behind.
    boot_stop = _poll_pending_stop_signal()
    if boot_stop is None and _cancel_signalled(cancel_fd):
        boot_stop = int(signal.SIGTERM)
    if boot_stop is not None:
        record = report_record(None, boot_stop, complete=True, spawned=False)
        _finish_status_fd(status_fd, record, cancel_fd)
        os._exit(128 + boot_stop)

    try:
        target = os.posix_spawnp(
            command[0],
            command,
            dict(os.environ),
            setpgroup=0,
            setsigmask=(),
            setsigdef=(*_STOP_SIGNALS, signal.SIGPIPE, signal.SIGXFSZ, signal.SIGCHLD),
        )
    except (OSError, ValueError) as exc:
        _finish_status_fd(
            status_fd,
            f"E{type(exc).__name__} {getattr(exc, 'errno', None)}",
            cancel_fd,
        )
        os._exit(EXIT_SPAWN_FAILED)

    stop_signal = _wait_for_exit_or_stop(target, cancel_fd)
    status, complete = _terminate_and_reap(target)
    child = os.waitstatus_to_exitcode(status) if status is not None else None
    record = report_record(child, stop_signal, complete=complete)
    _finish_status_fd(status_fd, record, cancel_fd)
    if record.startswith("C"):
        os._exit(EXIT_CLEANUP_INCOMPLETE)
    _exit_like(status, stop_signal)


if __name__ == "__main__":
    main(sys.argv)
