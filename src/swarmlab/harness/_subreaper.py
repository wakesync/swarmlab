"""Stdlib-only subreaper supervisor for external model commands.

On POSIX, ``ExternalCommandAdapter`` never runs a command directly. It runs this
file as a script with ``sys.executable -I -B <this file> <status_fd> <command...>``,
so the supervisor imports only the standard library, ignores ``PYTHON*`` variables
and user site-packages, and never writes bytecode. The supervisor:

1. Marks itself a child subreaper on Linux (``PR_SET_CHILD_SUBREAPER``), so any
   descendant orphaned under the command is reparented to it instead of init.
2. Spawns the command in a new process group with inherited stdin, stdout, and
   stderr (byte streams pass through untouched) and default signal dispositions.
3. Waits for the command to exit, or for SIGTERM, SIGINT, or SIGHUP from the
   parent (kept blocked and collected with ``sigtimedwait``), without reaping the command first, so its process group ID cannot be
   recycled while it is still signalled.
4. Signals the command's process group (SIGTERM, short grace, SIGKILL), SIGKILLs
   any other adopted children, and loops ``waitpid(-1)`` until ``ECHILD`` so every
   descendant is reaped before the supervisor exits.
5. Mirrors the command's exit status (exit code, or the same terminating signal).

If the command cannot be spawned, ``E<ExceptionName> <errno>`` is written to the
status pipe and the supervisor exits with code 127.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import time

_PR_SET_CHILD_SUBREAPER = 36
_TERM_GRACE_SECONDS = 2.0
_REAP_DEADLINE_SECONDS = 10.0
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_POLL_SECONDS = 0.05


def _set_child_subreaper() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return int(libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)) == 0
    except (OSError, AttributeError):
        return False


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


def _target_exited(pid: int) -> bool:
    """True once ``pid`` has exited; it is left unreaped (WNOWAIT)."""
    try:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return True
    return info is not None


def _signal_group(pgid: int, signum: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signum)


def _terminate_and_reap(target: int) -> int | None:
    """Kill the command's group and every adopted child; reap all. Return target status."""
    # The target is still unreaped here, so ``target`` is a reserved process group ID.
    _signal_group(target, signal.SIGTERM)
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while time.monotonic() < deadline:
        if _target_exited(target) and not _group_has_live_members(target):
            break
        time.sleep(0.02)
    _signal_group(target, signal.SIGKILL)

    target_status: int | None = None
    reap_deadline = time.monotonic() + _REAP_DEADLINE_SECONDS
    while True:
        # Orphans adopted through the subreaper bit are our children; pids taken
        # from our own unreaped children cannot have been recycled.
        for child in _live_children(exclude=target):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(child, signal.SIGKILL)
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            if time.monotonic() > reap_deadline:
                break
            time.sleep(0.01)
            continue
        if pid == target:
            target_status = status
    return target_status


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


def _wait_for_exit_or_stop(target: int) -> int | None:
    """Block until ``target`` exits (left unreaped) or a stop signal arrives."""
    sigtimedwait = getattr(signal, "sigtimedwait", None)
    if sigtimedwait is not None:
        while not _target_exited(target):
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
        time.sleep(_POLL_SECONDS)
    signal.pthread_sigmask(signal.SIG_BLOCK, set(_STOP_SIGNALS))
    return received[0] if received else None


def main(argv: list[str]) -> None:
    status_fd = int(argv[1])
    command = argv[2:]
    os.set_inheritable(status_fd, False)
    _set_child_subreaper()

    # Stop signals stay blocked and are collected synchronously with sigtimedwait,
    # so no handler can interrupt the reap sequence.
    signal.pthread_sigmask(signal.SIG_BLOCK, set(_STOP_SIGNALS))

    try:
        target = os.posix_spawnp(
            command[0],
            command,
            dict(os.environ),
            setpgroup=0,
            setsigmask=(),
            setsigdef=(*_STOP_SIGNALS, signal.SIGPIPE, signal.SIGXFSZ),
        )
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.write(status_fd, f"E{type(exc).__name__} {exc.errno}".encode())
        os._exit(127)
    os.close(status_fd)

    stop_signal = _wait_for_exit_or_stop(target)

    status = _terminate_and_reap(target)
    _exit_like(status, stop_signal)


if __name__ == "__main__":
    main(sys.argv)
