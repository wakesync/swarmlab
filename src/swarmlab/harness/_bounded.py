"""Shared harness boundaries, including standalone code for isolated workers."""

import json
import math
import os
import secrets
import stat
from contextlib import suppress


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def profiler_rows(text: str) -> object:
    # Legacy profilers emit NaN/Infinity for unavailable samples. Reject those
    # rows without losing the other samples; never convert constants to floats.
    def reject_sample(_: str) -> None:
        return None

    return json.loads(
        text, parse_constant=reject_sample, parse_float=_number, object_pairs_hook=_unique
    )


def loads(text: str | bytes) -> object:
    if len(text) > 4 << 20:
        raise ValueError("oversized JSON")
    return json.loads(text, parse_constant=_number, parse_float=_number, object_pairs_hook=_unique)


def publish(
    directory: int, name: str, data: bytes, *, mode: int | None = None, durable: bool = True
) -> None:
    if name in ("", ".", "..") or "/" in name or "\x00" in name:
        raise ValueError("invalid publication name")
    with suppress(FileNotFoundError):
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("invalid publication target")
        if mode is None:
            mode = info.st_mode & 0o777
    tmp = ".pending-" + secrets.token_hex(16)
    fd = os.open(
        tmp,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o666 if mode is None else 0o600,
        dir_fd=directory,
    )
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
                if mode is not None:
                    os.fchmod(fd, mode)
                if durable:
                    os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
        if durable:
            with suppress(OSError):
                os.fsync(directory)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=directory)
        raise


# python -I guests cannot import the host harness. Keep the leader waitable
# until group teardown, even if both pipes close before the child exits.
GUEST_IO = r"""
import os, selectors, signal, stat, subprocess, time, contextlib, json, math

def bounded_run(args, *, env=None, input=None, check=False, timeout: float = 60.0):
    end = time.monotonic() + timeout
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as sel, contextlib.ExitStack() as stack:
        p = subprocess.Popen(args, env=env, start_new_session=True,
            stdin=subprocess.PIPE if input else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None:
                    stack.callback(stream.close)
            sel.register(p.stdout, selectors.EVENT_READ, out)
            sel.register(p.stderr, selectors.EVENT_READ, err)
            if input:
                pending = memoryview(input.encode())
                sel.register(p.stdin, selectors.EVENT_WRITE)
            while sel.get_map():
                left = end - time.monotonic()
                if left <= 0 or not (ready := sel.select(left)):
                    raise subprocess.TimeoutExpired(args, timeout)
                for key, events in ready:
                    if events & selectors.EVENT_WRITE:
                        try:
                            pending = pending[os.write(key.fd, pending[:4096]):]
                        except BrokenPipeError:
                            pending = pending[:0]
                        if not pending:
                            sel.unregister(key.fd)
                            p.stdin.close()
                    else:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fd)
                        elif len(key.data) + len(chunk) > 4 << 20:
                            raise ValueError('git output exceeds limit')
                        else:
                            key.data.extend(chunk)
            # EOF need not mean exit. WNOWAIT keeps the PID reserved for killpg.
            while not os.waitid(os.P_PID, p.pid, os.WEXITED|os.WNOHANG|os.WNOWAIT):
                if time.monotonic() >= end:
                    raise subprocess.TimeoutExpired(args, timeout)
                time.sleep(0.005)
        finally:
            try:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
            finally:
                p.wait()
    result = subprocess.CompletedProcess(args, p.returncode, out.decode(), err.decode(errors='replace'))
    if check:
        result.check_returncode()
    return result

def read_file(path, limit=4194304):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('invalid worker file')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read(limit+1)
        if len(data) != info.st_size:
            raise ValueError('worker file changed')
        return data.decode().replace('\r\n', '\n').replace('\r', '\n')
    finally:
        os.close(fd)

def write_file(path, text):
    import tempfile
    mode = 0o644
    with contextlib.suppress(FileNotFoundError):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode): raise ValueError("invalid worker file")
        mode = info.st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        try:
            with os.fdopen(fd, 'wb', closefd=False) as stream:
                stream.write(text.encode())
                stream.flush()
                os.fchmod(fd, mode)
                os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise

def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate key')
    return obj

def number(token):
    n = float(token)
    if not math.isfinite(n):
        raise ValueError('non-finite number')
    return n
"""
