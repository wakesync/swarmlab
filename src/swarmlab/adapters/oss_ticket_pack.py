"""Offline OSS micro-repos. Local subprocess isolation is not a sandbox.

Production requires a Firecracker Witness boundary with a separate candidate UID,
no access to parent memory, pack mounts or credentials, and resource limits.
Only individual call inputs cross that boundary, never expected values."""

import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NoReturn, cast

PACK = Path(__file__).resolve().parents[3] / "problems/oss-ticket-pack-v1"
# Exact lock bytes, checked by scripts/spec_lock.py: a fixture and the lock cannot drift together.
LOCK_SHA256 = "438b4ef00a2933e73ff73d29bc8598f56f2017aa7d802a3ac2d3413e5a644b5a"
TRAIN = ("query", "release", "settings", "backoff", "records", "patcher", "routes", "chunks")
HELD_OUT = ("ledger", "window", "calendar_run", "pointer")
_MAX_FILE_BYTES = 1024 * 1024
_MAX_SUBMISSION_BYTES = 1024 * 1024
_MAX_GIT_OUTPUT_BYTES = 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 65_536
_REAP_TIMEOUT_S = 5.0
# ``Popen.returncode`` for a lost status. No real exit code or signal has this value.
_LOST_STATUS = sys.maxsize


@dataclass(frozen=True)
class TicketResult:
    """One verifier result. It is true only for an accepted submission.

    ``infra_error`` is set when the verifier itself failed. The submission is then
    unmeasured, not wrong.
    """

    passed: bool
    failures: tuple[dict[str, object], ...] = ()
    infra_error: str | None = None

    def __bool__(self) -> bool:
        return self.passed


class _InfraError(RuntimeError):
    """The pinned pack no longer behaves as pinned, so no submission can be judged."""


_FAILURES = (OSError, ValueError, RecursionError, subprocess.SubprocessError, _InfraError)


def _infra(exc: Exception) -> TicketResult:
    return TicketResult(False, infra_error=f"{type(exc).__name__}: {exc}"[:500])


class _OutputLimit(subprocess.SubprocessError):
    """The child wrote more than its output cap."""


class _CleanupError(subprocess.SubprocessError):
    """The child or its group could not be safely started, verified, killed or reaped."""


def _exclusive_reaping() -> bool:
    """True if ``SIGCHLD`` has its default action, so an exited child stays ours until we reap it.

    An ignored signal makes the kernel reap children, and a handler may reap them. Either frees
    the PID and group ID before our kill. ``getsignal`` gives None for a handler that Python did
    not install, which is refused too.

    Python cannot see everything. We assume that no other thread waits for any child, such as
    with ``waitpid(-1)``, and that no native code changes the action of ``SIGCHLD`` or sets
    ``SA_NOCLDWAIT`` after the interpreter starts. A child lost that way fails the call when we
    notice it, but a PID reused between a check and its signal would go unnoticed.
    """
    return signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL


def _require_exclusive_reaping() -> None:
    """Refuse to start a child that something else could reap."""
    if not _exclusive_reaping():
        raise _CleanupError("SIGCHLD does not have its default action")


def _owns_child(pid: int) -> bool:
    """True only if ``pid`` is our unreaped child, so the PID cannot have been recycled."""
    if type(pid) is not int or pid <= 1:
        return False
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    except OSError:
        return False
    return True


def _owns_group(pid: int) -> bool:
    """True only if ``pid`` is our unreaped child and leads a group other than ours.

    ``killpg(1)`` signals every process we may signal and ``killpg(0)`` signals our own group.
    The action of ``SIGCHLD`` is checked again, because it may have changed since the spawn.
    """
    try:
        return (
            _exclusive_reaping()
            and _owns_child(pid)
            and os.getpgid(pid) == pid
            and os.getpgrp() != pid
        )
    except OSError:
        return False


def _reap(proc: subprocess.Popen[bytes]) -> str | None:
    """Reap our child within ``_REAP_TIMEOUT_S`` and return what went wrong, if anything.

    ``Popen.wait`` reports status 0 for a child that something else reaped. This does not. It
    records ``_LOST_STATUS``, because ``Popen.__del__`` waits again while there is no return code,
    and the PID may belong to another child by then.
    """
    deadline = time.monotonic() + _REAP_TIMEOUT_S
    while proc.returncode is None:
        try:
            pid, status = os.waitpid(proc.pid, os.WNOHANG)
        except OSError:
            proc.returncode = _LOST_STATUS
            return "child exit status was lost"
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
        elif time.monotonic() >= deadline:
            return "child could not be reaped"
        else:
            time.sleep(0.001)
    return None


def _terminate(proc: subprocess.Popen[bytes]) -> str | None:
    """Kill the verified group, then reap its leader. Return the first failure, if any.

    Without a verified group, or if its kill fails, only our own unreaped child is killed.
    ``Popen.kill`` polls first. It may reap the child, or record status 0 for a lost one, so
    ``error`` is kept whatever the return code says.
    """
    error = None
    if _owns_group(proc.pid):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError as exc:
            error = f"group kill failed: {type(exc).__name__}"
    else:
        error = "unverified child process group"
    if error and _owns_child(proc.pid):
        with contextlib.suppress(OSError):
            proc.kill()
    for stream in (proc.stdin, proc.stdout):
        if stream:
            with contextlib.suppress(OSError):
                stream.close()
    unreaped = _reap(proc)
    return error or unreaped


@contextlib.contextmanager
def _supervised(proc: subprocess.Popen[bytes]) -> Generator[None]:
    """Leave no child behind, in bounded time. ``Popen.__exit__`` would wait without limit.

    A failed cleanup replaces the result and any ordinary error, because a surviving process
    is a verifier failure and not a property of the submission.
    """
    # Checked before any wait or signal: ``waitpid(-1)`` would reap an unrelated child.
    if type(proc.pid) is not int or proc.pid <= 1:
        raise ValueError("invalid child process group")
    try:
        yield
    except Exception as exc:
        if error := _terminate(proc):
            raise _CleanupError(error) from exc
        raise
    except BaseException:
        _terminate(proc)
        raise
    if error := _terminate(proc):
        raise _CleanupError(error)


def _run_bounded(
    command: list[str],
    data: bytes,
    timeout_s: float,
    limit: int | None,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> bytes:
    """Run a child in its own process group and return at most ``limit`` bytes of stdout.

    With ``limit=None`` stdout is discarded. The group is killed before its leader is
    reaped, so the group id cannot have been reused. If that cleanup fails, the call raises
    instead of returning output. The selector exists before the child does, so its failure
    cannot leave a child outside the deadline and the cleanup.
    """
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 600:
        raise ValueError("invalid timeout")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= _MAX_GIT_OUTPUT_BYTES):
        raise ValueError("invalid output limit")
    if len(data) > 8 * _MAX_FILE_BYTES:
        raise ValueError("oversize input")
    deadline = time.monotonic() + timeout_s
    out = bytearray()
    pending = memoryview(data)
    with selectors.DefaultSelector() as selector:
        _require_exclusive_reaping()
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL if limit is None else subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=cwd,
            env=env,
            pass_fds=pass_fds,
            start_new_session=True,
        )
        with _supervised(proc):
            assert proc.stdin
            os.set_blocking(proc.stdin.fileno(), False)
            selector.register(proc.stdin, selectors.EVENT_WRITE)
            if proc.stdout:
                os.set_blocking(proc.stdout.fileno(), False)
                selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                for key, _ in selector.select(remaining):
                    if key.fileobj is proc.stdin:
                        try:
                            pending = pending[os.write(key.fd, pending[:65536]) :]
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            pending = pending[:0]
                        if not pending:
                            selector.unregister(proc.stdin)
                            proc.stdin.close()
                        continue
                    assert proc.stdout and limit is not None
                    try:
                        chunk = os.read(key.fd, min(65536, limit + 1 - len(out)))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stdout)
                    out += chunk
                    if len(out) > limit:
                        raise _OutputLimit("child output exceeds its limit")
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                time.sleep(0.001)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return bytes(out)


# The Witness guest mounts this file without the other packs and imports it as a top-level
# module, so it cannot share helpers with them.
def _read_regular(path: Path, limit: int = _MAX_FILE_BYTES) -> bytes:
    """Read one single-link regular file, not a final symlink, up to ``limit`` bytes."""
    if type(limit) is not int or not 0 <= limit <= _MAX_FILE_BYTES:
        raise ValueError("invalid file limit")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a regular file")
        if info.st_size > limit:
            raise ValueError("oversize file")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversize file")
    return data


def _git(repo: Path, *args: str, patch: bytes = b"") -> bytes:
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Ticket Pack"
        env[f"GIT_{role}_EMAIL"] = "pack@example.invalid"
        env[f"GIT_{role}_DATE"] = "2025-01-01T00:00:00Z"
    return _run_bounded(["git", *args], patch, 10, _MAX_GIT_OUTPUT_BYTES, cwd=repo, env=env)


def _check_ticket(ticket_id: str, allow_held_out: bool) -> None:
    if ticket_id in HELD_OUT and allow_held_out is not True:
        raise ValueError("held-out ticket requires allow_held_out=True")
    if ticket_id not in TRAIN + HELD_OUT:
        raise ValueError(ticket_id)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(_name: str) -> NoReturn:
    raise ValueError("non-finite JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _strict_json(raw: str | bytes) -> Any:
    """Parse JSON with byte, node and depth limits, unique keys and finite numbers."""
    data = raw.encode() if isinstance(raw, str) else raw
    if len(data) > _MAX_FILE_BYTES:
        raise ValueError("oversize JSON")
    remaining = _MAX_JSON_NODES

    def visit(item: object, depth: int) -> None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > _MAX_JSON_DEPTH:
            raise ValueError("JSON structure limit")
        if isinstance(item, dict):
            for value in cast(dict[str, object], item).values():
                visit(value, depth + 1)
        elif isinstance(item, list):
            for child in cast(list[object], item):
                visit(child, depth + 1)

    try:
        parsed = json.loads(
            data.decode(),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON structure limit") from exc
    visit(parsed, 0)
    return parsed


def _cases(raw: bytes) -> dict[str, list[dict[str, object]]]:
    cases: object = _strict_json(raw)
    if not isinstance(cases, dict):
        raise ValueError("invalid cases")
    for suite in ("public", "regression", "hidden"):
        rows = cast(dict[str, object], cases).get(suite)
        if not isinstance(rows, list) or not 1 <= len(cast(list[object], rows)) <= 256:
            raise ValueError("invalid case count")
        for row in cast(list[object], rows):
            if type(row) is not dict or "inputs" not in row or "expected" not in row:
                raise ValueError("invalid case")
    return cast(dict[str, list[dict[str, object]]], cases)


def _load(ticket_id: str) -> dict[str, bytes]:
    lock = PACK / "lock.json"
    ticket_dir = PACK / ticket_id
    if (
        PACK.is_symlink()
        or not PACK.is_dir()
        or ticket_dir.is_symlink()
        or not ticket_dir.is_dir()
        or lock.is_symlink()
        or not lock.is_file()
    ):
        raise ValueError("missing or symlinked pack entry")
    pack_root = PACK.resolve()
    lock_bytes = _read_regular(lock)
    if hashlib.sha256(lock_bytes).hexdigest() != LOCK_SHA256:
        raise ValueError("lock.json digest mismatch")
    raw_lock: object = _strict_json(lock_bytes)
    if not isinstance(raw_lock, dict):
        raise ValueError("malformed lock.json")
    raw_hashes = cast(dict[str, object], raw_lock).get("sha256")
    if not isinstance(raw_hashes, dict):
        raise ValueError("malformed lock.json")
    hashes = cast(dict[str, object], raw_hashes)
    files: dict[str, bytes] = {}
    for name in (
        "bases.json",
        "ticket.json",
        f"{ticket_id}.py.txt",
        "public.py.txt",
        "regression.py.txt",
        "cases.json",
    ):
        key = name if name == "bases.json" else f"{ticket_id}/{name}"
        path = PACK / key
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(pack_root):
            raise ValueError("missing or linked fixture")
        data = _read_regular(path)
        expected = hashes.get(key)
        if not isinstance(expected, str) or expected != hashlib.sha256(data).hexdigest():
            raise ValueError("fixture digest mismatch")
        files[name] = data
    return files


def materialize_ticket(ticket_id: str, repo: Path, *, allow_held_out: bool = False) -> Path:
    """Create a pinned worker checkout without grader-only cases.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see raises ``subprocess.SubprocessError``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    _check_ticket(ticket_id, allow_held_out)
    return _checkout(ticket_id, repo, _load(ticket_id))


def _checkout(ticket_id: str, repo: Path, files: dict[str, bytes]) -> Path:
    meta = _strict_json(files["ticket.json"])
    held = ticket_id in HELD_OUT
    if meta["never_train"] is not held or meta["split"] != ("held_out" if held else "train"):
        raise ValueError("split drift")
    repo.mkdir(parents=True)
    _git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
    for name in ("ticket.json", f"{ticket_id}.py", "public.py", "regression.py"):
        source = files[(name if name == "ticket.json" else name + ".txt")]
        (repo / name).write_bytes(source)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", ticket_id)
    pins = _strict_json(files["bases.json"])
    if _git(repo, "rev-parse", "HEAD").decode().strip() != pins[ticket_id]:
        raise ValueError("base drift")
    return repo


_CHILD = Path(__file__).with_name("_ticket_child.py").read_text()


def _matches(repo: Path, ticket: str, case: dict[str, object]) -> bool:
    # One bounded message per invocation. stdout/stderr cannot signal success.
    reader, writer = socket.socketpair()
    with reader, writer, TemporaryDirectory() as empty:
        os.chmod(empty, 0o500)
        source = _read_regular(repo / f"{ticket}.py").decode("utf-8")
        fd = writer.fileno()
        nonce = secrets.token_hex(16)
        # Keep stdin a pipe. A file would let the candidate rewind to the nonce.
        command = [sys.executable, "-I", "-S", "-B", "-c", _CHILD, ticket, str(fd)]
        message = json.dumps([source, case["inputs"], nonce]).encode()
        try:
            _run_bounded(command, message, 5, None, cwd=Path(empty), env={}, pass_fds=(fd,))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            return False
        writer.close()
        reader.settimeout(1)
        with reader.makefile("rb") as stream:
            payload = stream.read(4097)
        if not payload or len(payload) > 4096:
            return False
        try:
            envelope: object = _strict_json(payload)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return False
        if not isinstance(envelope, dict):
            return False
        env_map = cast(dict[str, object], envelope)
        got_nonce = env_map.get("nonce")
        if (
            set(env_map) != {"nonce", "value"}
            or not isinstance(got_nonce, str)
            or not got_nonce.isascii()
            or not hmac.compare_digest(got_nonce, nonce)
        ):
            return False
        actual: object = env_map["value"]
        if case.get("result_only"):
            if not isinstance(actual, list):
                return False
            pair = cast(list[object], actual)
            if len(pair) != 2:
                return False
            actual = pair[0]
        expected = json.dumps(case["expected"], sort_keys=True, allow_nan=False)
        try:
            return json.dumps(actual, sort_keys=True, allow_nan=False) == expected
        except (ValueError, RecursionError):
            return False


def _require_working_baseline(
    ticket_id: str, files: dict[str, bytes], cases: dict[str, list[dict[str, object]]]
) -> None:
    """Raise unless the pinned base passes its public cases.

    A crashed child looks the same for a broken host and a broken submission. Only
    a baseline that still works puts the blame on the submission.
    """
    with TemporaryDirectory() as tmp:
        repo = Path(tmp)
        (repo / f"{ticket_id}.py").write_bytes(files[f"{ticket_id}.py.txt"])
        if not cases["public"] or not all(_matches(repo, ticket_id, c) for c in cases["public"]):
            raise _InfraError("the pinned baseline fails its public cases")


def _unchanged(path: Path, data: bytes) -> bool:
    try:
        return _read_regular(path, len(data)) == data
    except ValueError:
        return False


def _encode_submission(text: str) -> bytes | None:
    """Return the UTF-8 encoding, or None if it is impossible or over the byte limit.

    A character takes one to four bytes, so the cheap character count only avoids encoding
    a text that is certainly too large.
    """
    if type(text) is not str or len(text) > _MAX_SUBMISSION_BYTES or len(text.splitlines()) > 65536:
        return None
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return data if len(data) <= _MAX_SUBMISSION_BYTES else None


def verify_visible_cases(
    ticket_id: str, source: str, *, allow_held_out: bool = False
) -> TicketResult:
    """Grade the public and regression cases, which the worker checkout already shows.

    ``failures`` lists the failing cases. Never reports the hidden suite. This
    executes code, not a sandbox.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see is reported as ``infra_error``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    _check_ticket(ticket_id, allow_held_out)
    data = _encode_submission(source)
    if data is None:
        return TicketResult(False)
    try:
        files = _load(ticket_id)
        cases = _cases(files["cases.json"])
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / f"{ticket_id}.py").write_bytes(data)
            failures: tuple[dict[str, object], ...] = tuple(
                {"suite": suite, "inputs": case["inputs"], "expected": case["expected"]}
                for suite in ("public", "regression")
                for case in cases[suite]
                if not _matches(repo, ticket_id, case)
            )
        if failures:
            _require_working_baseline(ticket_id, files, cases)
        return TicketResult(not failures, failures)
    except _FAILURES as exc:
        return _infra(exc)


def verify_ticket_patch(
    ticket_id: str, patch_diff: str, *, allow_held_out: bool = False
) -> TicketResult:
    """Grade a unified diff in a fresh repo. This executes code, not a sandbox.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see is reported as ``infra_error``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    _check_ticket(ticket_id, allow_held_out)
    rejected = TicketResult(False)
    patch = _encode_submission(patch_diff)
    if patch is None:
        return rejected
    try:
        files = _load(ticket_id)
        cases = _cases(files["cases.json"])
        with TemporaryDirectory() as tmp:
            repo = _checkout(ticket_id, Path(tmp) / "repo", files)
            _require_working_baseline(ticket_id, files, cases)
            for suite in ("regression", "hidden"):
                if not cases[suite] or all(_matches(repo, ticket_id, c) for c in cases[suite]):
                    raise _InfraError(f"the pinned baseline passes its {suite} cases")
            # Apply only to the index. Export just the allowed regular blob, never
            # candidate paths, links, test files or mode changes.
            try:
                _git(repo, "apply", "--cached", "-", patch=patch)
            except subprocess.CalledProcessError:
                # Raises when git cannot write at all. Otherwise the patch is at fault.
                _git(repo, "hash-object", "-w", "--stdin", patch=b"probe")
                return rejected
            name = f"{ticket_id}.py"
            try:
                if _git(repo, "diff", "--cached", "--name-only", "-z") != name.encode() + b"\0":
                    return rejected
                if not _git(repo, "ls-files", "-s", name).startswith(b"100644 "):
                    return rejected
                source = _git(repo, "show", ":" + name)
                source.decode("utf-8")
            except (_OutputLimit, UnicodeDecodeError):
                # A small binary delta can expand to a huge blob. The patch is at fault.
                return rejected
            (repo / name).write_bytes(source)
            frozen = {
                repo / item: _read_regular(repo / item)
                for item in (name, "ticket.json", "public.py", "regression.py")
            }
            for suite in ("regression", "public", "hidden"):
                for case in cases[suite]:
                    if not _matches(repo, ticket_id, case):
                        _require_working_baseline(ticket_id, files, cases)
                        return rejected
                    if any(
                        p.is_symlink() or not p.is_file() or not _unchanged(p, data)
                        for p, data in frozen.items()
                    ):
                        return rejected
            return TicketResult(True)
    except _FAILURES as exc:
        return _infra(exc)
