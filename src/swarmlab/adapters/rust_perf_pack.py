"""Offline Rust kernels. Run only in a disposable, isolated Linux Witness guest.

This is a source-only adapter, not a patch applier or a security attestation.
Only the materialized files belong in agent workspaces. Never expose the pack.
"""

import contextlib
import errno
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Literal

_PACK = Path(__file__).resolve().parents[3] / "problems" / "rust-perf-pack-v1"
_LOCK = "9c8b5111fbd0474e5dc3047a982321e3475b19e8977b7ceecb54c759855c0cbc"
_LIMIT = 32768
_REAP_TIMEOUT_S = 5.0
# Budget for waiting on the four compiler runs and the driver, five times ``_DRIVER_LIMIT_S``.
# They share it, because a small limit for each would mostly measure the load of the host. It does
# not strictly limit the elapsed time: starting and killing processes, file access and cleanup
# can add to it. Each process also has a limit of 12 CPU seconds, which stops a busy compiler.
_WALL_LIMIT_S = 75.0
_DRIVER_LIMIT_S = 15.0
_DETAIL_LIMIT = 300
# Every fixed text this module gives a ``ValueError`` or ``SubprocessError``. Those types do not
# show who raised them, so ``Result.detail`` quotes no other text of theirs.
_OWN_TEXTS = frozenset(
    {
        "assignment drift",
        "driver output exceeds its limit",
        "expected empty destination",
        "invalid child process group",
        "invalid directory",
        "invalid pack",
        "invalid repetitions",
        "invalid source",
        "invalid task id",
        "invalid timing",
        "invalid timing report",
        "not a regular file",
        "size or digest mismatch",
        "split not permitted",
        "symlink destination",
        "symlink workspace",
        "unexpected files",
        "unexpected pack entry",
        "unknown or unavailable task",
        "unreadable pack",
        "unsupported macro",
        "unsupported syntax",
    }
)
# ``Popen.returncode`` for a lost status. No real exit code or signal has this value.
_LOST_STATUS = sys.maxsize
CALIBRATION_SEED = 0x76BE1234
Split = Literal["train", "held_out"]


@dataclass(frozen=True)
class Task:
    task_id: str
    split: Split
    never_train: bool
    family: str
    description: str


@dataclass(frozen=True)
class Result:
    verdict: Literal["pass", "fail"] = "fail"
    public_passed: bool = False
    hidden_passed: bool = False
    speedup: float | None = None
    improved: bool = False
    abba_ns: tuple[tuple[int, ...], ...] = ()
    error: str = ""
    seed: int = CALIBRATION_SEED
    # True if the result says something about the submission: a completed measurement, a refused
    # source or a wrong output. A failed compiler or driver run is not, because a full disk
    # looks the same as a bad program.
    conclusive: bool = False
    # Why a result is not conclusive: the stage, its duration and the kind of failure. For logs
    # only. It never holds compiler output, which quotes the source, or a path.
    detail: str = ""


def _read(path: Path, digest: str | None = None) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("not a regular file")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        data = handle.read(_LIMIT + 1)
    if len(data) > _LIMIT or (digest and hashlib.sha256(data).hexdigest() != digest):
        raise ValueError("size or digest mismatch")
    return data


def verify_rust_perf_lock(pack_dir: Path = _PACK) -> None:
    """Pin exact lock bytes before parsing (including key uniqueness and paths)."""
    try:
        if pack_dir.is_symlink() or not pack_dir.is_dir():
            raise ValueError("invalid pack")
        files: dict[str, str] = json.loads(_read(pack_dir / "lock.json", _LOCK))
        expected = {pack_dir / name for name in files} | {pack_dir / "lock.json"}
        dirs = {p.parent for p in expected}
        for folder in dirs:
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("invalid directory")
            with os.scandir(folder) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_symlink() or (path not in expected and path not in dirs):
                        raise ValueError("unexpected pack entry")
        for name, digest in files.items():
            _read(pack_dir / name, digest)
    except OSError as exc:
        raise ValueError("unreadable pack") from exc


def list_tasks(split: Split | None = "train", *, allow_held_out: bool = False) -> tuple[Task, ...]:
    if split not in ("train", "held_out", None) or (
        split != "train" and allow_held_out is not True
    ):
        raise ValueError("split not permitted")
    verify_rust_perf_lock(_PACK)
    files: dict[str, str] = json.loads(_read(_PACK / "lock.json", _LOCK))
    manifest = json.loads(_read(_PACK / "manifest.json", files["manifest.json"]))
    return tuple(
        Task(**row)
        for row in manifest["tasks"]
        if (split is None or row["split"] == split)
        and (allow_held_out is True or not row["never_train"])
    )


def load_task(task_id: str, *, allow_held_out: bool = False) -> Task:
    if type(task_id) is not str:
        raise ValueError("invalid task id")
    for task in list_tasks(
        None if allow_held_out is True else "train", allow_held_out=allow_held_out
    ):
        if task.task_id == task_id:
            return task
    raise ValueError("unknown or unavailable task")


def _workspace(task_id: str, *, allow_held_out: bool = False) -> dict[str, bytes]:
    task = load_task(task_id, allow_held_out=allow_held_out)
    files: dict[str, str] = json.loads(_read(_PACK / "lock.json", _LOCK))
    name = f"{task.task_id}/target.rs"
    return {
        ".task": task.task_id.encode(),
        "target.rs": _read(_PACK / name, files[name]),
        "instructions.txt": _read(_PACK / "instructions.txt", files["instructions.txt"]),
    }


def materialize_task(task_id: str, dest_dir: Path, *, allow_held_out: bool = False) -> Path:
    workspace = _workspace(task_id, allow_held_out=allow_held_out)
    if dest_dir.is_symlink() or any(p.is_symlink() for p in dest_dir.parents):
        raise ValueError("symlink destination")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with os.scandir(dest_dir) as entries:
        if next(entries, None) is not None:
            raise ValueError("expected empty destination")
    for name, data in workspace.items():
        with (dest_dir / name).open("xb") as handle:
            handle.write(data)
    return dest_dir


# Unlike FP2's relative-to-base crate policy, there are no imports to preserve.
# Compile only this stripped, ASCII subset. No raw identifiers, literals with
# quotes, attributes, doc comments, module loading, FFI, or macro definitions.
_PRELUDE = """#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;
use alloc::{vec, vec::Vec};
"""
_FORBIDDEN = re.compile(
    r"\b(?:unsafe|extern|mod|use|std|static|impl|trait|macro_rules|macro|include|include_str|include_bytes|env|option_env|asm|global_asm)\b"
)


def _source(text: str) -> str:
    if type(text) is not str or not 0 < len(text) <= _LIMIT or not text.isascii():
        raise ValueError("invalid source")
    code = re.sub(r"//[^\n]*", "", text)
    if (
        not code.strip()
        or "/*" in code
        or re.search(r"""["'#\\\x00\r]""", code)
        or _FORBIDDEN.search(code)
    ):
        raise ValueError("unsupported syntax")
    for token in re.finditer(r"\b(\w+)\s*!(?!=)", code):
        if token[1] not in {"vec", "while", "if", "return", "else", "break", "match"}:
            raise ValueError("unsupported macro")
    return _PRELUDE + code


class _ToolchainError(Exception):
    """The required compiler configuration is unavailable."""


class _CleanupError(subprocess.SubprocessError):
    """The child or its group could not be safely started, verified, killed or reaped."""


class _StageNote(str):
    """Marks a note of ``_stage``, because anyone can add a note to an exception."""


@contextlib.contextmanager
def _stage(name: str) -> Generator[None]:
    """Note the stage and its duration on any error that leaves the block."""
    start = time.monotonic()
    try:
        yield
    except Exception as exc:
        exc.add_note(_StageNote(f"{name} after {time.monotonic() - start:.1f} s"))
        raise


def _describe(exc: BaseException) -> str:
    """Name a failure and its causes within ``_DETAIL_LIMIT`` characters.

    Only texts and notes of this module are used. Others may quote a path, a command or the output
    of the submission.
    """
    parts: list[str] = []
    link: BaseException | None = exc
    while link is not None and len(parts) < 4:
        text = type(link).__name__
        if isinstance(link, subprocess.CalledProcessError):
            text = f"exit code {link.returncode}"
            if link.returncode < 0:
                text = f"killed by signal {-link.returncode}"
        elif isinstance(link, subprocess.TimeoutExpired):
            text = "wall time limit reached"
        elif isinstance(link, OSError) and isinstance(link.errno, int):
            text += f" {errno.errorcode.get(link.errno, link.errno)}"
        elif isinstance(link, _ToolchainError | _CleanupError) or str(link) in _OWN_TEXTS:
            text += f": {link}"
        notes: list[object] = getattr(link, "__notes__", [])
        parts.append(" in ".join([text, *(n for n in notes if isinstance(n, _StageNote))]))
        link = link.__cause__
    return "; ".join(parts)[:_DETAIL_LIMIT]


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


def _run_driver(command: list[str], cwd: str, timeout_s: float) -> bytes:
    """Run the timing driver and stop it as soon as its output exceeds ``_LIMIT`` bytes."""
    deadline = time.monotonic() + timeout_s
    out = bytearray()
    with selectors.DefaultSelector() as selector:
        _require_exclusive_reaping()
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=cwd,
            env={},
            start_new_session=True,
        )
        with _supervised(proc):
            assert proc.stdout
            os.set_blocking(proc.stdout.fileno(), False)
            selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                for key, _ in selector.select(remaining):
                    try:
                        chunk = os.read(key.fd, _LIMIT + 1 - len(out))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stdout)
                    out += chunk
                    if len(out) > _LIMIT:
                        raise subprocess.SubprocessError("driver output exceeds its limit")
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                time.sleep(0.001)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return bytes(out)


def _run(baseline: str, source: str, reps: int, seed: int) -> str:
    rustc = shutil.which("rustc")
    if not rustc:
        raise _ToolchainError("missing rustc")
    files: dict[str, str] = json.loads(_read(_PACK / "lock.json", _LOCK))
    driver = _read(_PACK / "bench.rs", files["bench.rs"])
    deadline = time.monotonic() + _WALL_LIMIT_S

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired("rust kernel", _WALL_LIMIT_S)
        return left

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Give both arms the same cache-line alignment. Even identical inner
        # loops can time differently when the linker moves one across a line.
        common = [
            rustc,
            "--edition=2021",
            "-O",
            "-Cpanic=abort",
            "-Cllvm-args=--align-all-functions=6",
            "-Cllvm-args=--align-loops=64",
        ]
        options = {"PATH": "/usr/bin:/bin", "TMPDIR": tmp}
        limits = ["/usr/bin/prlimit", "--core=0", "--cpu=12", "--fsize=33554432"]

        def compile_rust(*args: str) -> None:
            # ``subprocess.run`` would report a compiler that something else reaped as a success.
            # A change during one run is caught before the next compiler or the driver starts.
            _require_exclusive_reaping()
            subprocess.run(
                [*limits, "--as=4294967296", "--", *common, *args],
                cwd=tmp,
                env=options,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=remaining(),
                check=True,
            )

        # Probe the actual option rather than rejecting newer compatible rustc builds.
        try:
            with _stage("flag probe"):
                compile_rust("--print", "cfg")
        except _CleanupError:
            raise  # Says nothing about the toolchain.
        except (OSError, subprocess.SubprocessError) as exc:
            raise _ToolchainError("rustc alignment flag probe failed") from exc
        (root / "candidate.rs").write_text(source, encoding="ascii")
        with _stage("candidate build"):
            compile_rust("--crate-type=rlib", "candidate.rs")
        (root / "baseline.rs").write_text(baseline, encoding="ascii")
        with _stage("baseline build"):
            compile_rust("--crate-type=rlib", "baseline.rs")
        (root / "bench.rs").write_bytes(driver)
        with _stage("driver build"):
            compile_rust(
                "bench.rs",
                "--extern",
                "candidate=libcandidate.rlib",
                "--extern",
                "baseline=libbaseline.rlib",
            )
        command = [*limits, "--as=268435456", "--", "./bench", str(reps), str(seed)]
        with _stage("driver run"):
            output = _run_driver(command, tmp, min(_DRIVER_LIMIT_S, remaining()))
            return output.decode("ascii").strip()


def _score(output: str, reps: int, changed: bool, seed: int = CALIBRATION_SEED) -> Result:
    if type(reps) is not int or not 1 <= reps <= 20 or len(output) > _LIMIT:
        raise ValueError("invalid timing report")
    if output in ("public", "hidden", "workload"):
        return Result(
            public_passed=output != "public",
            hidden_passed=output == "workload",
            error=output,
            seed=seed,
            conclusive=True,
        )
    lines = output.splitlines()
    if len(lines) != 4 * reps or any(not re.fullmatch(r"[0-9]{1,19}", x) for x in lines):
        raise ValueError("invalid timing")
    times = tuple(int(x) for x in lines)
    if min(times) <= 0 or max(times) >= 2**63:
        raise ValueError("invalid timing")
    rows = tuple(times[i : i + 4] for i in range(0, len(times), 4))
    ratios = sorted((a + d) / (b + c) for a, b, c, d in rows)
    speed = median(ratios)
    improved = changed and reps >= 5 and speed >= 1.15 and ratios[(reps - 1) // 4] > 1.05
    return Result("pass", True, True, speed, improved, rows, seed=seed, conclusive=True)


def verify_candidate(
    task_dir: Path,
    candidate_code: str,
    reps: int = 7,
    *,
    expected_task_id: str,
    seed: int,
    allow_held_out: bool = False,
) -> Result:
    """Grade full source against a trusted assignment, not an agent-selected task.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see gives a result that is not ``conclusive``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    if type(seed) is not int or not 0 < seed < 2**32:
        return Result(error="invalid seed")
    try:
        if type(reps) is not int or not 1 <= reps <= 20:
            raise ValueError("invalid repetitions")
        try:
            source = _source(candidate_code)
        except ValueError:
            error = "invalid submission or worker failure"
            return Result(error=error, seed=seed, conclusive=True)
        workspace = _workspace(expected_task_id, allow_held_out=allow_held_out)
        if task_dir.is_symlink() or any(p.is_symlink() for p in task_dir.parents):
            raise ValueError("symlink workspace")
        with os.scandir(task_dir) as entries:
            if any(e.name not in workspace for e in entries):
                raise ValueError("unexpected files")
        if any(_read(task_dir / name) != data for name, data in workspace.items()):
            raise ValueError("assignment drift")
        baseline = _source(workspace["target.rs"].decode())
        # Timing noise is not evidence of improvement for a comment or
        # whitespace-only edit. Keep the measured ratio for calibration.
        changed = re.findall(r"\w+|\S", source) != re.findall(r"\w+|\S", baseline)
        return _score(_run(baseline, source, reps, seed), reps, changed, seed)
    except _ToolchainError as exc:
        return Result(error=str(exc), seed=seed, detail=_describe(exc))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        error = "invalid submission or worker failure"
        return Result(error=error, seed=seed, detail=_describe(exc))
