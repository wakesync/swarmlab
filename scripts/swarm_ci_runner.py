#!/usr/bin/env python3
"""Bare-metal deterministic shard executor, aggregator, and merge-readiness gate.

SwarmLab Phase 2 CI tooling (P2-CI-02). Pure Python stdlib plus
``scripts/metal_receipt.py`` with fail-closed validation, isolated per-shard
temp directories, hard process-group timeouts, bounded output capture, and
self-verified SHA receipts.

CI invocation:
  Prefer ``python3 -P -B scripts/swarm_ci_runner.py`` in CI so Python never
  adds ``scripts/`` to ``sys.path[0]`` and never writes ``.pyc`` bytecode.

Subcommands:
  run         Plan and execute deterministic test shards with isolated TMPDIR,
              re-verify clean HEAD after completion, and emit self-verified
              per-shard or full-suite receipts.
  aggregate   Combine per-shard receipts across bare-metal nodes for one exact
              (head_sha, total_shards, plan_digest) into a unified verified
              swarmlab-metal-receipt/v1 receipt.
  gate-check  Run read-only git merge-train conflict pre-flight plus strict
              receipt verification as one fail-closed merge-readiness gate.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fnmatch
import hmac
import json
import math
import os
import re
import selectors
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import FrameType, MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Final, Literal, cast

if TYPE_CHECKING:
    import metal_receipt

_SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent
_MAX_METAL_RECEIPT_SOURCE_BYTES: Final[int] = 4 * 1024 * 1024
_MISSING: Final[object] = object()


def _load_metal_receipt_from_source(source_path: Path | None = None) -> ModuleType:
    """Load sibling ``metal_receipt.py`` directly from source, bypassing ``__pycache__/*.pyc``.

    Avoids mutating ``sys.path``, never creates temp directories, and never
    consults pre-existing ``.pyc`` caches (including unchecked-hash ``.pyc``
    files that Python would otherwise execute even under ``-B``).
    """
    target = (_SCRIPTS_DIR / "metal_receipt.py") if source_path is None else source_path
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(target, flags)
    except OSError as exc:
        raise RuntimeError(
            f"unable to open metal_receipt source {target}: {exc.strerror or exc}"
        ) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"metal_receipt source is not a regular file: {target}")
        if st.st_size > _MAX_METAL_RECEIPT_SOURCE_BYTES:
            raise RuntimeError(
                f"metal_receipt source exceeds {_MAX_METAL_RECEIPT_SOURCE_BYTES} bytes: {target}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_METAL_RECEIPT_SOURCE_BYTES:
                raise RuntimeError(
                    f"metal_receipt source exceeds {_MAX_METAL_RECEIPT_SOURCE_BYTES} bytes: {target}"
                )
            chunks.append(chunk)
        source_bytes = b"".join(chunks)
    finally:
        os.close(fd)

    module = ModuleType("metal_receipt")
    module.__file__ = str(target)
    module.__package__ = ""
    code = compile(source_bytes, str(target), "exec", dont_inherit=True)
    prev: object = sys.modules.get("metal_receipt", _MISSING)
    sys.modules["metal_receipt"] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        if prev is _MISSING:
            sys.modules.pop("metal_receipt", None)
        else:
            sys.modules["metal_receipt"] = cast(ModuleType, prev)
        raise
    return module


if not TYPE_CHECKING:
    metal_receipt = _load_metal_receipt_from_source()

# ---------------------------------------------------------------------------
# Schema constants and explicit TigerStyle bounds
# ---------------------------------------------------------------------------

SHARD_RECEIPT_SCHEMA_VERSION: Final[Literal["swarmlab-shard-receipt/v1"]] = (
    "swarmlab-shard-receipt/v1"
)
SHARD_RECEIPT_DIGEST_DOMAIN: Final[str] = "swarmlab-shard-receipt/v1"
AGGREGATE_TEST_DIGEST_DOMAIN: Final[str] = "swarmlab-shard-aggregate-test/v1"
RUN_REPORT_SCHEMA_VERSION: Final[Literal["swarmlab-shard-run/v1"]] = "swarmlab-shard-run/v1"
GATE_CHECK_SCHEMA_VERSION: Final[Literal["swarmlab-gate-check/v1"]] = "swarmlab-gate-check/v1"

EXIT_OK: Final[int] = metal_receipt.EXIT_OK
EXIT_FAIL: Final[int] = metal_receipt.EXIT_FAIL
EXIT_USAGE: Final[int] = metal_receipt.EXIT_USAGE

MIN_SHARDS: Final[int] = metal_receipt.MIN_SHARDS
MAX_SHARDS: Final[int] = metal_receipt.MAX_SHARDS
MIN_WORKERS: Final[int] = 1
MAX_WORKERS: Final[int] = 64
DEFAULT_WORKERS: Final[int] = 1

MIN_SHARD_TIMEOUT_S: Final[float] = 0.05
MAX_SHARD_TIMEOUT_S: Final[float] = metal_receipt.MAX_DURATION_S
# Keep equal to DEFAULT_GATE_TIMEOUT_SECONDS in scripts/gate.py.
DEFAULT_SHARD_TIMEOUT_S: Final[float] = 900.0

MIN_OUTPUT_BYTES: Final[int] = 64
MAX_OUTPUT_BYTES_LIMIT: Final[int] = 16 * 1024 * 1024
DEFAULT_MAX_OUTPUT_BYTES: Final[int] = 1 * 1024 * 1024
_PIPE_READ_CHUNK_BYTES: Final[int] = 65_536
MAX_DRAIN_BYTES_PER_DISPATCH: Final[int] = 262_144

MAX_SHARD_RECEIPT_BYTES: Final[int] = metal_receipt.MAX_RECEIPT_BYTES
MAX_STATIC_COMMANDS_BYTES: Final[int] = 256 * 1024
MAX_EXCLUDE_PATTERNS: Final[int] = 256
MAX_DESELECT_PATTERNS: Final[int] = 256
MAX_PATTERN_LEN: Final[int] = 512
MAX_COMMAND_TOKENS: Final[int] = 128
MAX_COMMAND_TOKEN_LEN: Final[int] = 4096
MAX_TMP_CLEANUP_ENTRIES: Final[int] = 50_000
MAX_DIRTY_PREVIEW: Final[int] = 50

MIN_MAX_AGE_S: Final[float] = 1.0
MAX_MAX_AGE_S: Final[float] = 7.0 * 86_400.0
DEFAULT_MAX_AGE_S: Final[float] = 86_400.0
MAX_FUTURE_SKEW_S: Final[float] = 300.0

KILL_GRACE_S: Final[float] = 0.50
KILL_REAP_S: Final[float] = 0.50
POST_EXIT_DRAIN_S: Final[float] = 0.20
POLL_INTERVAL_S: Final[float] = 0.05
TIMEOUT_EXIT_CODE: Final[int] = 124

_SHA40_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_STAGE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,63}$")
_SHARD_STAGE_PREFIX: Final[str] = "shard-"
_RESERVED_AGGREGATE_STAGE_NAMES: Final[frozenset[str]] = frozenset({"test"})

_EXPECTED_SHARD_RECEIPT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "head_sha",
        "base_sha",
        "tree_dirty",
        "host",
        "shard_index",
        "total_shards",
        "plan_digest",
        "files",
        "started_at",
        "finished_at",
        "duration_s",
        "exit_code",
        "timed_out",
        "output_digest",
        "stdout_truncated",
        "stderr_truncated",
        "verdict",
        "receipt_digest",
    }
)
_EXPECTED_STAGE_KEYS: Final[frozenset[str]] = frozenset({"exit_code", "duration_s", "digest"})

_SAFE_GIT_GLOBAL_ARGS: Final[tuple[str, ...]] = (
    "--no-optional-locks",
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.file.allow=never",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "merge.default=text",
    "-c",
    "merge.renormalize=false",
)

# Sanitized child environment policy aligned with scripts/gate.py.
# Behavioral PYTHON* variables (PYTHONPATH, PYTHONOPTIMIZE, PYTHONSTARTUP,
# PYTHONHOME, PYTHONUSERBASE, PYTHONBREAKPOINT, PYTHONINSPECT, etc.) are
# stripped by omitting the "PYTHON" prefix and allowlisting only safe
# non-behavioral keys.
_ALLOWED_ENV_KEYS: Final[tuple[str, ...]] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LANGUAGE",
    "TZ",
    "VIRTUAL_ENV",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "PYTHONHASHSEED",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "PYTHONUNBUFFERED",
    "PYTHONFAULTHANDLER",
    "PYTHONDONTWRITEBYTECODE",
)
_ALLOWED_ENV_PREFIXES: Final[tuple[str, ...]] = (
    "LC_",
    "UV_",
    "RUFF_",
    "PYRIGHT_",
    "NODE_",
    "NPM_",
    "PNPM_",
    "PIP_",
    "CONDA_",
    "MYPY_",
    "SWARMLAB_",
    "XDG_",
)
_EXCLUDED_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {
        "SWARMLAB_FLOWS_DIR",
        "SWARMLAB_GATE_TIMEOUT_SECONDS",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "PYTEST_DEBUG",
        "PYTEST_CURRENT_TEST",
        "PYTEST_XDIST_WORKER",
        "PYTEST_VERSION",
        "PYTHONPATH",
        "PYTHONOPTIMIZE",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONBREAKPOINT",
        "PYTHONINSPECT",
        "PYTHONWARNINGS",
        "PYTHONNOUSERSITE",
        "PYTHONCASEOK",
        "PYTHONDEVMODE",
        "PYTHONMALLOC",
        "PYTHONEXECUTABLE",
        "PYTHONPYCACHEPREFIX",
    }
)
_SENSITIVE_ENV_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(^|_)(API_?KEYS?|ACCESS_?KEYS?|PRIVATE_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?"
    r"|PASSWD|CREDENTIALS?|AUTH|COOKIES?)(_|$)",
    re.IGNORECASE,
)

# Minimal trusted ignored env/cache directories skipped when scanning gitignored
# files for Python/pytest-affecting artifacts. build/, dist/, *.egg-info, and
# *.dist-info are intentionally NOT exempted; only direct __pycache__/*.py[co]
# bytecode files are exempt inside __pycache__ (safe because child Python/pytest
# processes run with PYTHONPYCACHEPREFIX redirected to an empty runner-owned dir).
MAX_IGNORED_SCAN_ENTRIES: Final[int] = 200_000
_IGNORED_TRUSTED_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".venv",
        "venv",
        ".git",
        "target",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        ".nox",
    }
)
_IGNORED_PYTHON_AFFECTING_NAMES: Final[frozenset[str]] = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)
_IGNORED_PYTHON_AFFECTING_SUFFIXES: Final[tuple[str, ...]] = (
    ".py",
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".pth",
)
_IGNORED_PACKAGE_METADATA_SUFFIXES: Final[tuple[str, ...]] = (
    ".egg-info",
    ".dist-info",
)
_IGNORED_GIT_PATHSPEC_EXCLUDES: Final[tuple[str, ...]] = (
    ":(exclude).venv",
    ":(exclude)venv",
    ":(exclude).git",
    ":(exclude)target",
    ":(exclude)node_modules",
    ":(exclude).pytest_cache",
    ":(exclude).ruff_cache",
    ":(exclude).mypy_cache",
    ":(exclude).tox",
    ":(exclude).nox",
    ":(exclude,glob)**/.venv/**",
    ":(exclude,glob)**/venv/**",
    ":(exclude,glob)**/.git/**",
    ":(exclude,glob)**/target/**",
    ":(exclude,glob)**/node_modules/**",
    ":(exclude,glob)**/.pytest_cache/**",
    ":(exclude,glob)**/.ruff_cache/**",
    ":(exclude,glob)**/.mypy_cache/**",
    ":(exclude,glob)**/.tox/**",
    ":(exclude,glob)**/.nox/**",
)

# Canonical static gate commands aligned with scripts/gate.py (immutable mapping).
DEFAULT_STATIC_GATE_COMMANDS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = MappingProxyType(
    {
        "lint": (
            ("uv", "run", "--locked", "ruff", "check", "src", "tests", "scripts"),
            ("uv", "run", "--locked", "ruff", "format", "--check", "src", "tests", "scripts"),
        ),
        "types": (("uv", "run", "--locked", "pyright"),),
        "quint": (
            ("python3", "-B", "scripts/check_spec_drift.py"),
            (
                "uv",
                "run",
                "--locked",
                "pytest",
                "-s",
                "tests/test_quint_specs.py::test_lifecycle_simulations",
            ),
        ),
        "arch": (("uv", "run", "--locked", "python3", "-B", "scripts/arch_lint.py"),),
        "docs": (("uv", "run", "--locked", "python3", "-B", "scripts/docs_check.py"),),
        "locks": (("uv", "run", "--locked", "python3", "-B", "scripts/spec_lock.py"),),
    }
)


# ---------------------------------------------------------------------------
# Typed errors and process cancellation state
# ---------------------------------------------------------------------------


class SwarmCIRunnerError(metal_receipt.MetalReceiptError):
    """Fail-closed runner error carrying a stable machine-readable reason code."""


class RunnerCancelled(BaseException):
    """Raised when SIGINT/SIGTERM interrupts an active shard run."""


class RunContext:
    """Per-invocation cancellation flag and active-subprocess registry.

    Avoids module-level mutable globals so concurrent or sequential in-process
    invocations cannot leak cancellation state or kill each other's children.
    """

    __slots__ = ("_active_procs", "_cancel_event", "_lock")

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._active_procs: set[subprocess.Popen[bytes]] = set()
        self._lock = threading.Lock()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def register_or_cancel(
        self, start_fn: Callable[[], subprocess.Popen[bytes]]
    ) -> subprocess.Popen[bytes]:
        with self._lock:
            if self._cancel_event.is_set():
                raise RunnerCancelled("run cancelled before starting command")
            proc = start_fn()
            self._active_procs.add(proc)
            return proc

    def unregister(self, proc: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._active_procs.discard(proc)

    def terminate_all_active(self) -> None:
        with self._lock:
            left = list(self._active_procs)
            self._active_procs.clear()
        for proc in left:
            _terminate_process_group(proc)


# Lightweight isolated Linux subreaper shim executed in a child process ONLY
# (never mutating the parent runner process). Sets PR_SET_CHILD_SUBREAPER (36)
# and PR_SET_PDEATHSIG (1, SIGTERM) with a parent-PID race check, failing closed
# BEFORE spawning the target child if either prctl fails. Launches the target
# command in its own process group, forwards its exit code, and on
# timeout/SIGTERM/parent-death/exit kills both the child process group and any
# re-parented descendants (including setsid() escapees) discovered under
# /proc/<pid>/task/*/children in bounded sweeps.
_SUBREAPER_SHIM_CODE: Final[str] = r"""
import ctypes
import glob
import os
import signal
import subprocess
import sys
import time

PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36
MAX_TREE_NODES = 4096
MAX_SWEEP_ITERS = 32
GRACE_S = 0.05


def _write_stderr(msg: str) -> None:
    try:
        sys.stderr.write(msg)
        sys.stderr.flush()
    except OSError:
        pass


def _configure_prctl(expected_ppid: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int

    ctypes.set_errno(0)
    rc = libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    if rc != 0:
        err = ctypes.get_errno()
        detail = os.strerror(err) if err else f"rc={rc}"
        raise OSError(err, f"PR_SET_CHILD_SUBREAPER failed: {detail}")

    ctypes.set_errno(0)
    rc_pdeath = libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
    if rc_pdeath != 0:
        err = ctypes.get_errno()
        detail = os.strerror(err) if err else f"rc={rc_pdeath}"
        raise OSError(err, f"PR_SET_PDEATHSIG failed: {detail}")

    actual_ppid = os.getppid()
    if actual_ppid != expected_ppid:
        raise RuntimeError(
            f"parent process exited before child spawn (expected ppid={expected_ppid}, actual={actual_ppid})"
        )


def _direct_children(pid: int) -> list[int]:
    out: list[int] = []
    for path in glob.glob(f"/proc/{pid}/task/*/children"):
        try:
            with open(path, "r", encoding="ascii", errors="ignore") as fh:
                tokens = fh.read().split()
        except OSError:
            continue
        for tok in tokens:
            if tok.isdigit():
                out.append(int(tok))
    return out


def _all_descendants(root_pid: int) -> list[int]:
    seen: set[int] = set()
    queue: list[int] = [root_pid]
    while queue and len(seen) < MAX_TREE_NODES:
        cur = queue.pop(0)
        for child_pid in _direct_children(cur):
            if child_pid != root_pid and child_pid not in seen:
                seen.add(child_pid)
                if len(seen) >= MAX_TREE_NODES:
                    break
                queue.append(child_pid)
    return list(seen)


def _safe_kill_pid_and_pgid(pid: int, sig: int, self_pid: int, self_pgid: int) -> None:
    if pid <= 1 or pid == self_pid:
        return
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = -1
    if pgid > 1 and pgid != self_pgid:
        try:
            os.killpg(pgid, sig)
        except OSError:
            pass
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def _reap_all_nonblocking() -> bool:
    for _ in range(MAX_TREE_NODES):
        try:
            wpid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        except OSError:
            return True
        if wpid == 0:
            return False
    return False


def _kill_all_descendants(self_pid: int, self_pgid: int) -> None:
    desc = _all_descendants(self_pid)
    for pid in desc:
        _safe_kill_pid_and_pgid(pid, signal.SIGTERM, self_pid, self_pgid)

    grace_end = time.monotonic() + GRACE_S
    while time.monotonic() < grace_end:
        no_children = _reap_all_nonblocking()
        if no_children and not _all_descendants(self_pid):
            return
        time.sleep(0.01)

    for _ in range(MAX_SWEEP_ITERS):
        desc = _all_descendants(self_pid)
        for pid in desc:
            _safe_kill_pid_and_pgid(pid, signal.SIGKILL, self_pid, self_pgid)
        no_children = _reap_all_nonblocking()
        if no_children and not _all_descendants(self_pid):
            return
        time.sleep(0.01)


def _main() -> int:
    if len(sys.argv) < 4 or sys.argv[2] != "--" or not sys.argv[1].isdigit():
        _write_stderr("internal subreaper shim usage error\n")
        return 127
    expected_ppid = int(sys.argv[1])
    if expected_ppid <= 0:
        _write_stderr("internal subreaper shim invalid parent pid\n")
        return 127
    if signal.getsignal(signal.SIGCHLD) is not signal.SIG_DFL:
        _write_stderr("subreaper shim: SIGCHLD must be SIG_DFL for reliable child exit status\n")
        return 126
    target_cmd = sys.argv[3:]
    self_pid = os.getpid()
    self_pgid = os.getpgid(0)

    stop_sig = [0]

    def _on_stop(signum: int, _frame: object) -> None:
        if stop_sig[0] == 0:
            stop_sig[0] = signum

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    try:
        _configure_prctl(expected_ppid)
    except Exception as exc:
        _write_stderr(
            f"subreaper shim fail-closed: prctl containment setup failed before spawning child: {exc}\n"
        )
        return 126

    if stop_sig[0] != 0:
        return min(255, 128 + stop_sig[0])

    try:
        child = subprocess.Popen(target_cmd, start_new_session=True)
    except OSError as exc:
        _write_stderr(f"failed to spawn command {target_cmd[0]!r}: {exc.strerror or exc}\n")
        return 127

    child_rc = None
    try:
        while True:
            if stop_sig[0] != 0:
                _kill_all_descendants(self_pid, self_pgid)
                return min(255, 128 + stop_sig[0])
            rc = child.poll()
            if rc is not None:
                child_rc = rc
                break
            time.sleep(0.01)
    finally:
        _kill_all_descendants(self_pid, self_pgid)

    assert child_rc is not None
    if child_rc < 0:
        return min(255, 128 + (-child_rc))
    return child_rc


raise SystemExit(_main())
""".strip()


# ---------------------------------------------------------------------------
# Strict primitive validators (exact type checks, TigerStyle bounds)
# ---------------------------------------------------------------------------


def _reject_control_chars(value: str, field: str) -> None:
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F or 0xD800 <= code <= 0xDFFF:
            raise SwarmCIRunnerError(
                "control_character",
                f"{field} contains forbidden control or surrogate character U+{code:04X}",
            )


def _require_str(value: object, field: str, *, min_len: int = 1, max_len: int) -> str:
    if type(value) is not str:
        raise SwarmCIRunnerError("invalid_type", f"{field} must be str, got {type(value).__name__}")
    _reject_control_chars(value, field)
    if len(value) < min_len or len(value) > max_len:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"{field} length {len(value)} outside [{min_len}, {max_len}]",
        )
    return value


def _require_strict_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise SwarmCIRunnerError(
            "invalid_bool",
            f"{field} must be strict bool, got {type(value).__name__}",
        )
    return value


def _require_strict_int(value: object, field: str, *, min_val: int, max_val: int) -> int:
    if type(value) is not int:
        raise SwarmCIRunnerError(
            "invalid_int",
            f"{field} must be exact int (not bool), got {type(value).__name__}",
        )
    if value < min_val or value > max_val:
        val_repr = str(value) if value.bit_length() <= 256 else f"<int:{value.bit_length()}bits>"
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"{field} value {val_repr} outside [{min_val}, {max_val}]",
        )
    return value


def _require_finite_float(
    value: object, field: str, *, min_val: float = 0.0, max_val: float
) -> float:
    if type(value) not in (int, float):
        raise SwarmCIRunnerError(
            "invalid_number",
            f"{field} must be finite number (not bool), got {type(value).__name__}",
        )
    try:
        num = float(cast(int | float, value))
    except OverflowError as exc:
        raise SwarmCIRunnerError(
            "out_of_bounds", f"{field} numeric value overflows finite float range"
        ) from exc
    if not math.isfinite(num):
        raise SwarmCIRunnerError("non_finite_number", f"{field} must be finite, got {value!r}")
    if num < min_val or num > max_val:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"{field} value {num} outside [{min_val}, {max_val}]",
        )
    return 0.0 if num == 0.0 else num


def _require_sha40(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=40, max_len=40)
    if _SHA40_RE.fullmatch(text) is None:
        raise SwarmCIRunnerError(
            "invalid_sha",
            f"{field} must be 40 lowercase hex chars, got {text!r}",
        )
    return text


def _require_sha256(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=64, max_len=64)
    if _SHA256_RE.fullmatch(text) is None:
        raise SwarmCIRunnerError(
            "invalid_digest",
            f"{field} must be 64 lowercase hex chars, got {text!r}",
        )
    return text


def _require_host(value: object, field: str = "host") -> str:
    host = _require_str(value, field, min_len=1, max_len=metal_receipt.MAX_HOST_LEN)
    if host != host.strip():
        raise SwarmCIRunnerError("invalid_host", f"{field} must not have leading/trailing spaces")
    return host


def _require_stage_name(value: object, field: str = "stage_name") -> str:
    name = _require_str(value, field, min_len=1, max_len=metal_receipt.MAX_STAGE_NAME_LEN)
    if _STAGE_NAME_RE.fullmatch(name) is None or ".." in name:
        raise SwarmCIRunnerError(
            "invalid_stage_name",
            f"{field} must match {_STAGE_NAME_RE.pattern!r} without '..', got {name!r}",
        )
    return name


def _require_verdict(value: object, field: str = "verdict") -> metal_receipt.ReceiptVerdict:
    text = _require_str(value, field, min_len=1, max_len=16)
    if text == "PASSED":
        return "PASSED"
    if text == "FAILED":
        return "FAILED"
    raise SwarmCIRunnerError(
        "invalid_verdict",
        f"{field} must be one of {metal_receipt.VALID_VERDICTS}, got {text!r}",
    )


def _require_full_mode(value: object, field: str = "mode") -> Literal["full", "seq"]:
    text = _require_str(value, field, min_len=1, max_len=16)
    if text == "full":
        return "full"
    if text == "seq":
        return "seq"
    raise SwarmCIRunnerError(
        "invalid_mode",
        f"{field} must be 'full' or 'seq' for full-suite receipts, got {text!r}",
    )


def _require_any_mode(value: object, field: str = "mode") -> metal_receipt.ReceiptMode:
    text = _require_str(value, field, min_len=1, max_len=16)
    if text == "fast":
        return "fast"
    if text == "full":
        return "full"
    if text == "seq":
        return "seq"
    raise SwarmCIRunnerError(
        "invalid_mode",
        f"{field} must be one of {metal_receipt.VALID_MODES}, got {text!r}",
    )


def _parse_iso8601_tz(value: object, field: str) -> tuple[str, datetime]:
    text = _require_str(value, field, min_len=10, max_len=metal_receipt.MAX_TIMESTAMP_LEN)
    if text != text.strip():
        raise SwarmCIRunnerError(
            "invalid_timestamp", f"{field} must not have leading/trailing whitespace"
        )
    if "T" not in text and "t" not in text:
        raise SwarmCIRunnerError(
            "invalid_timestamp", f"{field} must be a full ISO-8601 datetime with 'T' separator"
        )
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SwarmCIRunnerError(
            "invalid_timestamp", f"{field} is not valid ISO-8601: {text!r}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise SwarmCIRunnerError(
            "naive_timestamp", f"{field} must include an explicit timezone offset or 'Z'"
        )
    try:
        dt.astimezone(UTC)
    except OverflowError as exc:
        raise SwarmCIRunnerError(
            "out_of_bounds", f"{field} timestamp {text!r} overflows UTC range"
        ) from exc
    return text, dt


def _validate_test_path(value: object, field: str = "test_file") -> str:
    text = _require_str(value, field, min_len=1, max_len=metal_receipt.MAX_PATH_LEN)
    if text != text.strip() or "\\" in text:
        raise SwarmCIRunnerError(
            "invalid_test_path", f"{field} must be a clean POSIX relative path: {text!r}"
        )
    if text.startswith("/") or text.startswith("-"):
        raise SwarmCIRunnerError(
            "invalid_test_path", f"{field} must not start with '/' or '-': {text!r}"
        )
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SwarmCIRunnerError(
            "invalid_test_path", f"{field} contains forbidden path segment: {text!r}"
        )
    return text


def _validate_pattern(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=1, max_len=MAX_PATTERN_LEN)
    if text != text.strip() or "\\" in text:
        raise SwarmCIRunnerError(
            "invalid_pattern", f"{field} must be a clean POSIX pattern: {text!r}"
        )
    if text.startswith("/") or ".." in text.split("/"):
        raise SwarmCIRunnerError(
            "invalid_pattern", f"{field} must be repo-relative without '..': {text!r}"
        )
    return text


def _validate_git_ref(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=1, max_len=metal_receipt.MAX_REF_LEN)
    if text != text.strip() or any(ch.isspace() for ch in text):
        raise SwarmCIRunnerError("invalid_ref", f"{field} must not contain whitespace: {text!r}")
    if text.startswith("-"):
        raise SwarmCIRunnerError("invalid_ref", f"{field} must not start with '-': {text!r}")
    return text


def _validate_command_tokens(tokens: object, field: str = "command") -> tuple[str, ...]:
    if not isinstance(tokens, (list, tuple)):
        raise SwarmCIRunnerError(
            "invalid_command", f"{field} must be a list of strings, got {type(tokens).__name__}"
        )
    seq = cast(Sequence[object], tokens)
    if len(seq) < 1 or len(seq) > MAX_COMMAND_TOKENS:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"{field} token count {len(seq)} outside [1, {MAX_COMMAND_TOKENS}]",
        )
    validated: list[str] = []
    for idx, tok in enumerate(seq):
        if type(tok) is not str:
            raise SwarmCIRunnerError(
                "invalid_command",
                f"{field}[{idx}] must be str, got {type(tok).__name__}",
            )
        if "\x00" in tok:
            raise SwarmCIRunnerError("control_character", f"{field}[{idx}] contains NUL byte")
        if len(tok) > MAX_COMMAND_TOKEN_LEN:
            raise SwarmCIRunnerError(
                "out_of_bounds",
                f"{field}[{idx}] length {len(tok)} exceeds {MAX_COMMAND_TOKEN_LEN}",
            )
        if idx == 0 and not tok.strip():
            raise SwarmCIRunnerError("invalid_command", f"{field}[0] executable must not be empty")
        validated.append(tok)
    return tuple(validated)


def _split_csv_strict(raw: str, field: str) -> list[str]:
    _reject_control_chars(raw, field)
    if not raw:
        raise SwarmCIRunnerError("invalid_argument", f"{field} must not be empty")
    items = raw.split(",")
    for item in items:
        if not item or item != item.strip():
            raise SwarmCIRunnerError(
                "invalid_argument",
                f"{field} contains empty or whitespace-padded item in {raw!r}",
            )
    return items


def _check_timestamp_freshness(
    finished_at: str,
    *,
    now_dt: datetime,
    max_age_s: float,
    label: str = "receipt",
) -> None:
    clean_max_age = _require_finite_float(
        max_age_s, "max_age_s", min_val=MIN_MAX_AGE_S, max_val=MAX_MAX_AGE_S
    )
    _, finished_dt = _parse_iso8601_tz(finished_at, f"{label}.finished_at")
    try:
        age_s = (now_dt.astimezone(UTC) - finished_dt.astimezone(UTC)).total_seconds()
    except OverflowError as exc:
        raise SwarmCIRunnerError(
            "out_of_bounds", f"{label} timestamp delta overflows representable range"
        ) from exc
    if age_s > clean_max_age:
        raise SwarmCIRunnerError(
            "receipt_expired",
            f"{label} finished_at {finished_at} is {age_s:.1f}s old (max allowed {clean_max_age:.1f}s)",
        )
    if age_s < -MAX_FUTURE_SKEW_S:
        raise SwarmCIRunnerError(
            "receipt_future_timestamp",
            f"{label} finished_at {finished_at} is {-age_s:.1f}s in the future "
            f"(max skew {MAX_FUTURE_SKEW_S:.1f}s)",
        )


# ---------------------------------------------------------------------------
# Safe git inspection (read-only, hardened flags, explicit timeouts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GitRepoState:
    """Verified read-only snapshot of repository HEAD, base SHA, and cleanliness."""

    head_sha: str
    base_sha: str
    tree_dirty: bool
    dirty_entries: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "head_sha": self.head_sha,
            "base_sha": self.base_sha,
            "tree_dirty": self.tree_dirty,
            "dirty_entries": list(self.dirty_entries),
        }


def _safe_git_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LC_ALL": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    home = os.environ.get("HOME")
    if home:
        env["HOME"] = home
    return env


def _count_nul_entries_chunk(chunk: bytes, *, in_entry: bool, count: int) -> tuple[int, bool]:
    """Count non-empty NUL-delimited entries incrementally across arbitrary read chunks."""
    parts = chunk.split(b"\x00")
    if parts[0] and not in_entry:
        count += 1
        in_entry = True
    if len(parts) == 1:
        return count, in_entry
    for mid in parts[1:-1]:
        if mid:
            count += 1
    if parts[-1]:
        count += 1
        in_entry = True
    else:
        in_entry = False
    return count, in_entry


def _require_child_exit_status() -> None:
    # SIG_IGN or a handler can reap children early; Popen maps ECHILD to success.
    # Never change the caller's process-wide signal disposition.
    if hasattr(signal, "SIGCHLD") and signal.getsignal(signal.SIGCHLD) is not signal.SIG_DFL:
        raise SwarmCIRunnerError(
            "ignored_sigchld", "SIGCHLD must be SIG_DFL for reliable child exit status"
        )


def _run_git(
    args: Sequence[str],
    *,
    repo_dir: Path,
    timeout_s: float,
    max_bytes: int | None = None,
    max_nul_entries: int | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Execute a read-only git command with stream-bounded stdout/stderr and entry caps.

    Reads stdout/stderr incrementally via ``Popen`` and ``selectors.DefaultSelector``
    so peak memory never exceeds ``max_bytes + 1`` per stream and oversized output
    or excessive NUL-delimited entries terminate and reap the git child immediately.
    """
    _require_child_exit_status()
    clean_timeout = _require_finite_float(
        timeout_s,
        "git_timeout_s",
        min_val=metal_receipt.MIN_GIT_TIMEOUT_S,
        max_val=metal_receipt.MAX_GIT_TIMEOUT_S,
    )
    effective_max_bytes = metal_receipt.MAX_GIT_OUTPUT_BYTES if max_bytes is None else max_bytes
    clean_max_bytes = _require_strict_int(
        effective_max_bytes,
        "max_bytes",
        min_val=1,
        max_val=MAX_OUTPUT_BYTES_LIMIT,
    )
    clean_max_entries: int | None = None
    if max_nul_entries is not None:
        clean_max_entries = _require_strict_int(
            max_nul_entries,
            "max_nul_entries",
            min_val=1,
            max_val=MAX_IGNORED_SCAN_ENTRIES,
        )

    metal_receipt.refuse_symlinks(repo_dir)
    try:
        st = os.lstat(repo_dir)
    except FileNotFoundError as exc:
        raise SwarmCIRunnerError(
            "invalid_repo_dir", f"repo directory does not exist: {repo_dir}"
        ) from exc
    except OSError as exc:
        raise SwarmCIRunnerError(
            "io_error", f"unable to inspect repo directory {repo_dir}: {exc.strerror or exc}"
        ) from exc
    if not stat.S_ISDIR(st.st_mode):
        raise SwarmCIRunnerError("invalid_repo_dir", f"repo path is not a directory: {repo_dir}")

    cmd = ["git", *_SAFE_GIT_GLOBAL_ARGS, *args]
    cmd_label = " ".join(args[:3])
    sel = selectors.DefaultSelector()
    proc: subprocess.Popen[bytes] | None = None
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=repo_dir,
                env=_safe_git_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=(os.name != "nt"),
            )
        except FileNotFoundError as exc:
            raise SwarmCIRunnerError("git_not_found", "git executable not found in PATH") from exc
        except OSError as exc:
            raise SwarmCIRunnerError(
                "io_error", f"unable to execute git {cmd_label}: {exc.strerror or exc}"
            ) from exc

        assert proc.stdout is not None and proc.stderr is not None
        out_fd = proc.stdout.fileno()
        err_fd = proc.stderr.fileno()
        if os.name != "nt":
            os.set_blocking(out_fd, False)
            os.set_blocking(err_fd, False)
        sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        nul_entries = 0
        in_entry = False
        open_streams = 2
        deadline = time.monotonic() + clean_timeout

        def _abort_git_child() -> None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(Exception):
                        sel.unregister(stream)
                    with contextlib.suppress(OSError):
                        stream.close()
            _terminate_process_group(proc)

        while open_streams > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _abort_git_child()
                raise SwarmCIRunnerError(
                    "git_timeout", f"git {cmd_label} timed out after {clean_timeout}s"
                )
            try:
                events = sel.select(timeout=min(POLL_INTERVAL_S, remaining))
            except (BlockingIOError, InterruptedError):
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                    continue
                _abort_git_child()
                raise SwarmCIRunnerError(
                    "io_error",
                    f"failed polling git {cmd_label} pipes: {exc.strerror or exc}",
                ) from exc
            for key, _mask in events:
                stream_name = cast(str, key.data)
                target_buf = stdout_buf if stream_name == "stdout" else stderr_buf
                read_size = min(_PIPE_READ_CHUNK_BYTES, (clean_max_bytes + 1) - len(target_buf))
                try:
                    chunk = os.read(key.fd, max(1, read_size))
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                        continue
                    _abort_git_child()
                    raise SwarmCIRunnerError(
                        "io_error",
                        f"failed reading git {cmd_label} {stream_name}: {exc.strerror or exc}",
                    ) from exc

                if not chunk:
                    with contextlib.suppress(Exception):
                        sel.unregister(key.fileobj)
                    with contextlib.suppress(OSError):
                        if stream_name == "stdout":
                            proc.stdout.close()
                        else:
                            proc.stderr.close()
                    open_streams -= 1
                    continue

                target_buf.extend(chunk)
                if len(target_buf) > clean_max_bytes:
                    _abort_git_child()
                    raise SwarmCIRunnerError(
                        "git_output_too_large",
                        f"git output exceeded maximum of {clean_max_bytes} bytes",
                    )
                if stream_name == "stdout" and clean_max_entries is not None:
                    nul_entries, in_entry = _count_nul_entries_chunk(
                        chunk, in_entry=in_entry, count=nul_entries
                    )
                    if nul_entries > clean_max_entries:
                        _abort_git_child()
                        raise SwarmCIRunnerError(
                            "git_output_too_large",
                            f"git output exceeded maximum of {clean_max_entries} entries",
                        )

        remaining_wait = deadline - time.monotonic()
        if remaining_wait <= 0.0 and proc.poll() is None:
            _abort_git_child()
            raise SwarmCIRunnerError(
                "git_timeout", f"git {cmd_label} timed out after {clean_timeout}s"
            )
        try:
            rc = proc.wait(timeout=max(0.05, remaining_wait))
        except subprocess.TimeoutExpired as exc:
            _abort_git_child()
            raise SwarmCIRunnerError(
                "git_timeout", f"git {cmd_label} timed out after {clean_timeout}s"
            ) from exc

        return subprocess.CompletedProcess(
            args=cmd,
            returncode=rc,
            stdout=bytes(stdout_buf),
            stderr=bytes(stderr_buf),
        )
    finally:
        if proc is not None:
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    sel.unregister(proc.stdout)
                with contextlib.suppress(OSError):
                    proc.stdout.close()
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    sel.unregister(proc.stderr)
                with contextlib.suppress(OSError):
                    proc.stderr.close()
            if proc.poll() is None:
                _terminate_process_group(proc)
        with contextlib.suppress(OSError):
            sel.close()


def _is_ignored_python_affecting_path(rel_path: str) -> bool:
    """Return True if a gitignored repo-relative path can influence Python/pytest execution."""
    normalized = rel_path.replace("\\", "/").strip("/")
    if not normalized:
        return False
    parts = normalized.split("/")
    if any(part in _IGNORED_TRUSTED_DIRS for part in parts[:-1]):
        return False
    if any(part.lower().endswith(_IGNORED_PACKAGE_METADATA_SUFFIXES) for part in parts):
        return True
    basename = parts[-1].lower()
    if basename in _IGNORED_PYTHON_AFFECTING_NAMES:
        return True
    if basename.endswith(_IGNORED_PYTHON_AFFECTING_SUFFIXES):
        return not (
            len(parts) >= 2 and parts[-2] == "__pycache__" and basename.endswith((".pyc", ".pyo"))
        )
    return False


def _classify_ignored_entry(repo_dir: Path, raw_entry: str) -> str | None:
    """Classify one gitignored repo-relative entry; return dirty tag if unsafe, else None.

    Rejects:
    - Any ignored symlink outside minimal trusted env/cache directories,
    - Any ignored nested git repository (directory containing ``.git``),
    - Any ignored ``*.egg-info`` or ``*.dist-info`` directory or file,
    - Any ignored pytest/Python config or import-hijack file (including ``.pytest.ini``,
      ``pytest.toml``, and ``.pytest.toml``),
    - Any ignored standalone ``.py``, ``.pyc``, ``.pyo``, ``.pyd``, ``.so``, or
      ``.pth`` file outside ``__pycache__`` (only direct ``__pycache__/*.py[co]``
      entries are exempt, and child execution redirects ``PYTHONPYCACHEPREFIX`` to
      a fresh empty runner-owned directory so in-tree ``__pycache__/*.pyc`` files
      are never read) and outside minimal trusted env/cache directories.
    """
    is_dir_entry = raw_entry.endswith("/")
    normalized = raw_entry.replace("\\", "/").strip("/")
    if not normalized:
        return None
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return f"ignored_unsafe_path:{raw_entry}"

    if any(part in _IGNORED_TRUSTED_DIRS for part in parts[:-1]):
        return None
    if is_dir_entry and parts[-1] in _IGNORED_TRUSTED_DIRS:
        candidate_dir = repo_dir.joinpath(*parts)
        try:
            trusted_st = os.lstat(candidate_dir)
        except FileNotFoundError:
            return None
        except OSError:
            return f"ignored_unreadable:{normalized}/"
        if stat.S_ISLNK(trusted_st.st_mode):
            return f"ignored_symlink:{normalized}"
        return None

    candidate = repo_dir.joinpath(*parts)
    st: os.stat_result | None
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        st = None
    except OSError:
        return f"ignored_unreadable:{normalized}"

    if st is not None and stat.S_ISLNK(st.st_mode):
        return f"ignored_symlink:{normalized}"

    if any(part.lower().endswith(_IGNORED_PACKAGE_METADATA_SUFFIXES) for part in parts):
        return f"ignored_python_artifact:{normalized}"

    if is_dir_entry or (st is not None and stat.S_ISDIR(st.st_mode)):
        try:
            os.lstat(candidate / ".git")
            return f"ignored_nested_git_repo:{normalized}/"
        except FileNotFoundError:
            return None
        except OSError:
            return f"ignored_unreadable:{normalized}/"

    if _is_ignored_python_affecting_path(normalized):
        return f"ignored_python_artifact:{normalized}"
    return None


def inspect_git_state(
    repo_dir: Path,
    *,
    base_ref: str | None = None,
    base_sha: str | None = None,
    timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> GitRepoState:
    """Resolve HEAD SHA, base SHA, and working-tree cleanliness fail-closed.

    Requires ``repo_dir`` to resolve strictly to ``git rev-parse --show-toplevel``
    so subdirectories of a repository can never masquerade as canonical repo roots.
    """
    if base_ref is not None and base_sha is not None:
        raise SwarmCIRunnerError("invalid_argument", "base_ref and base_sha are mutually exclusive")

    inside = _run_git(
        ["rev-parse", "--is-inside-work-tree"], repo_dir=repo_dir, timeout_s=timeout_s
    )
    if inside.returncode != 0 or inside.stdout.decode("utf-8", errors="replace").strip() != "true":
        detail = inside.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError(
            "not_a_git_repo", f"{repo_dir} is not a git worktree: {detail or 'rev-parse failed'}"
        )

    toplevel_proc = _run_git(
        ["rev-parse", "--show-toplevel"], repo_dir=repo_dir, timeout_s=timeout_s
    )
    if toplevel_proc.returncode != 0:
        detail = toplevel_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError(
            "not_a_git_repo",
            f"unable to resolve git toplevel for {repo_dir}: {detail or 'rev-parse failed'}",
        )
    raw_toplevel = toplevel_proc.stdout.decode("utf-8", errors="replace").strip()
    if not raw_toplevel:
        raise SwarmCIRunnerError(
            "not_a_git_repo",
            f"git rev-parse --show-toplevel returned empty output for {repo_dir}",
        )
    resolved_toplevel = Path(raw_toplevel).resolve()
    resolved_repo = repo_dir.resolve()
    if resolved_toplevel != resolved_repo:
        raise SwarmCIRunnerError(
            "non_canonical_repo_root_refused",
            f"refusing non-canonical repository root {resolved_repo}; "
            f"git toplevel is {resolved_toplevel}",
        )

    head_proc = _run_git(
        ["rev-parse", "--verify", "--end-of-options", "HEAD^{commit}"],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
    )
    if head_proc.returncode != 0:
        detail = head_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError("unknown_head", f"unable to resolve HEAD commit: {detail}")
    head_sha = _require_sha40(
        head_proc.stdout.decode("utf-8", errors="replace").strip(), "head_sha"
    )

    if base_sha is not None:
        resolved_base = _require_sha40(base_sha, "base_sha")
    elif base_ref is not None:
        clean_ref = _validate_git_ref(base_ref, "base_ref")
        base_proc = _run_git(
            ["rev-parse", "--verify", "--end-of-options", f"{clean_ref}^{{commit}}"],
            repo_dir=repo_dir,
            timeout_s=timeout_s,
        )
        if base_proc.returncode != 0:
            detail = base_proc.stderr.decode("utf-8", errors="replace").strip()
            raise SwarmCIRunnerError(
                "unknown_ref", f"unable to resolve base ref {clean_ref!r}: {detail}"
            )
        resolved_base = _require_sha40(
            base_proc.stdout.decode("utf-8", errors="replace").strip(), "base_sha"
        )
    else:
        resolved_base = head_sha

    status_proc = _run_git(
        ["status", "--porcelain=v1", "--untracked-files=normal", "-z"],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
        max_nul_entries=MAX_IGNORED_SCAN_ENTRIES,
    )
    if status_proc.returncode != 0:
        detail = status_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError("git_error", f"git status failed: {detail}")

    dirty_items: list[str] = []
    seen_dirty: set[str] = set()

    def _record_dirty(item: str) -> None:
        if item not in seen_dirty:
            seen_dirty.add(item)
            if len(dirty_items) < MAX_DIRTY_PREVIEW:
                dirty_items.append(item)

    if status_proc.stdout:
        tokens = status_proc.stdout.split(b"\x00")
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            idx += 1
            if not tok:
                continue
            entry = tok.decode("utf-8", errors="replace")
            # Rename/copy entries consume an extra NUL-separated path token.
            if len(entry) >= 2 and ("R" in entry[:2] or "C" in entry[:2]):
                idx += 1
            _record_dirty(entry)

    # Also detect assume-unchanged (lowercase tag) and skip-worktree ('S') index flags
    # which git status --porcelain suppresses by design.
    ls_proc = _run_git(
        ["ls-files", "-v", "-z"],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
        max_nul_entries=MAX_IGNORED_SCAN_ENTRIES,
    )
    if ls_proc.returncode != 0:
        detail = ls_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError("git_error", f"git ls-files -v failed: {detail}")

    has_hidden_index_flag = False
    if ls_proc.stdout:
        for raw_tok in ls_proc.stdout.split(b"\x00"):
            if not raw_tok:
                continue
            entry = raw_tok.decode("utf-8", errors="replace")
            if len(entry) < 2 or entry[1] != " ":
                raise SwarmCIRunnerError(
                    "git_error", f"unexpected git ls-files -v entry: {entry!r}"
                )
            tag = entry[0]
            if tag.islower() or tag == "S":
                has_hidden_index_flag = True
                _record_dirty(f"index-flag:{entry}")

    # Also detect gitignored Python/pytest-affecting files, package metadata
    # (*.egg-info / *.dist-info), ignored symlinks, and ignored nested git
    # repositories outside the minimal trusted env/cache directories. Run both:
    # 1. File-level scan (inspects inside build/ and dist/, finds symlinks, and
    #    reports nested git repos with a trailing '/'), and
    # 2. Directory-level scan (--directory, catches empty *.egg-info/*.dist-info
    #    directories and top-level nested git repositories).
    ignored_file_proc = _run_git(
        [
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "-z",
            "--",
            ".",
            *_IGNORED_GIT_PATHSPEC_EXCLUDES,
        ],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
        max_nul_entries=MAX_IGNORED_SCAN_ENTRIES,
    )
    if ignored_file_proc.returncode != 0:
        detail = ignored_file_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError("git_error", f"git ls-files --ignored failed: {detail}")

    ignored_dir_proc = _run_git(
        [
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            "-z",
            "--",
            ".",
            *_IGNORED_GIT_PATHSPEC_EXCLUDES,
        ],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
        max_nul_entries=MAX_IGNORED_SCAN_ENTRIES,
    )
    if ignored_dir_proc.returncode != 0:
        detail = ignored_dir_proc.stderr.decode("utf-8", errors="replace").strip()
        raise SwarmCIRunnerError(
            "git_error", f"git ls-files --ignored --directory failed: {detail}"
        )

    has_ignored_python_artifact = False
    for scan_stdout in (ignored_file_proc.stdout, ignored_dir_proc.stdout):
        if not scan_stdout:
            continue
        for raw_tok in scan_stdout.split(b"\x00"):
            if not raw_tok:
                continue
            entry = raw_tok.decode("utf-8", errors="replace")
            dirty_tag = _classify_ignored_entry(repo_dir, entry)
            if dirty_tag is not None:
                has_ignored_python_artifact = True
                _record_dirty(dirty_tag)

    tree_dirty = bool(status_proc.stdout) or has_hidden_index_flag or has_ignored_python_artifact
    return GitRepoState(
        head_sha=head_sha,
        base_sha=resolved_base,
        tree_dirty=tree_dirty,
        dirty_entries=tuple(dirty_items),
    )


# ---------------------------------------------------------------------------
# Safe temp root validation & bounded non-following cleanup
# ---------------------------------------------------------------------------


def validate_tmp_root(tmp_root: Path) -> Path:
    """Validate that ``tmp_root`` is a real, writable, non-symlink directory."""
    raw_str = str(tmp_root)
    _require_str(raw_str, "tmp_root", min_len=1, max_len=metal_receipt.MAX_PATH_LEN)
    metal_receipt.refuse_symlinks(tmp_root)
    try:
        st = os.lstat(tmp_root)
    except FileNotFoundError as exc:
        raise SwarmCIRunnerError(
            "invalid_tmp_root", f"tmp_root does not exist: {tmp_root}"
        ) from exc
    except OSError as exc:
        raise SwarmCIRunnerError(
            "io_error", f"unable to inspect tmp_root {tmp_root}: {exc.strerror or exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise SwarmCIRunnerError("symlink_rejected", f"refusing symlink tmp_root: {tmp_root}")
    if not stat.S_ISDIR(st.st_mode):
        raise SwarmCIRunnerError("invalid_tmp_root", f"tmp_root is not a directory: {tmp_root}")

    resolved = tmp_root.resolve()
    if resolved == resolved.parent:
        raise SwarmCIRunnerError("invalid_tmp_root", "refusing filesystem root as tmp_root")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp_root, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SwarmCIRunnerError(
                "symlink_rejected", f"refusing symlink tmp_root: {tmp_root}"
            ) from exc
        raise SwarmCIRunnerError(
            "invalid_tmp_root", f"unable to open tmp_root {tmp_root}: {exc.strerror or exc}"
        ) from exc
    try:
        fmode = os.fstat(fd).st_mode
        if not stat.S_ISDIR(fmode):
            raise SwarmCIRunnerError("invalid_tmp_root", f"tmp_root is not a directory: {tmp_root}")
    finally:
        os.close(fd)

    if not os.access(tmp_root, os.W_OK | os.X_OK):
        raise SwarmCIRunnerError(
            "tmp_root_not_writable", f"tmp_root is not writable/searchable: {tmp_root}"
        )
    return tmp_root


def resolve_tmp_root(*, tmp_root: Path | None, use_dev_shm: bool) -> Path:
    """Resolve and strictly validate the base directory for isolated shard temp dirs."""
    if tmp_root is not None and use_dev_shm:
        raise SwarmCIRunnerError(
            "invalid_argument", "--tmp-root and --use-dev-shm are mutually exclusive"
        )
    if use_dev_shm:
        return validate_tmp_root(Path("/dev/shm"))
    if tmp_root is not None:
        return validate_tmp_root(tmp_root)
    return validate_tmp_root(Path(tempfile.gettempdir()))


def _unlink_stale_receipt_output(path: Path) -> None:
    """Safely remove any pre-existing regular file at a receipt output path.

    Refuses symlinks and non-regular files (directories, FIFOs, etc.) so a
    failed or aborted rerun can never leave behind a stale passing receipt.
    """
    metal_receipt.refuse_symlinks(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SwarmCIRunnerError(
            "io_error",
            f"unable to inspect receipt output path {path}: {exc.strerror or exc}",
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise SwarmCIRunnerError(
            "symlink_rejected", f"refusing symlink receipt output path: {path}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise SwarmCIRunnerError(
            "invalid_output_path",
            f"receipt output path exists and is not a regular file: {path}",
        )
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SwarmCIRunnerError(
            "io_error",
            f"unable to remove stale receipt output {path}: {exc.strerror or exc}",
        ) from exc


def _unlink_stale_run_receipt_outputs(
    *,
    plan_only: object,
    receipt_out: Path | None,
    shard_receipt_out: Path | None,
    shard_receipts_dir: Path | None,
    shards: object,
    shard_index: object,
) -> None:
    """Unlink any pre-existing regular receipt outputs BEFORE early validation errors.

    Preserves symlink and regular-file safety checks while guaranteeing that
    early flag, static-stage, or tests-dir validation errors never leave a
    prior passing receipt behind on disk.
    """
    if plan_only is True:
        return
    if receipt_out is not None:
        _unlink_stale_receipt_output(receipt_out)
    if shard_receipt_out is not None:
        _unlink_stale_receipt_output(shard_receipt_out)
    if shard_receipts_dir is not None:
        metal_receipt.refuse_symlinks(shard_receipts_dir)
        try:
            dir_st = os.lstat(shard_receipts_dir)
        except FileNotFoundError:
            dir_st = None
        except OSError as exc:
            raise SwarmCIRunnerError(
                "io_error",
                f"unable to inspect shard_receipts_dir {shard_receipts_dir}: {exc.strerror or exc}",
            ) from exc
        if dir_st is not None:
            if stat.S_ISLNK(dir_st.st_mode):
                raise SwarmCIRunnerError(
                    "symlink_rejected",
                    f"refusing symlink shard_receipts_dir: {shard_receipts_dir}",
                )
            if not stat.S_ISDIR(dir_st.st_mode):
                raise SwarmCIRunnerError(
                    "invalid_output_path",
                    f"shard_receipts_dir exists and is not a directory: {shard_receipts_dir}",
                )
            if type(shards) is int and MIN_SHARDS <= shards <= MAX_SHARDS:
                if type(shard_index) is int and 1 <= shard_index <= shards:
                    target_indices: tuple[int, ...] = (shard_index,)
                elif shard_index is None:
                    target_indices = tuple(range(1, shards + 1))
                else:
                    target_indices = ()
                for idx in target_indices:
                    _unlink_stale_receipt_output(
                        shard_receipts_dir / _shard_receipt_filename(idx, shards)
                    )


def _safe_cleanup_dir(path: Path, *, max_entries: int | None = None) -> int:
    """Remove a runner-owned temp directory bottom-up without following symlinks."""
    effective_max = MAX_TMP_CLEANUP_ENTRIES if max_entries is None else max_entries
    try:
        root_st = os.lstat(path)
    except FileNotFoundError:
        return 0
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        raise SwarmCIRunnerError(
            "unsafe_cleanup_target", f"refusing cleanup of non-directory or symlink: {path}"
        )

    removed = 0

    def _walk_and_remove(dir_path: Path) -> None:
        nonlocal removed
        cur_st = os.lstat(dir_path)
        if stat.S_ISLNK(cur_st.st_mode) or not stat.S_ISDIR(cur_st.st_mode):
            raise SwarmCIRunnerError(
                "unsafe_cleanup_target",
                f"refusing cleanup of non-directory or symlink: {dir_path}",
            )
        # Make real runner-owned directory writable/searchable if a test tightened perms.
        with contextlib.suppress(OSError):
            os.chmod(dir_path, 0o700)
        with os.scandir(dir_path) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            if removed >= effective_max:
                raise SwarmCIRunnerError(
                    "cleanup_bound_exceeded",
                    f"temp directory {path} exceeded cleanup bound of {effective_max} entries",
                )
            entry_path = Path(entry.path)
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                os.unlink(entry_path)
                removed += 1
            else:
                _walk_and_remove(entry_path)
        os.rmdir(dir_path)
        removed += 1

    _walk_and_remove(path)
    return removed


# ---------------------------------------------------------------------------
# Deterministic test discovery + explicit exclusions + LPT shard planning
# ---------------------------------------------------------------------------


def _require_canonical_tests_dir(repo_dir: Path, tests_dir: Path) -> Path:
    """Require ``tests_dir`` to resolve strictly to ``<repo_dir>/tests``.

    Verified full/shard receipts and multi-node aggregation must always cover
    the repository's canonical ``tests/`` root rather than a narrower subtree.
    """
    _require_str(str(tests_dir), "tests_dir", min_len=1, max_len=metal_receipt.MAX_PATH_LEN)
    metal_receipt.refuse_symlinks(repo_dir)
    full_tests_dir = tests_dir if tests_dir.is_absolute() else repo_dir / tests_dir
    metal_receipt.refuse_symlinks(full_tests_dir)
    canonical_tests_dir = repo_dir / "tests"
    metal_receipt.refuse_symlinks(canonical_tests_dir)
    resolved_repo = repo_dir.resolve()
    resolved_canonical = (resolved_repo / "tests").resolve()
    resolved_tests = full_tests_dir.resolve()
    if resolved_tests != resolved_canonical:
        raise SwarmCIRunnerError(
            "non_canonical_tests_dir_refused",
            f"refusing non-canonical tests_dir {str(tests_dir)!r} (resolved {resolved_tests}); "
            f"verified receipts and aggregation require canonical tests/ root {resolved_canonical}",
        )
    return full_tests_dir


def discover_and_plan_shards(
    repo_dir: Path,
    *,
    tests_dir: Path = Path("tests"),
    shards: int = 1,
    durations_path: Path | None = None,
    durations: Mapping[str, float] | None = None,
    default_duration_s: float = metal_receipt.DEFAULT_TEST_DURATION_S,
    exclude_patterns: Sequence[str] = (),
) -> metal_receipt.ShardPlan:
    """Discover tests fail-closed, apply explicit exclusions, and plan LPT shards."""
    clean_shards = _require_strict_int(shards, "shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS)
    clean_default_dur = _require_finite_float(
        default_duration_s,
        "default_duration_s",
        min_val=0.0,
        max_val=metal_receipt.MAX_DURATION_S,
    )
    if durations_path is not None and durations is not None:
        raise SwarmCIRunnerError(
            "invalid_argument", "durations_path and inline durations are mutually exclusive"
        )
    if len(exclude_patterns) > MAX_EXCLUDE_PATTERNS:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"exclude pattern count {len(exclude_patterns)} exceeds {MAX_EXCLUDE_PATTERNS}",
        )
    clean_excludes = tuple(_validate_pattern(p, "exclude") for p in exclude_patterns)

    metal_receipt.refuse_symlinks(repo_dir)
    resolved_repo = repo_dir.resolve()
    full_tests_dir = tests_dir if tests_dir.is_absolute() else repo_dir / tests_dir
    metal_receipt.refuse_symlinks(full_tests_dir)
    resolved_tests = full_tests_dir.resolve()
    try:
        tests_rel = resolved_tests.relative_to(resolved_repo)
    except ValueError as exc:
        raise SwarmCIRunnerError(
            "unsafe_tests_dir",
            f"tests_dir {full_tests_dir} escapes repo_dir {repo_dir}",
        ) from exc

    discovered = metal_receipt.discover_test_files(full_tests_dir)
    repo_rel_pairs: list[tuple[str, str]] = []
    for _display, rel in discovered:
        repo_rel = rel if tests_rel == Path(".") else (tests_rel / rel).as_posix()
        _validate_test_path(repo_rel, "discovered test file")
        repo_rel_pairs.append((repo_rel, rel))

    filtered: list[tuple[str, str]] = []
    for repo_rel, rel in sorted(repo_rel_pairs, key=lambda pair: pair[0]):
        if any(
            pat in (repo_rel, rel)
            or fnmatch.fnmatchcase(repo_rel, pat)
            or fnmatch.fnmatchcase(rel, pat)
            for pat in clean_excludes
        ):
            continue
        filtered.append((repo_rel, rel))

    if not filtered:
        raise SwarmCIRunnerError(
            "no_test_files",
            f"no test files remaining under {full_tests_dir} after applying exclusions",
        )

    raw_durations: Mapping[str, float] | None = None
    if durations_path is not None:
        raw_durations = metal_receipt.load_durations_file(durations_path)
    elif durations is not None:
        if len(durations) > metal_receipt.MAX_TEST_FILES:
            raise SwarmCIRunnerError(
                "out_of_bounds",
                f"durations map size {len(durations)} exceeds {metal_receipt.MAX_TEST_FILES}",
            )
        validated_inline: dict[str, float] = {}
        for key, raw_val in durations.items():
            clean_key = _validate_test_path(key, "durations key")
            validated_inline[clean_key] = _require_finite_float(
                raw_val,
                f"durations[{clean_key!r}]",
                min_val=0.0,
                max_val=metal_receipt.MAX_DURATION_S,
            )
        raw_durations = validated_inline

    resolved_durations: dict[str, float] = {}
    unknown_keys: list[str] = []
    if raw_durations is not None:
        matched_keys: set[str] = set()
        for repo_rel, rel in filtered:
            has_full = repo_rel in raw_durations
            has_rel = repo_rel != rel and rel in raw_durations
            if has_full and has_rel and raw_durations[repo_rel] != raw_durations[rel]:
                raise SwarmCIRunnerError(
                    "conflicting_durations",
                    f"conflicting duration values for {repo_rel!r} and {rel!r}",
                )
            if has_full:
                resolved_durations[repo_rel] = raw_durations[repo_rel]
                matched_keys.add(repo_rel)
            elif has_rel:
                resolved_durations[repo_rel] = raw_durations[rel]
                matched_keys.add(rel)
        unknown_keys = sorted(k for k in raw_durations if k not in matched_keys)

    label = tests_rel.as_posix() if tests_rel != Path(".") else "."
    return metal_receipt.plan_shards(
        [repo_rel for repo_rel, _ in filtered],
        shards=clean_shards,
        durations=resolved_durations if raw_durations is not None else None,
        default_duration_s=clean_default_dur,
        tests_dir_label=label,
        extra_unknown_duration_keys=unknown_keys,
    )


# ---------------------------------------------------------------------------
# Process-group lifecycle & bounded subprocess execution
# ---------------------------------------------------------------------------


def _kill_process_group(pid: int, sig: int) -> None:
    if pid <= 0:
        return
    if os.name != "nt":
        try:
            os.killpg(pid, sig)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return
            raise
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return
        raise


def _is_process_group_alive(pid: int) -> bool:
    if pid <= 0 or os.name == "nt":
        return False
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError as exc:
        return exc.errno != errno.ESRCH


def _terminate_process_group(
    proc: subprocess.Popen[bytes],
    *,
    grace_s: float = KILL_GRACE_S,
    reap_s: float = KILL_REAP_S,
) -> None:
    """Terminate a process group cleanly: SIGTERM -> grace wait -> SIGKILL -> reap."""
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    _kill_process_group(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc.pid, sigkill)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=reap_s)

    if os.name != "nt":
        if _is_process_group_alive(proc.pid):
            _kill_process_group(proc.pid, sigkill)
        wait_end = time.monotonic() + reap_s
        while time.monotonic() < wait_end and _is_process_group_alive(proc.pid):
            _kill_process_group(proc.pid, sigkill)
            time.sleep(0.015)

    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)


@contextlib.contextmanager
def _cancel_on_signals(run_context: RunContext) -> Generator[list[int]]:
    """Convert SIGINT/SIGTERM into clean process-group shutdown on the main thread."""
    received: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        try:
            yield received
        finally:
            run_context.terminate_all_active()
        return

    def _on_signal(signum: int, _frame: FrameType | None) -> None:
        if not received:
            received.append(signum)
            run_context.request_cancel()

    previous = {
        signum: signal.signal(signum, _on_signal) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield received
        if received:
            raise RunnerCancelled(f"interrupted by signal {received[0]}")
    finally:
        run_context.terminate_all_active()
        for signum, handler in previous.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)


def _is_allowed_env_key(key: str) -> bool:
    if key.startswith("PYTEST_") or key in _EXCLUDED_ENV_KEYS or _SENSITIVE_ENV_KEY_RE.search(key):
        return False
    if key in _ALLOWED_ENV_KEYS:
        return True
    return key.startswith(_ALLOWED_ENV_PREFIXES)


def _build_shard_env(
    *,
    shard_tmpdir: Path,
    shard_index: int | None = None,
    total_shards: int | None = None,
    plan_digest: str | None = None,
    source_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a sanitized, bytecode-isolated, temp-isolated subprocess environment.

    Sets both ``PYTHONDONTWRITEBYTECODE=1`` (disables writing ``.pyc`` files) and
    ``PYTHONPYCACHEPREFIX`` pointing to a fresh, empty runner-owned directory inside
    ``shard_tmpdir`` so neither CPython's importer nor pytest's assertion rewriter
    can read pre-existing in-tree ``__pycache__/*.pyc`` bytecode.
    """
    parent = os.environ if source_env is None else source_env
    env = {key: value for key, value in sorted(parent.items()) if _is_allowed_env_key(key)}
    tmp_str = str(shard_tmpdir)
    abs_tmp = Path(os.path.abspath(tmp_str))
    pycache_dir = abs_tmp / "pycache"
    if abs_tmp.is_dir():
        if pycache_dir.is_symlink():
            raise SwarmCIRunnerError(
                "symlink_rejected", f"refusing symlink pycache directory: {pycache_dir}"
            )
        pycache_dir.mkdir(mode=0o700, exist_ok=True)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPYCACHEPREFIX"] = str(pycache_dir)
    env["PYTHONHASHSEED"] = "0"
    env["TMPDIR"] = tmp_str
    env["TMP"] = tmp_str
    env["TEMP"] = tmp_str
    env["PYTEST_DEBUG_TEMPROOT"] = tmp_str
    if shard_index is not None:
        env["SWARMLAB_SHARD_INDEX"] = str(shard_index)
    if total_shards is not None:
        env["SWARMLAB_SHARD_TOTAL"] = str(total_shards)
    if plan_digest is not None:
        env["SWARMLAB_SHARD_PLAN_DIGEST"] = plan_digest
    return env


@dataclass(frozen=True, slots=True)
class BoundedCommandOutcome:
    """Result of one bounded-output, process-group-isolated subprocess run."""

    exit_code: int
    timed_out: bool
    started_at: str
    finished_at: str
    duration_s: float
    stdout: str
    stderr: str
    stdout_bytes: int
    stderr_bytes: int
    stdout_truncated: bool
    stderr_truncated: bool
    output_digest: str


def _normalize_exit_code(returncode: int | None) -> int:
    if returncode is None:
        return EXIT_FAIL
    if returncode < metal_receipt.MIN_EXIT_CODE:
        return metal_receipt.MIN_EXIT_CODE
    if returncode > metal_receipt.MAX_EXIT_CODE:
        return metal_receipt.MAX_EXIT_CODE
    return returncode


def _drain_fd_nonblocking(
    fd: int,
    buf: bytearray,
    *,
    max_output_bytes: int,
    total_bytes: int,
    truncated: bool,
    max_dispatch_bytes: int = MAX_DRAIN_BYTES_PER_DISPATCH,
    deadline: float | None = None,
) -> tuple[bool, int, bool]:
    """Read a bounded slice of available bytes from non-blocking ``fd``.

    Bounding each dispatch by both ``max_dispatch_bytes`` and ``deadline``
    guarantees that sustained output on one stream cannot starve timeout
    enforcement, cancellation, or the sibling pipe.
    """
    drained_this_call = 0
    while drained_this_call < max_dispatch_bytes:
        if deadline is not None and time.monotonic() >= deadline:
            return False, total_bytes, truncated
        read_size = min(_PIPE_READ_CHUNK_BYTES, max_dispatch_bytes - drained_this_call)
        try:
            chunk = os.read(fd, read_size)
        except BlockingIOError:
            return False, total_bytes, truncated
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return False, total_bytes, truncated
            return True, total_bytes, truncated
        if not chunk:
            return True, total_bytes, truncated
        drained_this_call += len(chunk)
        total_bytes += len(chunk)
        remaining_cap = max_output_bytes - len(buf)
        if remaining_cap > 0:
            buf.extend(chunk[:remaining_cap])
        if total_bytes > max_output_bytes:
            truncated = True
    return False, total_bytes, truncated


def run_command_bounded(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    run_context: RunContext | None = None,
) -> BoundedCommandOutcome:
    """Run ``command`` in its own process group with hard timeout and bounded output capture."""
    _require_child_exit_status()
    clean_cmd = _validate_command_tokens(command, "command")
    clean_timeout = _require_finite_float(
        timeout_s,
        "timeout_s",
        min_val=MIN_SHARD_TIMEOUT_S,
        max_val=MAX_SHARD_TIMEOUT_S,
    )
    clean_cap = _require_strict_int(
        max_output_bytes,
        "max_output_bytes",
        min_val=MIN_OUTPUT_BYTES,
        max_val=MAX_OUTPUT_BYTES_LIMIT,
    )
    ctx = RunContext() if run_context is None else run_context

    started_dt = datetime.now(UTC)
    t0 = time.monotonic()
    deadline = t0 + clean_timeout

    spawn_cmd = (
        [
            sys.executable,
            "-P",
            "-B",
            "-c",
            _SUBREAPER_SHIM_CODE,
            str(os.getpid()),
            "--",
            *clean_cmd,
        ]
        if sys.platform == "linux"
        else list(clean_cmd)
    )
    child_env = dict(env)
    fallback_pycache: Path | None = None

    def _start() -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            spawn_cmd,
            cwd=cwd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )

    sel = selectors.DefaultSelector()
    sel_closed = False
    try:
        if not child_env.get("PYTHONPYCACHEPREFIX"):
            fallback_pycache = Path(tempfile.mkdtemp(prefix="swarmlab-pycache-"))
            os.chmod(fallback_pycache, 0o700)
            child_env["PYTHONPYCACHEPREFIX"] = str(fallback_pycache)
        try:
            proc = ctx.register_or_cancel(_start)
        except OSError as exc:
            elapsed = round(max(0.0, time.monotonic() - t0), 6)
            finished_dt = started_dt + timedelta(seconds=elapsed)
            err_text = f"failed to spawn command {clean_cmd[0]!r}: {exc.strerror or exc}"
            err_bytes = err_text.encode("utf-8")[:clean_cap]
            return BoundedCommandOutcome(
                exit_code=127,
                timed_out=False,
                started_at=started_dt.isoformat(),
                finished_at=finished_dt.isoformat(),
                duration_s=elapsed,
                stdout="",
                stderr=err_bytes.decode("utf-8", errors="replace"),
                stdout_bytes=0,
                stderr_bytes=len(err_bytes),
                stdout_truncated=False,
                stderr_truncated=False,
                output_digest=metal_receipt.digest_stage_output(b"", err_bytes),
            )

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        stdout_total = 0
        stderr_total = 0
        stdout_truncated = False
        stderr_truncated = False
        timed_out = False
        post_exit_deadline: float | None = None

        try:
            assert proc.stdout is not None and proc.stderr is not None
            for stream_name, pipe in (("stdout", proc.stdout), ("stderr", proc.stderr)):
                fd = pipe.fileno()
                os.set_blocking(fd, False)
                sel.register(pipe, selectors.EVENT_READ, data=stream_name)

            while True:
                if ctx.cancel_requested:
                    _terminate_process_group(proc)
                    raise RunnerCancelled("run cancelled during command execution")

                now_mono = time.monotonic()
                if now_mono >= deadline:
                    timed_out = True
                    _terminate_process_group(proc)
                    # Final bounded non-blocking drain of whatever buffered before pipes closed.
                    final_drain_deadline = time.monotonic() + POST_EXIT_DRAIN_S
                    for key in list(sel.get_map().values()):
                        stream_name = cast(str, key.data)
                        if stream_name == "stdout":
                            _, stdout_total, stdout_truncated = _drain_fd_nonblocking(
                                key.fd,
                                stdout_buf,
                                max_output_bytes=clean_cap,
                                total_bytes=stdout_total,
                                truncated=stdout_truncated,
                                deadline=final_drain_deadline,
                            )
                        else:
                            _, stderr_total, stderr_truncated = _drain_fd_nonblocking(
                                key.fd,
                                stderr_buf,
                                max_output_bytes=clean_cap,
                                total_bytes=stderr_total,
                                truncated=stderr_truncated,
                                deadline=final_drain_deadline,
                            )
                    break

                proc_rc = proc.poll()
                if proc_rc is not None and not sel.get_map():
                    break
                if proc_rc is not None and post_exit_deadline is None:
                    post_exit_deadline = min(deadline, now_mono + POST_EXIT_DRAIN_S)
                if post_exit_deadline is not None and now_mono >= post_exit_deadline:
                    # Leader exited, but a stray descendant is holding stdout/stderr open.
                    _terminate_process_group(proc)
                    break

                active_deadline = deadline if post_exit_deadline is None else post_exit_deadline
                wait_s = max(0.001, min(POLL_INTERVAL_S, active_deadline - now_mono))
                if sel.get_map():
                    ready = sel.select(timeout=wait_s)
                    for key, _events in ready:
                        stream_name = cast(str, key.data)
                        if stream_name == "stdout":
                            eof, stdout_total, stdout_truncated = _drain_fd_nonblocking(
                                key.fd,
                                stdout_buf,
                                max_output_bytes=clean_cap,
                                total_bytes=stdout_total,
                                truncated=stdout_truncated,
                                deadline=active_deadline,
                            )
                        else:
                            eof, stderr_total, stderr_truncated = _drain_fd_nonblocking(
                                key.fd,
                                stderr_buf,
                                max_output_bytes=clean_cap,
                                total_bytes=stderr_total,
                                truncated=stderr_truncated,
                                deadline=active_deadline,
                            )
                        if eof:
                            sel.unregister(key.fileobj)
                else:
                    time.sleep(wait_s)

            # Ensure no orphaned child processes survive in the shard's process group.
            if _is_process_group_alive(proc.pid):
                _terminate_process_group(proc)
        except BaseException:
            _terminate_process_group(proc)
            raise
        finally:
            if not sel_closed:
                sel.close()
                sel_closed = True
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
            if proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()
            ctx.unregister(proc)
    finally:
        if not sel_closed:
            sel.close()
            sel_closed = True
        if fallback_pycache is not None:
            with contextlib.suppress(SwarmCIRunnerError, OSError):
                _safe_cleanup_dir(fallback_pycache)

    elapsed = round(max(0.0, time.monotonic() - t0), 6)
    finished_dt = started_dt + timedelta(seconds=elapsed)
    exit_code = TIMEOUT_EXIT_CODE if timed_out else _normalize_exit_code(proc.returncode)
    out_bytes = bytes(stdout_buf)
    err_bytes = bytes(stderr_buf)
    return BoundedCommandOutcome(
        exit_code=exit_code,
        timed_out=timed_out,
        started_at=started_dt.isoformat(),
        finished_at=finished_dt.isoformat(),
        duration_s=elapsed,
        stdout=out_bytes.decode("utf-8", errors="replace"),
        stderr=err_bytes.decode("utf-8", errors="replace"),
        stdout_bytes=stdout_total,
        stderr_bytes=stderr_total,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
        output_digest=metal_receipt.digest_stage_output(out_bytes, err_bytes),
    )


# ---------------------------------------------------------------------------
# Per-shard receipt schema (swarmlab-shard-receipt/v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShardReceipt:
    """Immutable, digest-sealed per-shard verification receipt for multi-node CI."""

    schema_version: Literal["swarmlab-shard-receipt/v1"]
    head_sha: str
    base_sha: str
    tree_dirty: bool
    host: str
    shard_index: int
    total_shards: int
    plan_digest: str
    files: tuple[str, ...]
    started_at: str
    finished_at: str
    duration_s: float
    exit_code: int
    timed_out: bool
    output_digest: str
    stdout_truncated: bool
    stderr_truncated: bool
    verdict: metal_receipt.ReceiptVerdict
    receipt_digest: str

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "head_sha": self.head_sha,
            "base_sha": self.base_sha,
            "tree_dirty": self.tree_dirty,
            "host": self.host,
            "shard_index": self.shard_index,
            "total_shards": self.total_shards,
            "plan_digest": self.plan_digest,
            "files": list(self.files),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "output_digest": self.output_digest,
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
            "verdict": self.verdict,
        }

    def to_dict(self) -> dict[str, object]:
        out = self.body_dict()
        out["receipt_digest"] = self.receipt_digest
        return out


def compute_shard_receipt_digest(body: Mapping[str, object]) -> str:
    expected_keys = _EXPECTED_SHARD_RECEIPT_KEYS - {"receipt_digest"}
    actual_keys = frozenset(body.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise SwarmCIRunnerError(
            "invalid_body_keys",
            f"shard receipt body keys mismatch (missing={missing}, extra={extra})",
        )
    return metal_receipt.canonical_domain_sha256(SHARD_RECEIPT_DIGEST_DOMAIN, body)


def build_shard_receipt(
    *,
    head_sha: str,
    base_sha: str,
    tree_dirty: bool,
    host: str,
    shard_index: int,
    total_shards: int,
    plan_digest: str,
    files: Sequence[str],
    started_at: str,
    finished_at: str,
    duration_s: float,
    exit_code: int,
    timed_out: bool,
    output_digest: str,
    stdout_truncated: bool,
    stderr_truncated: bool,
    verdict: metal_receipt.ReceiptVerdict | None = None,
) -> ShardReceipt:
    """Strictly validate all fields and seal a swarmlab-shard-receipt/v1 record."""
    clean_head = _require_sha40(head_sha, "head_sha")
    clean_base = _require_sha40(base_sha, "base_sha")
    clean_dirty = _require_strict_bool(tree_dirty, "tree_dirty")
    clean_host = _require_host(host, "host")
    clean_total = _require_strict_int(
        total_shards, "total_shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS
    )
    clean_index = _require_strict_int(shard_index, "shard_index", min_val=1, max_val=clean_total)
    clean_plan_digest = _require_sha256(plan_digest, "plan_digest")

    if len(files) < 1 or len(files) > metal_receipt.MAX_TEST_FILES:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"shard files count {len(files)} outside [1, {metal_receipt.MAX_TEST_FILES}]",
        )
    validated_files = [_validate_test_path(f, "files item") for f in files]
    if len(set(validated_files)) != len(validated_files):
        raise SwarmCIRunnerError("duplicate_test_file", "shard files list contains duplicates")
    sorted_files = tuple(sorted(validated_files))

    clean_started, started_dt = _parse_iso8601_tz(started_at, "started_at")
    clean_finished, finished_dt = _parse_iso8601_tz(finished_at, "finished_at")
    try:
        if finished_dt < started_dt:
            raise SwarmCIRunnerError("invalid_timestamp_order", "finished_at must be >= started_at")
        span_s = (finished_dt - started_dt).total_seconds()
    except OverflowError as exc:
        raise SwarmCIRunnerError(
            "out_of_bounds", f"timestamp arithmetic overflows representable date range: {exc}"
        ) from exc
    if span_s > metal_receipt.MAX_DURATION_S:
        raise SwarmCIRunnerError(
            "out_of_bounds", f"elapsed span {span_s:.3f}s exceeds {metal_receipt.MAX_DURATION_S}s"
        )
    clean_duration = _require_finite_float(
        duration_s, "duration_s", min_val=0.0, max_val=metal_receipt.MAX_DURATION_S
    )
    if abs(clean_duration - span_s) > metal_receipt.DURATION_SPAN_TOLERANCE_S:
        raise SwarmCIRunnerError(
            "duration_span_mismatch",
            f"duration_s ({clean_duration:.3f}s) differs from (finished_at - started_at) "
            f"({span_s:.3f}s) by more than {metal_receipt.DURATION_SPAN_TOLERANCE_S}s",
        )

    clean_exit = _require_strict_int(
        exit_code,
        "exit_code",
        min_val=metal_receipt.MIN_EXIT_CODE,
        max_val=metal_receipt.MAX_EXIT_CODE,
    )
    clean_timed_out = _require_strict_bool(timed_out, "timed_out")
    clean_output_digest = _require_sha256(output_digest, "output_digest")
    clean_out_trunc = _require_strict_bool(stdout_truncated, "stdout_truncated")
    clean_err_trunc = _require_strict_bool(stderr_truncated, "stderr_truncated")

    derived_verdict: metal_receipt.ReceiptVerdict = (
        "FAILED" if (clean_dirty or clean_exit != 0 or clean_timed_out) else "PASSED"
    )
    if verdict is not None:
        explicit_verdict = _require_verdict(verdict, "verdict")
        if explicit_verdict != derived_verdict:
            raise SwarmCIRunnerError(
                "inconsistent_verdict",
                f"verdict {explicit_verdict!r} contradicts shard receipt state "
                f"(tree_dirty={clean_dirty}, exit_code={clean_exit}, timed_out={clean_timed_out})",
            )
        clean_verdict = explicit_verdict
    else:
        clean_verdict = derived_verdict

    body: dict[str, object] = {
        "schema_version": SHARD_RECEIPT_SCHEMA_VERSION,
        "head_sha": clean_head,
        "base_sha": clean_base,
        "tree_dirty": clean_dirty,
        "host": clean_host,
        "shard_index": clean_index,
        "total_shards": clean_total,
        "plan_digest": clean_plan_digest,
        "files": list(sorted_files),
        "started_at": clean_started,
        "finished_at": clean_finished,
        "duration_s": clean_duration,
        "exit_code": clean_exit,
        "timed_out": clean_timed_out,
        "output_digest": clean_output_digest,
        "stdout_truncated": clean_out_trunc,
        "stderr_truncated": clean_err_trunc,
        "verdict": clean_verdict,
    }
    digest = compute_shard_receipt_digest(body)
    return ShardReceipt(
        schema_version=SHARD_RECEIPT_SCHEMA_VERSION,
        head_sha=clean_head,
        base_sha=clean_base,
        tree_dirty=clean_dirty,
        host=clean_host,
        shard_index=clean_index,
        total_shards=clean_total,
        plan_digest=clean_plan_digest,
        files=sorted_files,
        started_at=clean_started,
        finished_at=clean_finished,
        duration_s=clean_duration,
        exit_code=clean_exit,
        timed_out=clean_timed_out,
        output_digest=clean_output_digest,
        stdout_truncated=clean_out_trunc,
        stderr_truncated=clean_err_trunc,
        verdict=clean_verdict,
        receipt_digest=digest,
    )


def parse_and_validate_shard_receipt(raw: bytes | str) -> ShardReceipt:
    """Strictly parse and digest-verify a swarmlab-shard-receipt/v1 payload."""
    if isinstance(raw, bytes):
        if len(raw) > MAX_SHARD_RECEIPT_BYTES:
            raise SwarmCIRunnerError(
                "payload_too_large",
                f"shard receipt payload exceeds {MAX_SHARD_RECEIPT_BYTES} bytes",
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SwarmCIRunnerError(
                "invalid_utf8", f"shard receipt is not valid UTF-8: {exc}"
            ) from exc
    else:
        text = raw

    parsed = metal_receipt.loads_strict_json(text, max_bytes=MAX_SHARD_RECEIPT_BYTES)
    if not isinstance(parsed, dict):
        raise SwarmCIRunnerError(
            "invalid_receipt",
            f"shard receipt root must be a JSON object, got {type(parsed).__name__}",
        )
    obj = cast(dict[str, object], parsed)
    keys = set(obj.keys())
    missing = sorted(_EXPECTED_SHARD_RECEIPT_KEYS - keys)
    if missing:
        raise SwarmCIRunnerError(
            "missing_fields", f"shard receipt missing required fields: {missing}"
        )
    extra = sorted(keys - _EXPECTED_SHARD_RECEIPT_KEYS)
    if extra:
        raise SwarmCIRunnerError(
            "unknown_fields", f"shard receipt has unknown extra fields: {extra}"
        )

    schema_version = _require_str(obj["schema_version"], "schema_version", min_len=1, max_len=64)
    if schema_version != SHARD_RECEIPT_SCHEMA_VERSION:
        raise SwarmCIRunnerError(
            "unsupported_schema",
            f"expected schema_version {SHARD_RECEIPT_SCHEMA_VERSION!r}, got {schema_version!r}",
        )

    raw_files = obj["files"]
    if not isinstance(raw_files, list):
        raise SwarmCIRunnerError(
            "invalid_files", f"files must be a list, got {type(raw_files).__name__}"
        )
    file_items = cast(list[object], raw_files)
    validated_files = [_validate_test_path(item, "files item") for item in file_items]
    if validated_files != sorted(validated_files):
        raise SwarmCIRunnerError(
            "inconsistent_files", "shard receipt files must be sorted lexicographically"
        )

    receipt_digest = _require_sha256(obj["receipt_digest"], "receipt_digest")

    receipt = build_shard_receipt(
        head_sha=cast(str, obj["head_sha"]),
        base_sha=cast(str, obj["base_sha"]),
        tree_dirty=cast(bool, obj["tree_dirty"]),
        host=cast(str, obj["host"]),
        shard_index=cast(int, obj["shard_index"]),
        total_shards=cast(int, obj["total_shards"]),
        plan_digest=cast(str, obj["plan_digest"]),
        files=validated_files,
        started_at=cast(str, obj["started_at"]),
        finished_at=cast(str, obj["finished_at"]),
        duration_s=cast(float, obj["duration_s"]),
        exit_code=cast(int, obj["exit_code"]),
        timed_out=cast(bool, obj["timed_out"]),
        output_digest=cast(str, obj["output_digest"]),
        stdout_truncated=cast(bool, obj["stdout_truncated"]),
        stderr_truncated=cast(bool, obj["stderr_truncated"]),
        verdict=cast(metal_receipt.ReceiptVerdict, obj["verdict"]),
    )
    if not hmac.compare_digest(receipt_digest, receipt.receipt_digest):
        raise SwarmCIRunnerError(
            "digest_mismatch",
            f"shard receipt_digest mismatch: expected {receipt.receipt_digest}, got {receipt_digest}",
        )
    return receipt


def write_shard_receipt_atomic(path: Path, receipt: ShardReceipt) -> Path:
    """Self-verify serialized shard receipt bytes and persist atomically."""
    rendered = (
        json.dumps(
            receipt.to_dict(),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    encoded = rendered.encode("utf-8")
    parse_and_validate_shard_receipt(encoded)
    metal_receipt.write_file_atomic(path, encoded, max_bytes=MAX_SHARD_RECEIPT_BYTES)
    return path


def verify_shard_receipt_file(
    path: Path,
    *,
    expected_head_sha: str | None = None,
    expected_total_shards: int | None = None,
    expected_plan_digest: str | None = None,
    require_passing: bool = True,
    now_dt: datetime | None = None,
    max_age_s: float | None = None,
) -> ShardReceipt:
    """Read and fail-closed validate a per-shard receipt file."""
    raw = metal_receipt.read_regular_file(path, max_bytes=MAX_SHARD_RECEIPT_BYTES)
    receipt = parse_and_validate_shard_receipt(raw)

    if expected_head_sha is not None:
        clean_sha = _require_sha40(expected_head_sha, "expected_head_sha")
        if not hmac.compare_digest(receipt.head_sha, clean_sha):
            raise SwarmCIRunnerError(
                "head_sha_mismatch",
                f"shard receipt head_sha {receipt.head_sha} != expected {clean_sha}",
            )
    if expected_total_shards is not None:
        clean_total = _require_strict_int(
            expected_total_shards, "expected_total_shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS
        )
        if receipt.total_shards != clean_total:
            raise SwarmCIRunnerError(
                "total_shards_mismatch",
                f"shard receipt total_shards {receipt.total_shards} != expected {clean_total}",
            )
    if expected_plan_digest is not None:
        clean_plan = _require_sha256(expected_plan_digest, "expected_plan_digest")
        if not hmac.compare_digest(receipt.plan_digest, clean_plan):
            raise SwarmCIRunnerError(
                "plan_digest_mismatch",
                f"shard receipt plan_digest {receipt.plan_digest} != expected {clean_plan}",
            )
    if require_passing:
        if receipt.tree_dirty:
            raise SwarmCIRunnerError("dirty_tree", "shard receipt reports tree_dirty=true")
        if receipt.verdict != "PASSED" or receipt.exit_code != 0 or receipt.timed_out:
            raise SwarmCIRunnerError(
                "shard_failed",
                f"shard {receipt.shard_index}/{receipt.total_shards} failed "
                f"(verdict={receipt.verdict}, exit_code={receipt.exit_code}, "
                f"timed_out={receipt.timed_out})",
            )
    if max_age_s is not None:
        ref_now = datetime.now(UTC) if now_dt is None else now_dt
        _check_timestamp_freshness(
            receipt.finished_at,
            now_dt=ref_now,
            max_age_s=max_age_s,
            label=f"shard {receipt.shard_index}/{receipt.total_shards}",
        )
    return receipt


# ---------------------------------------------------------------------------
# Static stage validation and loading helpers
# ---------------------------------------------------------------------------


def _validate_stage_result_map(
    raw: object,
    *,
    require_all_static_passing: bool,
) -> dict[str, metal_receipt.StageResult]:
    if not isinstance(raw, Mapping):
        raise SwarmCIRunnerError(
            "invalid_stages", f"static stages must be an object, got {type(raw).__name__}"
        )
    mapping = cast(Mapping[object, object], raw)
    if len(mapping) < metal_receipt.MIN_STAGES or len(mapping) > metal_receipt.MAX_STAGES:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"static stages count {len(mapping)} outside "
            f"[{metal_receipt.MIN_STAGES}, {metal_receipt.MAX_STAGES}]",
        )
    out: dict[str, metal_receipt.StageResult] = {}
    for raw_name, raw_entry in mapping.items():
        name = _require_stage_name(raw_name, "static stage name")
        if name in _RESERVED_AGGREGATE_STAGE_NAMES or name.startswith(_SHARD_STAGE_PREFIX):
            raise SwarmCIRunnerError(
                "conflicting_stage_name",
                f"static stages must not contain reserved test/shard stage {name!r}",
            )
        if name in out:
            raise SwarmCIRunnerError("duplicate_stage", f"duplicate stage name: {name!r}")
        if isinstance(raw_entry, metal_receipt.StageResult):
            item: Mapping[str, object] = raw_entry.to_dict()
        elif isinstance(raw_entry, Mapping):
            item = cast(Mapping[str, object], raw_entry)
        else:
            raise SwarmCIRunnerError(
                "invalid_stage",
                f"stages[{name!r}] must be an object, got {type(raw_entry).__name__}",
            )
        keys = set(item.keys())
        missing = sorted(_EXPECTED_STAGE_KEYS - keys)
        if missing:
            raise SwarmCIRunnerError(
                "missing_fields", f"stages[{name!r}] missing required fields: {missing}"
            )
        extra = sorted(keys - _EXPECTED_STAGE_KEYS)
        if extra:
            raise SwarmCIRunnerError(
                "unknown_fields", f"stages[{name!r}] has unknown extra fields: {extra}"
            )
        entry = metal_receipt.StageResult(
            exit_code=_require_strict_int(
                item["exit_code"],
                f"stages[{name!r}].exit_code",
                min_val=metal_receipt.MIN_EXIT_CODE,
                max_val=metal_receipt.MAX_EXIT_CODE,
            ),
            duration_s=_require_finite_float(
                item["duration_s"],
                f"stages[{name!r}].duration_s",
                min_val=0.0,
                max_val=metal_receipt.MAX_DURATION_S,
            ),
            digest=_require_sha256(item["digest"], f"stages[{name!r}].digest"),
        )
        if require_all_static_passing and entry.exit_code != 0:
            raise SwarmCIRunnerError(
                "failed_static_stage",
                f"static stage {name!r} has non-zero exit_code {entry.exit_code}",
            )
        out[name] = entry

    if require_all_static_passing:
        missing_static = [s for s in metal_receipt.SWARMLAB_STATIC_STAGES if s not in out]
        if missing_static:
            raise SwarmCIRunnerError(
                "missing_static_stages",
                f"missing required static stages: {missing_static}",
            )
    return {name: out[name] for name in sorted(out)}


def _load_static_stages_source(
    *,
    head_sha: str,
    base_sha: str,
    static_receipt_path: Path | None = None,
    static_stages_file: Path | None = None,
    static_stages_json: str | None = None,
    static_stages: Mapping[str, metal_receipt.StageResult | Mapping[str, object]] | None = None,
    now_dt: datetime | None = None,
    max_age_s: float | None = None,
) -> tuple[dict[str, metal_receipt.StageResult], datetime | None, datetime | None]:
    """Load and fail-closed verify static stages from a SHA-bound fast receipt."""
    if (
        static_stages_file is not None
        or static_stages_json is not None
        or static_stages is not None
    ):
        raise SwarmCIRunnerError(
            "unbound_static_stages_refused",
            "unbound static stages (static_stages_file / static_stages_json / static_stages) "
            "lack head_sha and freshness binding and cannot be used; supply a verified "
            "--static-receipt or execute canonical --run-static-gates",
        )
    if static_receipt_path is None:
        raise SwarmCIRunnerError(
            "missing_static_stages",
            "emitting a full swarmlab-metal-receipt/v1 requires verified static stages "
            "(--static-receipt or --run-static-gates)",
        )

    verified = metal_receipt.verify_receipt_file(
        static_receipt_path,
        expected_sha=head_sha,
        require_mode="fast",
    )
    if not hmac.compare_digest(verified.base_sha, base_sha):
        raise SwarmCIRunnerError(
            "base_sha_mismatch",
            f"static receipt base_sha {verified.base_sha} != shard base_sha {base_sha}",
        )
    if max_age_s is not None:
        ref_now = datetime.now(UTC) if now_dt is None else now_dt
        _check_timestamp_freshness(
            verified.finished_at,
            now_dt=ref_now,
            max_age_s=max_age_s,
            label="static_receipt",
        )
    validated = _validate_stage_result_map(verified.stages, require_all_static_passing=True)
    _, s_dt = _parse_iso8601_tz(verified.started_at, "static_receipt.started_at")
    _, f_dt = _parse_iso8601_tz(verified.finished_at, "static_receipt.finished_at")
    return validated, s_dt, f_dt


def _parse_static_commands_json(raw_json: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    parsed = metal_receipt.loads_strict_json(raw_json, max_bytes=MAX_STATIC_COMMANDS_BYTES)
    if not isinstance(parsed, dict):
        raise SwarmCIRunnerError("invalid_argument", "static_commands_json must be a JSON object")
    obj = cast(dict[str, object], parsed)
    if not obj or len(obj) > metal_receipt.MAX_STAGES:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"static_commands_json stage count {len(obj)} outside [1, {metal_receipt.MAX_STAGES}]",
        )
    out: dict[str, tuple[tuple[str, ...], ...]] = {}
    for raw_name, raw_spec in obj.items():
        name = _require_stage_name(raw_name, "static command stage")
        if name in _RESERVED_AGGREGATE_STAGE_NAMES or name.startswith(_SHARD_STAGE_PREFIX):
            raise SwarmCIRunnerError(
                "conflicting_stage_name",
                f"static command stage name must not be reserved {name!r}",
            )
        if isinstance(raw_spec, list):
            spec_list = cast(list[object], raw_spec)
            if spec_list and isinstance(spec_list[0], list):
                if len(spec_list) > MAX_COMMAND_TOKENS:
                    raise SwarmCIRunnerError(
                        "out_of_bounds",
                        f"static_commands[{name!r}] command count {len(spec_list)} exceeds "
                        f"{MAX_COMMAND_TOKENS}",
                    )
                out[name] = tuple(
                    _validate_command_tokens(cmd, f"static_commands[{name!r}][{i}]")
                    for i, cmd in enumerate(spec_list)
                )
            else:
                out[name] = (_validate_command_tokens(spec_list, f"static_commands[{name!r}]"),)
        else:
            raise SwarmCIRunnerError(
                "invalid_command",
                f"static_commands[{name!r}] must be a command array, got {type(raw_spec).__name__}",
            )
    return out


# ---------------------------------------------------------------------------
# Shard execution engine (`run` subcommand)
# ---------------------------------------------------------------------------


def _shard_stage_name(index: int, total: int) -> str:
    return f"{_SHARD_STAGE_PREFIX}{index:02d}-of-{total:02d}"


def _shard_receipt_filename(index: int, total: int) -> str:
    return f"shard-{index:02d}-of-{total:02d}.json"


def _compute_unified_test_stage(
    shard_receipts: Sequence[ShardReceipt],
    *,
    plan_digest: str,
    total_shards: int,
    wall_span_s: float,
) -> metal_receipt.StageResult:
    ordered = sorted(shard_receipts, key=lambda item: item.shard_index)
    digest_payload: dict[str, object] = {
        "plan_digest": plan_digest,
        "total_shards": total_shards,
        "shards": [
            {
                "index": s.shard_index,
                "files": list(s.files),
                "exit_code": s.exit_code,
                "output_digest": s.output_digest,
                "receipt_digest": s.receipt_digest,
            }
            for s in ordered
        ],
    }
    test_digest = metal_receipt.canonical_domain_sha256(
        AGGREGATE_TEST_DIGEST_DOMAIN, digest_payload
    )
    first_fail = next((s.exit_code for s in ordered if s.exit_code != 0), 0)
    if first_fail == 0 and any(s.timed_out for s in ordered):
        first_fail = TIMEOUT_EXIT_CODE
    max_shard_dur = max((s.duration_s for s in ordered), default=0.0)
    bounded_dur = round(min(max_shard_dur, wall_span_s), 6) if wall_span_s > 0.0 else 0.0
    return metal_receipt.StageResult(
        exit_code=first_fail,
        duration_s=bounded_dur,
        digest=test_digest,
    )


@dataclass(frozen=True, slots=True)
class ShardRunRecord:
    """In-memory execution summary for one shard during `run`."""

    shard_index: int
    total_shards: int
    files: tuple[str, ...]
    command: tuple[str, ...]
    outcome: BoundedCommandOutcome
    receipt_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "shard_index": self.shard_index,
            "total_shards": self.total_shards,
            "spec": f"{self.shard_index}/{self.total_shards}",
            "files": list(self.files),
            "command": list(self.command),
            "exit_code": self.outcome.exit_code,
            "timed_out": self.outcome.timed_out,
            "started_at": self.outcome.started_at,
            "finished_at": self.outcome.finished_at,
            "duration_s": self.outcome.duration_s,
            "output_digest": self.outcome.output_digest,
            "stdout_bytes": self.outcome.stdout_bytes,
            "stderr_bytes": self.outcome.stderr_bytes,
            "stdout_truncated": self.outcome.stdout_truncated,
            "stderr_truncated": self.outcome.stderr_truncated,
            "verdict": "PASSED"
            if (self.outcome.exit_code == 0 and not self.outcome.timed_out)
            else "FAILED",
        }
        if self.receipt_path is not None:
            out["receipt_path"] = self.receipt_path
        return out


@dataclass(frozen=True, slots=True)
class ShardRunReport:
    """Structured return object for `run_shards`."""

    ok: bool
    status: Literal["planned", "passed", "failed"]
    head_sha: str
    base_sha: str
    tree_dirty: bool
    host: str
    plan: metal_receipt.ShardPlan
    selected_shards: tuple[int, ...]
    shard_results: tuple[ShardRunRecord, ...]
    static_stages: dict[str, metal_receipt.StageResult]
    receipt_emitted: bool
    receipt_path: str | None
    receipt_digest: str | None
    shard_receipt_paths: tuple[str, ...]
    cleanup_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": RUN_REPORT_SCHEMA_VERSION,
            "ok": self.ok,
            "status": self.status,
            "head_sha": self.head_sha,
            "base_sha": self.base_sha,
            "tree_dirty": self.tree_dirty,
            "host": self.host,
            "plan_digest": self.plan.plan_digest,
            "total_shards": self.plan.total_shards,
            "selected_shards": list(self.selected_shards),
            "plan": self.plan.to_dict(),
            "shard_results": [r.to_dict() for r in self.shard_results],
            "static_stages": {k: v.to_dict() for k, v in sorted(self.static_stages.items())},
            "receipt_emitted": self.receipt_emitted,
            "receipt_path": self.receipt_path,
            "receipt_digest": self.receipt_digest,
            "shard_receipt_paths": list(self.shard_receipt_paths),
        }
        if self.cleanup_error is not None:
            out["cleanup_error"] = self.cleanup_error
        return out


def _is_tracked_regular_file(
    repo_dir: Path,
    rel_path: str,
    *,
    timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> Path | None:
    """Return resolved path if ``repo_dir / rel_path`` is a regular, non-symlink, git-tracked file."""
    candidate = repo_dir / rel_path
    try:
        st = os.lstat(candidate)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    proc = _run_git(
        ["ls-files", "--error-unmatch", "--", rel_path],
        repo_dir=repo_dir,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        return None
    return candidate.resolve()


def _default_pytest_command(
    repo_dir: Path | None = None,
    *,
    git_timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> tuple[str, ...]:
    """Return the hardened canonical pytest command prefix.

    Passes ``-P`` (``safe_path``) so the repository working directory is never
    prepended to ``sys.path[0]`` before ``-m pytest`` resolves, ``-B`` to avoid
    writing bytecode (paired with an isolated empty ``PYTHONPYCACHEPREFIX`` from
    ``_build_shard_env`` so pre-existing in-tree ``__pycache__/*.pyc`` and pytest
    assertion-rewrite caches are never read), and ``-c <repo_dir>/pyproject.toml``
    whenever the repo has a regular, git-tracked ``pyproject.toml`` so ignored
    config files cannot override pytest options.
    """
    cmd: list[str] = [sys.executable, "-P", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if repo_dir is not None:
        tracked_pyproject = _is_tracked_regular_file(
            repo_dir, "pyproject.toml", timeout_s=git_timeout_s
        )
        if tracked_pyproject is not None:
            cmd.extend(["-c", str(tracked_pyproject)])
    return tuple(cmd)


def _execute_static_gates(
    *,
    repo_dir: Path,
    run_tmp_root: Path,
    commands_by_stage: Mapping[str, Sequence[Sequence[str]]],
    timeout_s: float,
    max_output_bytes: int,
    run_context: RunContext,
) -> tuple[dict[str, metal_receipt.StageResult], datetime, datetime, bool]:
    results: dict[str, metal_receipt.StageResult] = {}
    earliest_dt: datetime | None = None
    latest_dt: datetime | None = None
    all_passed = True

    for stage_name in sorted(commands_by_stage):
        cmds = commands_by_stage[stage_name]
        stage_tmp = run_tmp_root / f"static-{stage_name}"
        stage_tmp.mkdir(mode=0o700, exist_ok=False)
        env = _build_shard_env(shard_tmpdir=stage_tmp)

        stage_start_dt = datetime.now(UTC)
        stage_t0 = time.monotonic()
        combined_out: list[str] = []
        combined_err: list[str] = []
        stage_rc = 0

        for cmd in cmds:
            remaining = timeout_s - (time.monotonic() - stage_t0)
            if remaining <= MIN_SHARD_TIMEOUT_S:
                stage_rc = TIMEOUT_EXIT_CODE
                combined_err.append(f"stage {stage_name!r} exceeded timeout {timeout_s}s")
                break
            outcome = run_command_bounded(
                cmd,
                cwd=repo_dir,
                env=env,
                timeout_s=remaining,
                max_output_bytes=max_output_bytes,
                run_context=run_context,
            )
            combined_out.append(outcome.stdout)
            combined_err.append(outcome.stderr)
            if outcome.timed_out:
                stage_rc = TIMEOUT_EXIT_CODE
                break
            if outcome.exit_code != 0:
                stage_rc = outcome.exit_code
                break

        stage_dur = round(max(0.0, time.monotonic() - stage_t0), 6)
        stage_end_dt = stage_start_dt + timedelta(seconds=stage_dur)
        if earliest_dt is None or stage_start_dt < earliest_dt:
            earliest_dt = stage_start_dt
        if latest_dt is None or stage_end_dt > latest_dt:
            latest_dt = stage_end_dt
        if stage_rc != 0:
            all_passed = False

        results[stage_name] = metal_receipt.StageResult(
            exit_code=stage_rc,
            duration_s=stage_dur,
            digest=metal_receipt.digest_stage_output(
                "\n".join(combined_out), "\n".join(combined_err)
            ),
        )

    now_dt = datetime.now(UTC)
    return results, earliest_dt or now_dt, latest_dt or now_dt, all_passed


def run_shards(
    *,
    repo_dir: Path,
    tests_dir: Path = Path("tests"),
    shards: int = 1,
    shard_index: int | None = None,
    workers: int = DEFAULT_WORKERS,
    durations_path: Path | None = None,
    durations: Mapping[str, float] | None = None,
    default_duration_s: float = metal_receipt.DEFAULT_TEST_DURATION_S,
    exclude_patterns: Sequence[str] = (),
    deselect_patterns: Sequence[str] = (),
    timeout_s: float = DEFAULT_SHARD_TIMEOUT_S,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    tmp_root: Path | None = None,
    use_dev_shm: bool = False,
    base_ref: str | None = None,
    base_sha: str | None = None,
    host: str | None = None,
    mode: Literal["full", "seq"] = "full",
    command_prefix: Sequence[str] | None = None,
    allow_dirty: bool = False,
    plan_only: bool = False,
    receipt_out: Path | None = None,
    shard_receipt_out: Path | None = None,
    shard_receipts_dir: Path | None = None,
    static_receipt_path: Path | None = None,
    static_stages_file: Path | None = None,
    static_stages_json: str | None = None,
    static_stages: Mapping[str, metal_receipt.StageResult | Mapping[str, object]] | None = None,
    run_static_gates: bool = False,
    static_commands_json: str | None = None,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    now_dt: datetime | None = None,
    git_timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> ShardRunReport:
    """Execute deterministic test shards and emit fail-closed self-verified receipts."""
    # Unlink any pre-existing regular receipt outputs FIRST (preserving symlink
    # and non-regular-file safety checks) so early flag, static-stage, or
    # tests-dir validation errors can never leave a stale passing receipt on disk.
    _unlink_stale_run_receipt_outputs(
        plan_only=plan_only,
        receipt_out=receipt_out,
        shard_receipt_out=shard_receipt_out,
        shard_receipts_dir=shard_receipts_dir,
        shards=shards,
        shard_index=shard_index,
    )

    clean_shards = _require_strict_int(shards, "shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS)
    clean_workers = _require_strict_int(
        workers, "workers", min_val=MIN_WORKERS, max_val=MAX_WORKERS
    )
    clean_timeout = _require_finite_float(
        timeout_s, "timeout_s", min_val=MIN_SHARD_TIMEOUT_S, max_val=MAX_SHARD_TIMEOUT_S
    )
    clean_cap = _require_strict_int(
        max_output_bytes,
        "max_output_bytes",
        min_val=MIN_OUTPUT_BYTES,
        max_val=MAX_OUTPUT_BYTES_LIMIT,
    )
    clean_max_age = _require_finite_float(
        max_age_s, "max_age_s", min_val=MIN_MAX_AGE_S, max_val=MAX_MAX_AGE_S
    )
    clean_mode = _require_full_mode(mode, "mode")
    clean_allow_dirty = _require_strict_bool(allow_dirty, "allow_dirty")
    clean_plan_only = _require_strict_bool(plan_only, "plan_only")
    clean_use_dev_shm = _require_strict_bool(use_dev_shm, "use_dev_shm")
    clean_run_static = _require_strict_bool(run_static_gates, "run_static_gates")
    clean_host = _require_host(socket.gethostname() if host is None else host, "host")

    clean_shard_index: int | None = None
    if shard_index is not None:
        clean_shard_index = _require_strict_int(
            shard_index, "shard_index", min_val=1, max_val=clean_shards
        )
        if clean_workers > 1:
            raise SwarmCIRunnerError(
                "invalid_argument", "--shard-index cannot be combined with --workers > 1"
            )
    if shard_receipt_out is not None and clean_shard_index is None:
        raise SwarmCIRunnerError("invalid_argument", "--shard-receipt-out requires --shard-index")
    if receipt_out is not None and clean_shard_index is not None:
        raise SwarmCIRunnerError(
            "invalid_argument",
            "cannot emit a full-suite --receipt-out when running a single --shard-index; "
            "use --shard-receipt-out and then 'aggregate'",
        )

    if len(deselect_patterns) > MAX_DESELECT_PATTERNS:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"deselect pattern count {len(deselect_patterns)} exceeds {MAX_DESELECT_PATTERNS}",
        )
    clean_deselect = tuple(_validate_pattern(p, "deselect") for p in deselect_patterns)

    if (
        static_stages_file is not None
        or static_stages_json is not None
        or static_stages is not None
    ):
        raise SwarmCIRunnerError(
            "unbound_static_stages_refused",
            "unbound static stages (static_stages_file / static_stages_json / static_stages) "
            "lack head_sha and freshness binding and cannot be used; supply a verified "
            "--static-receipt or execute canonical --run-static-gates",
        )

    wants_any_receipt = (
        receipt_out is not None or shard_receipt_out is not None or shard_receipts_dir is not None
    )

    # Fail closed: never emit any verified full or shard receipt when tests are
    # excluded/deselected, when custom pytest/static commands override defaults,
    # or when --tests-dir points away from the canonical <repo>/tests root.
    if not clean_plan_only and wants_any_receipt:
        _require_canonical_tests_dir(repo_dir, tests_dir)
        if exclude_patterns:
            raise SwarmCIRunnerError(
                "excluded_tests_receipt_refused",
                "refusing to emit verified receipt when --exclude patterns are active; "
                "omit receipt output flags for local filtered debug runs",
            )
        if clean_deselect:
            raise SwarmCIRunnerError(
                "deselected_tests_receipt_refused",
                "refusing to emit verified receipt when --deselect patterns are active; "
                "omit receipt output flags for local deselected debug runs",
            )
        if command_prefix is not None:
            raise SwarmCIRunnerError(
                "custom_command_receipt_refused",
                "refusing to emit verified receipt with custom --command-json / command_prefix; "
                "only the canonical pytest command may emit verified receipts",
            )
        if static_commands_json is not None:
            raise SwarmCIRunnerError(
                "custom_static_commands_receipt_refused",
                "refusing to emit verified receipt with custom --static-commands-json; "
                "use a verified --static-receipt or canonical --run-static-gates",
            )

    validated_custom_cmd = (
        None
        if command_prefix is None
        else _validate_command_tokens(command_prefix, "command_prefix")
    )

    static_cmds: dict[str, tuple[tuple[str, ...], ...]] | None = None
    if static_commands_json is not None:
        if clean_run_static:
            raise SwarmCIRunnerError(
                "invalid_argument",
                "--run-static-gates and --static-commands-json are mutually exclusive",
            )
        static_cmds = _parse_static_commands_json(static_commands_json)
    elif clean_run_static:
        static_cmds = dict(DEFAULT_STATIC_GATE_COMMANDS)

    has_supplied_static = static_receipt_path is not None
    if static_cmds is not None and has_supplied_static:
        raise SwarmCIRunnerError(
            "invalid_argument",
            "cannot combine running static gates with pre-supplied static receipt",
        )

    # Validate explicit tmp_root even in plan_only mode so bad configs fail early.
    validated_tmp_root: Path | None = None
    if tmp_root is not None or clean_use_dev_shm or not clean_plan_only:
        validated_tmp_root = resolve_tmp_root(tmp_root=tmp_root, use_dev_shm=clean_use_dev_shm)

    pre_git = inspect_git_state(
        repo_dir,
        base_ref=base_ref,
        base_sha=base_sha,
        timeout_s=git_timeout_s,
    )

    cmd_prefix = (
        _default_pytest_command(repo_dir, git_timeout_s=git_timeout_s)
        if validated_custom_cmd is None
        else validated_custom_cmd
    )

    if not clean_plan_only:
        if pre_git.tree_dirty and not clean_allow_dirty:
            raise SwarmCIRunnerError(
                "dirty_worktree",
                f"refusing to run on dirty worktree ({len(pre_git.dirty_entries)} modified/untracked "
                "entries); commit/stash changes or pass --allow-dirty for non-receipt debugging",
            )
        if pre_git.tree_dirty and clean_allow_dirty and wants_any_receipt:
            raise SwarmCIRunnerError(
                "dirty_worktree_receipt_refused",
                "refusing to emit any verified receipt from a dirty worktree even with --allow-dirty",
            )
        if receipt_out is not None:
            if not has_supplied_static and static_cmds is None:
                raise SwarmCIRunnerError(
                    "missing_static_stages",
                    "emitting a full swarmlab-metal-receipt/v1 via --receipt-out requires "
                    "--static-receipt or --run-static-gates",
                )
            if static_cmds is not None:
                missing_cmds = [
                    s for s in metal_receipt.SWARMLAB_STATIC_STAGES if s not in static_cmds
                ]
                if missing_cmds:
                    raise SwarmCIRunnerError(
                        "missing_static_stages",
                        f"static commands missing required static stages: {missing_cmds}",
                    )

    # Pre-validate supplied static receipt before running test shards.
    loaded_static_stages: dict[str, metal_receipt.StageResult] = {}
    static_start_dt: datetime | None = None
    static_end_dt: datetime | None = None
    if not clean_plan_only and has_supplied_static:
        loaded_static_stages, static_start_dt, static_end_dt = _load_static_stages_source(
            head_sha=pre_git.head_sha,
            base_sha=pre_git.base_sha,
            static_receipt_path=static_receipt_path,
            now_dt=now_dt,
            max_age_s=clean_max_age,
        )

    plan = discover_and_plan_shards(
        repo_dir,
        tests_dir=tests_dir,
        shards=clean_shards,
        durations_path=durations_path,
        durations=durations,
        default_duration_s=default_duration_s,
        exclude_patterns=exclude_patterns,
    )

    if clean_shard_index is not None:
        selected_assignments = (plan.shards[clean_shard_index - 1],)
    else:
        selected_assignments = plan.shards
    selected_indices = tuple(a.index for a in selected_assignments)

    if clean_plan_only:
        return ShardRunReport(
            ok=True,
            status="planned",
            head_sha=pre_git.head_sha,
            base_sha=pre_git.base_sha,
            tree_dirty=pre_git.tree_dirty,
            host=clean_host,
            plan=plan,
            selected_shards=selected_indices,
            shard_results=(),
            static_stages={},
            receipt_emitted=False,
            receipt_path=None,
            receipt_digest=None,
            shard_receipt_paths=(),
        )

    assert validated_tmp_root is not None
    run_tmp_dir = Path(tempfile.mkdtemp(prefix="swarmlab-ci-", dir=validated_tmp_root))

    records_by_idx: dict[int, ShardRunRecord] = {}
    static_ok = True
    cleanup_error: str | None = None
    run_context = RunContext()
    active_exc: BaseException | None = None

    try:
        os.chmod(run_tmp_dir, 0o700)
        with _cancel_on_signals(run_context):
            if static_cmds is not None:
                (
                    loaded_static_stages,
                    static_start_dt,
                    static_end_dt,
                    static_ok,
                ) = _execute_static_gates(
                    repo_dir=repo_dir,
                    run_tmp_root=run_tmp_dir,
                    commands_by_stage=static_cmds,
                    timeout_s=clean_timeout,
                    max_output_bytes=clean_cap,
                    run_context=run_context,
                )

            def _exec_one(assignment: metal_receipt.ShardAssignment) -> ShardRunRecord:
                shard_tmp = run_tmp_dir / f"shard-{assignment.index:02d}-of-{assignment.total:02d}"
                shard_tmp.mkdir(mode=0o700, exist_ok=False)
                deselect_flags = tuple(f"--deselect={p}" for p in clean_deselect)
                full_cmd = (*cmd_prefix, *deselect_flags, *assignment.files)
                env = _build_shard_env(
                    shard_tmpdir=shard_tmp,
                    shard_index=assignment.index,
                    total_shards=assignment.total,
                    plan_digest=plan.plan_digest,
                )
                outcome = run_command_bounded(
                    full_cmd,
                    cwd=repo_dir,
                    env=env,
                    timeout_s=clean_timeout,
                    max_output_bytes=clean_cap,
                    run_context=run_context,
                )
                return ShardRunRecord(
                    shard_index=assignment.index,
                    total_shards=assignment.total,
                    files=assignment.files,
                    command=full_cmd,
                    outcome=outcome,
                )

            effective_workers = min(clean_workers, len(selected_assignments))
            if effective_workers == 1:
                for assignment in selected_assignments:
                    rec = _exec_one(assignment)
                    records_by_idx[rec.shard_index] = rec
            else:
                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    futures = [pool.submit(_exec_one, a) for a in selected_assignments]
                    for fut in futures:
                        rec = fut.result()
                        records_by_idx[rec.shard_index] = rec
    except BaseException as exc:
        active_exc = exc
        raise
    finally:
        try:
            _safe_cleanup_dir(run_tmp_dir)
        except (SwarmCIRunnerError, OSError) as cleanup_exc:
            formatted_cleanup = (
                f"{cleanup_exc.reason}: {cleanup_exc.message}"
                if isinstance(cleanup_exc, SwarmCIRunnerError)
                else f"io_error: {cleanup_exc.strerror or cleanup_exc}"
            )
            if active_exc is not None:
                active_exc.add_note(f"temp directory cleanup also failed: {formatted_cleanup}")
            else:
                cleanup_error = formatted_cleanup

    ordered_records = tuple(records_by_idx[idx] for idx in sorted(records_by_idx))

    # Re-check repo HEAD and cleanliness AFTER tests complete so concurrent
    # branch mutation or test tree pollution cannot forge a receipt.
    post_git = inspect_git_state(
        repo_dir,
        base_sha=pre_git.base_sha,
        timeout_s=git_timeout_s,
    )
    if not hmac.compare_digest(post_git.head_sha, pre_git.head_sha):
        raise SwarmCIRunnerError(
            "head_sha_mutated",
            f"repo HEAD mutated during run ({pre_git.head_sha} -> {post_git.head_sha}); "
            "refusing to emit receipt",
        )
    if not pre_git.tree_dirty and post_git.tree_dirty:
        raise SwarmCIRunnerError(
            "worktree_mutated_during_run",
            f"working tree became dirty during run ({len(post_git.dirty_entries)} entries); "
            "refusing to emit receipt",
        )

    shards_ok = all(
        rec.outcome.exit_code == 0 and not rec.outcome.timed_out for rec in ordered_records
    )
    all_ok = shards_ok and static_ok and cleanup_error is None

    # Build per-shard receipts in memory (used for --shard-receipt-out,
    # --shard-receipts-dir, and full-suite test stage aggregation).
    built_shard_receipts: list[ShardReceipt] = []
    for rec in ordered_records:
        built_shard_receipts.append(
            build_shard_receipt(
                head_sha=post_git.head_sha,
                base_sha=post_git.base_sha,
                tree_dirty=post_git.tree_dirty,
                host=clean_host,
                shard_index=rec.shard_index,
                total_shards=rec.total_shards,
                plan_digest=plan.plan_digest,
                files=rec.files,
                started_at=rec.outcome.started_at,
                finished_at=rec.outcome.finished_at,
                duration_s=rec.outcome.duration_s,
                exit_code=rec.outcome.exit_code,
                timed_out=rec.outcome.timed_out,
                output_digest=rec.outcome.output_digest,
                stdout_truncated=rec.outcome.stdout_truncated,
                stderr_truncated=rec.outcome.stderr_truncated,
            )
        )

    emitted_shard_paths: list[str] = []
    updated_records: list[ShardRunRecord] = list(ordered_records)

    if not post_git.tree_dirty and all_ok and shard_receipt_out is not None:
        assert len(built_shard_receipts) == 1
        sr = built_shard_receipts[0]
        written_path = write_shard_receipt_atomic(shard_receipt_out, sr)
        verify_shard_receipt_file(
            written_path,
            expected_head_sha=post_git.head_sha,
            expected_total_shards=plan.total_shards,
            expected_plan_digest=plan.plan_digest,
            require_passing=True,
        )
        emitted_shard_paths.append(str(written_path))
        rec0 = updated_records[0]
        updated_records[0] = ShardRunRecord(
            shard_index=rec0.shard_index,
            total_shards=rec0.total_shards,
            files=rec0.files,
            command=rec0.command,
            outcome=rec0.outcome,
            receipt_path=str(written_path),
        )

    if not post_git.tree_dirty and all_ok and shard_receipts_dir is not None:
        metal_receipt.refuse_symlinks(shard_receipts_dir)
        shard_receipts_dir.mkdir(parents=True, exist_ok=True)
        metal_receipt.refuse_symlinks(shard_receipts_dir)
        for i, sr in enumerate(built_shard_receipts):
            dest = shard_receipts_dir / _shard_receipt_filename(sr.shard_index, sr.total_shards)
            written_path = write_shard_receipt_atomic(dest, sr)
            verify_shard_receipt_file(
                written_path,
                expected_head_sha=post_git.head_sha,
                expected_total_shards=plan.total_shards,
                expected_plan_digest=plan.plan_digest,
                require_passing=True,
            )
            emitted_shard_paths.append(str(written_path))
            rec = updated_records[i]
            updated_records[i] = ShardRunRecord(
                shard_index=rec.shard_index,
                total_shards=rec.total_shards,
                files=rec.files,
                command=rec.command,
                outcome=rec.outcome,
                receipt_path=str(written_path),
            )

    full_receipt_emitted = False
    full_receipt_path_str: str | None = None
    full_receipt_digest: str | None = None

    if receipt_out is not None and all_ok and not post_git.tree_dirty:
        # Verify all static stages are present and passing before sealing receipt.
        validated_static = _validate_stage_result_map(
            loaded_static_stages, require_all_static_passing=True
        )
        unified = _build_unified_metal_receipt(
            head_sha=post_git.head_sha,
            base_sha=post_git.base_sha,
            mode=clean_mode,
            host=clean_host,
            plan_digest=plan.plan_digest,
            total_shards=plan.total_shards,
            shard_receipts=built_shard_receipts,
            static_stages=validated_static,
            static_start_dt=static_start_dt,
            static_end_dt=static_end_dt,
        )
        written = metal_receipt.write_receipt_atomic(receipt_out, unified)
        verified = metal_receipt.verify_receipt_file(
            written,
            expected_sha=post_git.head_sha,
            require_mode=clean_mode,
        )
        full_receipt_emitted = True
        full_receipt_path_str = str(written)
        full_receipt_digest = verified.receipt_digest

    return ShardRunReport(
        ok=all_ok,
        status="passed" if all_ok else "failed",
        head_sha=post_git.head_sha,
        base_sha=post_git.base_sha,
        tree_dirty=post_git.tree_dirty,
        host=clean_host,
        plan=plan,
        selected_shards=selected_indices,
        shard_results=tuple(updated_records),
        static_stages=loaded_static_stages,
        receipt_emitted=full_receipt_emitted or bool(emitted_shard_paths),
        receipt_path=full_receipt_path_str,
        receipt_digest=full_receipt_digest,
        shard_receipt_paths=tuple(emitted_shard_paths),
        cleanup_error=cleanup_error,
    )


# ---------------------------------------------------------------------------
# Multi-node shard receipt aggregator (`aggregate` subcommand)
# ---------------------------------------------------------------------------


def _build_unified_metal_receipt(
    *,
    head_sha: str,
    base_sha: str,
    mode: Literal["full", "seq"],
    host: str,
    plan_digest: str,
    total_shards: int,
    shard_receipts: Sequence[ShardReceipt],
    static_stages: Mapping[str, metal_receipt.StageResult],
    static_start_dt: datetime | None,
    static_end_dt: datetime | None,
) -> metal_receipt.MetalReceipt:
    """Assemble a duration-consistent, digest-sealed swarmlab-metal-receipt/v1."""
    start_dts: list[datetime] = []
    end_dts: list[datetime] = []
    for sr in shard_receipts:
        _, s_dt = _parse_iso8601_tz(sr.started_at, "shard.started_at")
        _, f_dt = _parse_iso8601_tz(sr.finished_at, "shard.finished_at")
        start_dts.append(s_dt.astimezone(UTC))
        end_dts.append(f_dt.astimezone(UTC))
    if static_start_dt is not None:
        start_dts.append(static_start_dt.astimezone(UTC))
    if static_end_dt is not None:
        end_dts.append(static_end_dt.astimezone(UTC))

    earliest_dt = min(start_dts)
    latest_dt = max(end_dts)
    span_s = (latest_dt - earliest_dt).total_seconds()

    all_stages: dict[str, metal_receipt.StageResult] = dict(static_stages)
    for sr in sorted(shard_receipts, key=lambda item: item.shard_index):
        stage_name = _shard_stage_name(sr.shard_index, total_shards)
        all_stages[stage_name] = metal_receipt.StageResult(
            exit_code=sr.exit_code,
            duration_s=sr.duration_s,
            digest=sr.output_digest,
        )

    max_stage_dur = max((s.duration_s for s in all_stages.values()), default=0.0)
    if span_s < max_stage_dur:
        # When pre-supplied static stages lack timestamps and lasted longer than
        # the shard wall span, anchor start so wall duration covers every stage.
        earliest_dt = latest_dt - timedelta(seconds=max_stage_dur)
        span_s = max_stage_dur

    if span_s > metal_receipt.MAX_DURATION_S:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"aggregated wall span {span_s:.3f}s exceeds {metal_receipt.MAX_DURATION_S}s",
        )

    all_stages["test"] = _compute_unified_test_stage(
        shard_receipts,
        plan_digest=plan_digest,
        total_shards=total_shards,
        wall_span_s=span_s,
    )

    if len(all_stages) > metal_receipt.MAX_STAGES:
        raise SwarmCIRunnerError(
            "out_of_bounds",
            f"aggregated stage count {len(all_stages)} exceeds {metal_receipt.MAX_STAGES}",
        )

    return metal_receipt.build_receipt(
        head_sha=head_sha,
        base_sha=base_sha,
        tree_dirty=False,
        mode=mode,
        host=host,
        started_at=earliest_dt.isoformat(),
        finished_at=latest_dt.isoformat(),
        duration_s=round(span_s, 6),
        shards=total_shards,
        stages=all_stages,
    )


def _discover_receipt_files_in_dir(receipts_dir: Path) -> list[Path]:
    metal_receipt.refuse_symlinks(receipts_dir)
    try:
        st = os.lstat(receipts_dir)
    except FileNotFoundError as exc:
        raise SwarmCIRunnerError(
            "invalid_receipts_dir", f"shard receipts dir does not exist: {receipts_dir}"
        ) from exc
    except OSError as exc:
        raise SwarmCIRunnerError(
            "io_error",
            f"unable to inspect shard receipts dir {receipts_dir}: {exc.strerror or exc}",
        ) from exc
    if not stat.S_ISDIR(st.st_mode):
        raise SwarmCIRunnerError(
            "invalid_receipts_dir", f"shard receipts path is not a directory: {receipts_dir}"
        )
    paths: list[Path] = []
    for entry in sorted(os.scandir(receipts_dir), key=lambda e: e.name):
        if not entry.name.endswith(".json"):
            continue
        p = Path(entry.path)
        if entry.is_symlink():
            raise SwarmCIRunnerError(
                "symlink_rejected", f"refusing symlink shard receipt file: {p}"
            )
        paths.append(p)
        if len(paths) > MAX_SHARDS:
            raise SwarmCIRunnerError(
                "too_many_receipts",
                f"shard receipts directory contains more than {MAX_SHARDS} JSON files",
            )
    if not paths:
        raise SwarmCIRunnerError(
            "no_shard_receipts", f"no .json shard receipts found in {receipts_dir}"
        )
    return paths


@dataclass(frozen=True, slots=True)
class AggregateReport:
    """Result of fail-closed multi-node shard receipt aggregation."""

    output_path: Path
    receipt: metal_receipt.MetalReceipt
    plan_digest: str
    total_shards: int
    shard_hosts: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": True,
            "status": "aggregated_and_verified",
            "output": str(self.output_path),
            "schema_version": self.receipt.schema_version,
            "head_sha": self.receipt.head_sha,
            "base_sha": self.receipt.base_sha,
            "mode": self.receipt.mode,
            "shards": self.total_shards,
            "plan_digest": self.plan_digest,
            "shard_hosts": list(self.shard_hosts),
            "stages": sorted(self.receipt.stages),
            "verdict": self.receipt.verdict,
            "receipt_digest": self.receipt.receipt_digest,
        }


def aggregate_shard_receipts(
    shard_receipt_paths: Sequence[Path],
    *,
    output_path: Path,
    repo_dir: Path = Path("."),
    tests_dir: Path = Path("tests"),
    durations_path: Path | None = None,
    durations: Mapping[str, float] | None = None,
    default_duration_s: float = metal_receipt.DEFAULT_TEST_DURATION_S,
    expected_head_sha: str | None = None,
    expected_shards: int | None = None,
    expected_plan_digest: str | None = None,
    static_receipt_path: Path | None = None,
    static_stages_file: Path | None = None,
    static_stages_json: str | None = None,
    static_stages: Mapping[str, metal_receipt.StageResult | Mapping[str, object]] | None = None,
    mode: Literal["full", "seq"] = "full",
    host: str | None = None,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    now_dt: datetime | None = None,
    git_timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> AggregateReport:
    """Aggregate per-shard receipts from bare-metal nodes into one verified full receipt."""
    # Remove any pre-existing regular file at output_path first (after symlink/type checks)
    # so a failed aggregation never leaves a stale passing receipt on disk.
    _unlink_stale_receipt_output(output_path)

    # Unconditionally require the canonical <repo_dir>/tests root for aggregation
    # so verified aggregated receipts can never be produced against a test subtree.
    _require_canonical_tests_dir(repo_dir, tests_dir)

    if not shard_receipt_paths:
        raise SwarmCIRunnerError("no_shard_receipts", "at least one shard receipt is required")
    if len(shard_receipt_paths) > MAX_SHARDS:
        raise SwarmCIRunnerError(
            "too_many_receipts",
            f"provided {len(shard_receipt_paths)} shard receipts (max {MAX_SHARDS})",
        )

    if (
        static_stages_file is not None
        or static_stages_json is not None
        or static_stages is not None
    ):
        raise SwarmCIRunnerError(
            "unbound_static_stages_refused",
            "unbound static stages (static_stages_file / static_stages_json / static_stages) "
            "lack head_sha and freshness binding and cannot be used for aggregation; "
            "supply a verified --static-receipt",
        )

    clean_mode = _require_full_mode(mode, "mode")
    clean_host = _require_host(socket.gethostname() if host is None else host, "host")
    clean_max_age = _require_finite_float(
        max_age_s, "max_age_s", min_val=MIN_MAX_AGE_S, max_val=MAX_MAX_AGE_S
    )
    ref_now = datetime.now(UTC) if now_dt is None else now_dt
    clean_expected_sha = (
        _require_sha40(expected_head_sha, "expected_head_sha")
        if expected_head_sha is not None
        else None
    )
    clean_expected_shards = (
        _require_strict_int(
            expected_shards, "expected_shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS
        )
        if expected_shards is not None
        else None
    )
    clean_expected_plan = (
        _require_sha256(expected_plan_digest, "expected_plan_digest")
        if expected_plan_digest is not None
        else None
    )

    pre_repo = inspect_git_state(repo_dir, timeout_s=git_timeout_s)
    if pre_repo.tree_dirty:
        raise SwarmCIRunnerError(
            "dirty_worktree",
            f"refusing to aggregate against dirty repository checkout ({len(pre_repo.dirty_entries)} "
            "modified/untracked/hidden entries)",
        )
    if clean_expected_sha is not None and not hmac.compare_digest(
        pre_repo.head_sha, clean_expected_sha
    ):
        raise SwarmCIRunnerError(
            "repo_head_mismatch",
            f"repo HEAD {pre_repo.head_sha} != expected_head_sha {clean_expected_sha}",
        )

    parsed_by_index: dict[int, ShardReceipt] = {}
    anchor_head_sha = clean_expected_sha
    anchor_base_sha: str | None = None
    anchor_total_shards = clean_expected_shards
    anchor_plan_digest = clean_expected_plan

    for path in shard_receipt_paths:
        sr = verify_shard_receipt_file(
            path,
            expected_head_sha=anchor_head_sha,
            expected_total_shards=anchor_total_shards,
            expected_plan_digest=anchor_plan_digest,
            require_passing=True,
            now_dt=ref_now,
            max_age_s=clean_max_age,
        )
        if anchor_head_sha is None:
            anchor_head_sha = sr.head_sha
        if anchor_base_sha is None:
            anchor_base_sha = sr.base_sha
        elif not hmac.compare_digest(sr.base_sha, anchor_base_sha):
            raise SwarmCIRunnerError(
                "base_sha_mismatch",
                f"shard {sr.shard_index}/{sr.total_shards} base_sha {sr.base_sha} "
                f"!= expected {anchor_base_sha}",
            )
        if anchor_total_shards is None:
            anchor_total_shards = sr.total_shards
        if anchor_plan_digest is None:
            anchor_plan_digest = sr.plan_digest

        if sr.shard_index in parsed_by_index:
            raise SwarmCIRunnerError(
                "duplicate_shard",
                f"duplicate or conflicting receipt for shard {sr.shard_index}/{anchor_total_shards}",
            )
        parsed_by_index[sr.shard_index] = sr

    assert anchor_head_sha is not None
    assert anchor_base_sha is not None
    assert anchor_total_shards is not None
    assert anchor_plan_digest is not None

    if not hmac.compare_digest(pre_repo.head_sha, anchor_head_sha):
        raise SwarmCIRunnerError(
            "repo_head_mismatch",
            f"repo HEAD {pre_repo.head_sha} != shard receipts head_sha {anchor_head_sha}",
        )

    expected_indices = set(range(1, anchor_total_shards + 1))
    missing = sorted(expected_indices - set(parsed_by_index.keys()))
    if missing:
        raise SwarmCIRunnerError(
            "missing_shards",
            f"missing shard receipts for indices {missing} of {anchor_total_shards}",
        )

    ordered_shards = tuple(parsed_by_index[idx] for idx in range(1, anchor_total_shards + 1))

    # Verify strict partition disjointness across aggregated shards.
    seen_files: set[str] = set()
    for sr in ordered_shards:
        for test_file in sr.files:
            if test_file in seen_files:
                raise SwarmCIRunnerError(
                    "duplicate_test_file_across_shards",
                    f"test file {test_file!r} appears in multiple shard receipts",
                )
            seen_files.add(test_file)

    # Authoritatively recompute deterministic test discovery + LPT shard plan from
    # the clean repository checkout at anchor_head_sha so fabricated plan_digests,
    # missing tests, extra tests, or nonexistent test filenames cannot slip in.
    recomputed_plan = discover_and_plan_shards(
        repo_dir,
        tests_dir=tests_dir,
        shards=anchor_total_shards,
        durations_path=durations_path,
        durations=durations,
        default_duration_s=default_duration_s,
        exclude_patterns=(),
    )
    post_repo = inspect_git_state(repo_dir, timeout_s=git_timeout_s)
    if not hmac.compare_digest(post_repo.head_sha, pre_repo.head_sha):
        raise SwarmCIRunnerError(
            "head_sha_mutated",
            f"repo HEAD mutated during aggregation ({pre_repo.head_sha} -> {post_repo.head_sha})",
        )
    if post_repo.tree_dirty:
        raise SwarmCIRunnerError(
            "worktree_mutated_during_run",
            f"repo working tree became dirty during aggregation ({len(post_repo.dirty_entries)} entries)",
        )
    if not hmac.compare_digest(recomputed_plan.plan_digest, anchor_plan_digest):
        raise SwarmCIRunnerError(
            "plan_digest_mismatch",
            f"shard receipts plan_digest {anchor_plan_digest} does not match recomputed "
            f"repo plan_digest {recomputed_plan.plan_digest}",
        )
    for sr in ordered_shards:
        expected_assignment = recomputed_plan.shards[sr.shard_index - 1]
        if sr.files != expected_assignment.files:
            raise SwarmCIRunnerError(
                "shard_files_mismatch",
                f"shard {sr.shard_index}/{anchor_total_shards} files {list(sr.files)} "
                f"do not match recomputed plan files {list(expected_assignment.files)}",
            )

    validated_static, static_start_dt, static_end_dt = _load_static_stages_source(
        head_sha=anchor_head_sha,
        base_sha=anchor_base_sha,
        static_receipt_path=static_receipt_path,
        now_dt=ref_now,
        max_age_s=clean_max_age,
    )

    unified = _build_unified_metal_receipt(
        head_sha=anchor_head_sha,
        base_sha=anchor_base_sha,
        mode=clean_mode,
        host=clean_host,
        plan_digest=anchor_plan_digest,
        total_shards=anchor_total_shards,
        shard_receipts=ordered_shards,
        static_stages=validated_static,
        static_start_dt=static_start_dt,
        static_end_dt=static_end_dt,
    )
    written = metal_receipt.write_receipt_atomic(output_path, unified)
    verified = metal_receipt.verify_receipt_file(
        written,
        expected_sha=anchor_head_sha,
        require_mode=clean_mode,
    )
    shard_hosts = tuple(sorted({sr.host for sr in ordered_shards}))
    return AggregateReport(
        output_path=written,
        receipt=verified,
        plan_digest=anchor_plan_digest,
        total_shards=anchor_total_shards,
        shard_hosts=shard_hosts,
    )


# ---------------------------------------------------------------------------
# Combined fail-closed merge-readiness gate (`gate-check` subcommand)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GateCheckReport:
    """Combined fail-closed result of merge-train pre-flight + receipt verification."""

    ok: bool
    status: Literal["ready", "rejected"]
    reason: str | None
    error: str | None
    expected_sha: str | None
    target_branch: str | None
    attestation_scope: Literal["single_branch", "target_branch_in_merge_train"]
    base_sha_matches: bool | None
    merge_train: metal_receipt.MergeTrainReport
    receipt: metal_receipt.MetalReceipt | None
    receipt_error_reason: str | None
    receipt_error_message: str | None

    def to_dict(self) -> dict[str, object]:
        receipt_block: dict[str, object]
        if self.receipt is not None:
            receipt_block = {
                "ok": self.receipt_error_reason is None,
                "schema_version": self.receipt.schema_version,
                "head_sha": self.receipt.head_sha,
                "base_sha": self.receipt.base_sha,
                "mode": self.receipt.mode,
                "shards": self.receipt.shards,
                "stages": sorted(self.receipt.stages),
                "verdict": self.receipt.verdict,
                "receipt_digest": self.receipt.receipt_digest,
                "finished_at": self.receipt.finished_at,
            }
            if self.receipt_error_reason is not None:
                receipt_block["reason"] = self.receipt_error_reason
                receipt_block["error"] = self.receipt_error_message
        else:
            receipt_block = {
                "ok": False,
                "reason": self.receipt_error_reason,
                "error": self.receipt_error_message,
            }

        out: dict[str, object] = {
            "schema_version": GATE_CHECK_SCHEMA_VERSION,
            "ok": self.ok,
            "status": self.status,
            "expected_sha": self.expected_sha,
            "target_branch": self.target_branch,
            "attestation_scope": self.attestation_scope,
            "base_sha_matches": self.base_sha_matches,
            "merge_train": self.merge_train.to_dict(),
            "receipt": receipt_block,
        }
        if self.reason is not None:
            out["reason"] = self.reason
            out["error"] = self.error
        return out


def run_gate_check(
    *,
    repo_dir: Path,
    base_ref: str,
    branches: Sequence[str],
    receipt_path: Path,
    expected_sha: str | None = None,
    target_branch: str | None = None,
    require_mode: metal_receipt.ReceiptMode = "full",
    require_stages: Sequence[str] | None = None,
    require_base_match: bool = True,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    now_dt: datetime | None = None,
    timeout_s: float = metal_receipt.DEFAULT_GIT_TIMEOUT_S,
) -> GateCheckReport:
    """Run check_merge_train + verify_receipt_file together as one fail-closed gate."""
    clean_mode = _require_any_mode(require_mode, "require_mode")
    clean_require_base = _require_strict_bool(require_base_match, "require_base_match")
    clean_max_age = _require_finite_float(
        max_age_s, "max_age_s", min_val=MIN_MAX_AGE_S, max_val=MAX_MAX_AGE_S
    )
    clean_expected_sha = (
        _require_sha40(expected_sha, "expected_sha") if expected_sha is not None else None
    )
    clean_target_branch = (
        _validate_git_ref(target_branch, "target_branch") if target_branch is not None else None
    )
    ref_now = datetime.now(UTC) if now_dt is None else now_dt

    merge_train = metal_receipt.check_merge_train(
        base_ref=base_ref,
        branches=branches,
        repo_dir=repo_dir,
        timeout_s=timeout_s,
    )

    attestation_scope: Literal["single_branch", "target_branch_in_merge_train"] = (
        "single_branch" if len(merge_train.branch_checks) == 1 else "target_branch_in_merge_train"
    )
    branch_shas = {check.branch: check.commit_sha for check in merge_train.branch_checks}
    resolved_expected_sha: str | None = None
    attested_target_branch: str | None = None
    receipt_error_reason: str | None = None
    receipt_error_message: str | None = None

    if clean_target_branch is not None:
        if clean_target_branch not in branch_shas:
            raise SwarmCIRunnerError(
                "unknown_target_branch",
                f"target_branch {clean_target_branch!r} is not in checked branches {list(branches)}",
            )
        attested_target_branch = clean_target_branch
        target_sha = branch_shas[clean_target_branch]
        if clean_expected_sha is not None and not hmac.compare_digest(
            clean_expected_sha, target_sha
        ):
            receipt_error_reason = "expected_sha_branch_mismatch"
            receipt_error_message = (
                f"expected_sha {clean_expected_sha} does not match target branch "
                f"{clean_target_branch!r} commit {target_sha}"
            )
        resolved_expected_sha = target_sha
    elif len(merge_train.branch_checks) == 1:
        sole_check = merge_train.branch_checks[0]
        attested_target_branch = sole_check.branch
        if clean_expected_sha is not None and not hmac.compare_digest(
            clean_expected_sha, sole_check.commit_sha
        ):
            receipt_error_reason = "expected_sha_branch_mismatch"
            receipt_error_message = (
                f"expected_sha {clean_expected_sha} does not match branch "
                f"{sole_check.branch!r} commit {sole_check.commit_sha}"
            )
        resolved_expected_sha = sole_check.commit_sha
    else:
        if clean_expected_sha is None:
            raise SwarmCIRunnerError(
                "ambiguous_expected_sha",
                "checking multiple branches requires --expected-sha or --target-branch",
            )
        resolved_expected_sha = clean_expected_sha
        matching_branches = [
            check.branch
            for check in merge_train.branch_checks
            if hmac.compare_digest(check.commit_sha, clean_expected_sha)
        ]
        if not matching_branches:
            receipt_error_reason = "expected_sha_not_in_train"
            receipt_error_message = (
                f"expected_sha {clean_expected_sha} does not match any branch in "
                f"merge train {list(branch_shas.keys())}"
            )
        elif len(matching_branches) > 1:
            receipt_error_reason = "ambiguous_target_branch"
            receipt_error_message = (
                f"expected_sha {clean_expected_sha} matches multiple branches "
                f"{matching_branches}; specify --target-branch"
            )
        else:
            attested_target_branch = matching_branches[0]

    verified_receipt: metal_receipt.MetalReceipt | None = None
    base_sha_matches: bool | None = None

    if receipt_error_reason is None:
        assert resolved_expected_sha is not None
        assert attested_target_branch is not None
        try:
            verified_receipt = metal_receipt.verify_receipt_file(
                receipt_path,
                expected_sha=resolved_expected_sha,
                require_mode=clean_mode,
                require_stages=require_stages,
            )
            if not hmac.compare_digest(
                verified_receipt.head_sha, branch_shas[attested_target_branch]
            ):
                raise SwarmCIRunnerError(
                    "expected_sha_not_in_train",
                    f"receipt head_sha {verified_receipt.head_sha} does not match "
                    f"attested target branch {attested_target_branch!r}",
                )
            base_sha_matches = hmac.compare_digest(verified_receipt.base_sha, merge_train.base_sha)
            _check_timestamp_freshness(
                verified_receipt.finished_at,
                now_dt=ref_now,
                max_age_s=clean_max_age,
                label="receipt",
            )
            if clean_require_base and not base_sha_matches:
                receipt_error_reason = "base_sha_mismatch"
                receipt_error_message = (
                    f"receipt base_sha {verified_receipt.base_sha} does not match "
                    f"merge-train base_sha {merge_train.base_sha}"
                )
        except metal_receipt.MetalReceiptError as exc:
            receipt_error_reason = exc.reason
            receipt_error_message = exc.message

    if not merge_train.all_clean:
        return GateCheckReport(
            ok=False,
            status="rejected",
            reason="merge_train_conflict",
            error=(
                f"merge train has conflicts in branches {list(merge_train.serial_staging)} "
                f"(files={list(merge_train.colliding_files)})"
            ),
            expected_sha=resolved_expected_sha,
            target_branch=attested_target_branch,
            attestation_scope=attestation_scope,
            base_sha_matches=base_sha_matches,
            merge_train=merge_train,
            receipt=verified_receipt,
            receipt_error_reason=receipt_error_reason,
            receipt_error_message=receipt_error_message,
        )

    if receipt_error_reason is not None or verified_receipt is None:
        return GateCheckReport(
            ok=False,
            status="rejected",
            reason=receipt_error_reason or "receipt_invalid",
            error=receipt_error_message or "receipt verification failed",
            expected_sha=resolved_expected_sha,
            target_branch=attested_target_branch,
            attestation_scope=attestation_scope,
            base_sha_matches=base_sha_matches,
            merge_train=merge_train,
            receipt=verified_receipt,
            receipt_error_reason=receipt_error_reason,
            receipt_error_message=receipt_error_message,
        )

    return GateCheckReport(
        ok=True,
        status="ready",
        reason=None,
        error=None,
        expected_sha=resolved_expected_sha,
        target_branch=attested_target_branch,
        attestation_scope=attestation_scope,
        base_sha_matches=base_sha_matches,
        merge_train=merge_train,
        receipt=verified_receipt,
        receipt_error_reason=None,
        receipt_error_message=None,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_json(payload: Mapping[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute the ``run`` subcommand after CLI argument parsing succeeds.

    Stale-receipt boundary: ``argparse.ArgumentParser.parse_args`` exits
    immediately with ``EXIT_USAGE`` (2) on malformed CLI syntax or invalid flag
    types before ``_cmd_run`` is entered, so pre-existing receipt files are NOT
    unlinked on exit-2 usage errors. Once parsing succeeds, this handler unlinks
    any pre-existing regular receipt files at ``--receipt-out``,
    ``--shard-receipt-out``, and ``--shard-receipts-dir`` up front before any
    semantic validation, discovery, or test execution can fail closed (exit 1).
    Callers must check the process exit code and never consume a receipt path
    after a non-zero exit (including exit 2).
    """
    receipt_out = Path(cast(str, args.receipt_out)) if args.receipt_out is not None else None
    shard_receipt_out = (
        Path(cast(str, args.shard_receipt_out)) if args.shard_receipt_out is not None else None
    )
    shard_receipts_dir = (
        Path(cast(str, args.shard_receipts_dir)) if args.shard_receipts_dir is not None else None
    )
    # Unlink stale regular receipt outputs before any CLI flag parsing or
    # validation can fail closed.
    _unlink_stale_run_receipt_outputs(
        plan_only=bool(args.plan_only),
        receipt_out=receipt_out,
        shard_receipt_out=shard_receipt_out,
        shard_receipts_dir=shard_receipts_dir,
        shards=args.shards,
        shard_index=args.shard_index,
    )

    raw_command_json = cast(str | None, args.command_json)
    command_prefix: tuple[str, ...] | None = None
    if raw_command_json is not None:
        parsed_cmd = metal_receipt.loads_strict_json(
            raw_command_json, max_bytes=MAX_STATIC_COMMANDS_BYTES
        )
        command_prefix = _validate_command_tokens(parsed_cmd, "command-json")

    excludes: list[str] = []
    for raw_excl in cast(list[str], args.exclude or []):
        excludes.extend(_split_csv_strict(raw_excl, "exclude"))

    deselects = list(cast(list[str], args.deselect or []))

    report = run_shards(
        repo_dir=Path(cast(str, args.repo)),
        tests_dir=Path(cast(str, args.tests_dir)),
        shards=cast(int, args.shards),
        shard_index=cast(int | None, args.shard_index),
        workers=cast(int, args.workers),
        durations_path=Path(cast(str, args.durations)) if args.durations is not None else None,
        default_duration_s=cast(float, args.default_duration_s),
        exclude_patterns=excludes,
        deselect_patterns=deselects,
        timeout_s=cast(float, args.timeout),
        max_output_bytes=cast(int, args.max_output_bytes),
        tmp_root=Path(cast(str, args.tmp_root)) if args.tmp_root is not None else None,
        use_dev_shm=bool(args.use_dev_shm),
        base_ref=cast(str | None, args.base_ref),
        base_sha=cast(str | None, args.base_sha),
        host=cast(str | None, args.host),
        mode=cast(Literal["full", "seq"], args.mode),
        command_prefix=command_prefix,
        allow_dirty=bool(args.allow_dirty),
        plan_only=bool(args.plan_only),
        receipt_out=receipt_out,
        shard_receipt_out=shard_receipt_out,
        shard_receipts_dir=shard_receipts_dir,
        static_receipt_path=(
            Path(cast(str, args.static_receipt)) if args.static_receipt is not None else None
        ),
        run_static_gates=bool(args.run_static_gates),
        static_commands_json=cast(str | None, args.static_commands_json),
        max_age_s=cast(float, args.max_age_s),
        git_timeout_s=cast(float, args.git_timeout),
    )
    _print_json(report.to_dict())
    return EXIT_OK if report.ok else EXIT_FAIL


def _cmd_aggregate(args: argparse.Namespace) -> int:
    """Execute the ``aggregate`` subcommand after CLI argument parsing succeeds.

    Stale-receipt boundary: ``argparse.ArgumentParser.parse_args`` exits
    immediately with ``EXIT_USAGE`` (2) on malformed CLI syntax or invalid flag
    types before ``_cmd_aggregate`` is entered, so pre-existing files at
    ``--output`` are NOT unlinked on exit-2 usage errors. Once parsing succeeds,
    this handler unlinks any pre-existing regular file at ``--output`` up front
    before flag validation, ``--shard-receipts-dir`` discovery, or aggregation
    can fail closed (exit 1). Callers must check the process exit code and never
    consume ``--output`` after a non-zero exit (including exit 2).
    """
    output_path = Path(cast(str, args.output))
    # Unlink any stale prior passing receipt at --output BEFORE validating flags
    # or discovering --shard-receipts-dir so early errors never leave a stale
    # passing receipt behind.
    _unlink_stale_receipt_output(output_path)

    raw_paths = cast(list[str] | None, args.shard_receipts)
    raw_dir = cast(str | None, args.shard_receipts_dir)
    if raw_paths and raw_dir is not None:
        raise SwarmCIRunnerError(
            "invalid_argument", "--shard-receipts and --shard-receipts-dir are mutually exclusive"
        )
    if raw_dir is not None:
        paths = _discover_receipt_files_in_dir(Path(raw_dir))
    elif raw_paths:
        paths = [Path(p) for p in raw_paths]
    else:
        raise SwarmCIRunnerError(
            "no_shard_receipts",
            "provide either --shard-receipts or --shard-receipts-dir",
        )

    report = aggregate_shard_receipts(
        paths,
        output_path=output_path,
        repo_dir=Path(cast(str, args.repo_root)),
        tests_dir=Path(cast(str, args.tests_dir)),
        durations_path=Path(cast(str, args.durations)) if args.durations is not None else None,
        default_duration_s=cast(float, args.default_duration_s),
        expected_head_sha=cast(str | None, args.expected_sha),
        expected_shards=cast(int | None, args.expected_shards),
        expected_plan_digest=cast(str | None, args.expected_plan_digest),
        static_receipt_path=Path(cast(str, args.static_receipt)),
        mode=cast(Literal["full", "seq"], args.mode),
        host=cast(str | None, args.host),
        max_age_s=cast(float, args.max_age_s),
        git_timeout_s=cast(float, args.git_timeout),
    )
    _print_json(report.to_dict())
    return EXIT_OK


def _cmd_gate_check(args: argparse.Namespace) -> int:
    branches = _split_csv_strict(cast(str, args.branches), "branches")
    raw_stages = cast(str | None, args.require_stages)
    require_stages = _split_csv_strict(raw_stages, "require-stages") if raw_stages else None

    report = run_gate_check(
        repo_dir=Path(cast(str, args.repo)),
        base_ref=cast(str, args.base),
        branches=branches,
        receipt_path=Path(cast(str, args.receipt)),
        expected_sha=cast(str | None, args.expected_sha),
        target_branch=cast(str | None, args.target_branch),
        require_mode=cast(metal_receipt.ReceiptMode, args.require_mode),
        require_stages=require_stages,
        require_base_match=bool(args.require_base_match),
        max_age_s=cast(float, args.max_age_s),
        timeout_s=cast(float, args.timeout),
    )
    _print_json(report.to_dict())
    return EXIT_OK if report.ok else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarm_ci_runner.py",
        description=(
            "SwarmLab bare-metal deterministic shard executor, multi-node receipt aggregator, "
            "and combined fail-closed merge-readiness gate."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- run --
    p_run = sub.add_parser(
        "run",
        help="Plan and execute deterministic test shards with isolated TMPDIR and verified receipts.",
    )
    p_run.add_argument("--repo", default=".", help="Path to git repository (default: .).")
    p_run.add_argument(
        "--tests-dir",
        default="tests",
        help="Tests directory relative to --repo or inside --repo (default: tests).",
    )
    p_run.add_argument(
        "--shards",
        type=int,
        default=1,
        help=f"Total LPT shards ({MIN_SHARDS}..{MAX_SHARDS}, default: 1).",
    )
    p_run.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="1-based shard index to execute alone (for multi-node bare-metal distribution).",
    )
    p_run.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Bounded local parallel worker pool size ({MIN_WORKERS}..{MAX_WORKERS}, default: 1).",
    )
    p_run.add_argument("--durations", default=None, help="Optional JSON file of test durations.")
    p_run.add_argument(
        "--default-duration-s",
        type=float,
        default=metal_receipt.DEFAULT_TEST_DURATION_S,
        help=f"Fallback test duration in seconds (default: {metal_receipt.DEFAULT_TEST_DURATION_S}).",
    )
    p_run.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Test path or glob pattern to exclude (repeatable or comma-separated).",
    )
    p_run.add_argument(
        "--deselect",
        action="append",
        default=None,
        help="Explicit pytest --deselect target (repeatable).",
    )
    p_run.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_SHARD_TIMEOUT_S,
        help=f"Hard per-shard timeout in seconds ({MIN_SHARD_TIMEOUT_S}..{MAX_SHARD_TIMEOUT_S}).",
    )
    p_run.add_argument(
        "--max-output-bytes",
        type=int,
        default=DEFAULT_MAX_OUTPUT_BYTES,
        help=(
            f"Max captured stdout/stderr bytes per stream per shard "
            f"({MIN_OUTPUT_BYTES}..{MAX_OUTPUT_BYTES_LIMIT}, default: {DEFAULT_MAX_OUTPUT_BYTES})."
        ),
    )
    p_run.add_argument(
        "--tmp-root",
        default=None,
        help="Dedicated real non-symlink temp root (e.g., /dev/shm or local scratch dir).",
    )
    p_run.add_argument(
        "--use-dev-shm",
        action="store_true",
        help="Use /dev/shm as temp root (fails closed if unavailable or symlinked).",
    )
    p_run.add_argument("--base-ref", default=None, help="Base git ref for receipt base_sha.")
    p_run.add_argument("--base-sha", default=None, help="Explicit 40-hex base_sha.")
    p_run.add_argument("--host", default=None, help="Host identifier override.")
    p_run.add_argument(
        "--mode",
        choices=["full", "seq"],
        default="full",
        help="Receipt mode when emitting full swarmlab-metal-receipt/v1 (default: full).",
    )
    p_run.add_argument(
        "--command-json",
        default=None,
        help="Optional JSON array overriding the default pytest command prefix.",
    )
    p_run.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow running shards on a dirty worktree (still refuses to emit verified receipts).",
    )
    p_run.add_argument(
        "--plan-only",
        action="store_true",
        help="Dry-run: print deterministic LPT shard plan without executing tests.",
    )
    p_run.add_argument(
        "--receipt-out",
        default=None,
        help="Output path for self-verified swarmlab-metal-receipt/v1 (full run only).",
    )
    p_run.add_argument(
        "--shard-receipt-out",
        default=None,
        help="Output path for single swarmlab-shard-receipt/v1 (requires --shard-index).",
    )
    p_run.add_argument(
        "--shard-receipts-dir",
        default=None,
        help="Directory to write one swarmlab-shard-receipt/v1 per executed shard.",
    )
    p_run.add_argument(
        "--static-receipt",
        default=None,
        help="Path to verified fast swarmlab-metal-receipt/v1 supplying static stages.",
    )
    p_run.add_argument(
        "--run-static-gates",
        action="store_true",
        help="Execute canonical SwarmLab static gates alongside test shards.",
    )
    p_run.add_argument(
        "--static-commands-json",
        default=None,
        help=(
            "JSON object mapping static stage names to command token arrays for non-receipt "
            "local debugging (refused when emitting verified receipts)."
        ),
    )
    p_run.add_argument(
        "--max-age-s",
        type=float,
        default=DEFAULT_MAX_AGE_S,
        help=f"Maximum allowed --static-receipt age in seconds (default: {DEFAULT_MAX_AGE_S}).",
    )
    p_run.add_argument(
        "--git-timeout",
        type=float,
        default=metal_receipt.DEFAULT_GIT_TIMEOUT_S,
        help=f"Git command timeout in seconds (default: {metal_receipt.DEFAULT_GIT_TIMEOUT_S}).",
    )

    # -- aggregate --
    p_agg = sub.add_parser(
        "aggregate",
        help="Aggregate multi-node shard receipts into one verified full-suite metal receipt.",
    )
    p_agg.add_argument(
        "--repo-root",
        "--repo",
        dest="repo_root",
        default=".",
        help=(
            "Path to clean git repository checked out at the shard head_sha for "
            "recomputing authoritative plan_digest and shard file lists (default: .)."
        ),
    )
    p_agg.add_argument(
        "--tests-dir",
        default="tests",
        help="Tests directory relative to --repo-root or inside --repo-root (default: tests).",
    )
    p_agg.add_argument(
        "--durations",
        default=None,
        help="Optional JSON file of test durations used during shard planning.",
    )
    p_agg.add_argument(
        "--default-duration-s",
        type=float,
        default=metal_receipt.DEFAULT_TEST_DURATION_S,
        help=f"Fallback test duration in seconds (default: {metal_receipt.DEFAULT_TEST_DURATION_S}).",
    )
    p_agg.add_argument(
        "--shard-receipts",
        nargs="+",
        default=None,
        help="Paths to per-shard swarmlab-shard-receipt/v1 JSON files.",
    )
    p_agg.add_argument(
        "--shard-receipts-dir",
        default=None,
        help="Directory containing per-shard .json receipt files (non-recursive).",
    )
    p_agg.add_argument(
        "--output",
        required=True,
        help="Destination path for unified verified swarmlab-metal-receipt/v1 JSON.",
    )
    p_agg.add_argument("--expected-sha", default=None, help="Expected 40-hex head_sha.")
    p_agg.add_argument(
        "--expected-shards",
        type=int,
        default=None,
        help=f"Expected total_shards ({MIN_SHARDS}..{MAX_SHARDS}).",
    )
    p_agg.add_argument(
        "--expected-plan-digest", default=None, help="Expected 64-hex shard plan_digest."
    )
    p_agg.add_argument(
        "--static-receipt",
        required=True,
        help="Path to verified fast swarmlab-metal-receipt/v1 bound to the same head_sha.",
    )
    p_agg.add_argument(
        "--mode",
        choices=["full", "seq"],
        default="full",
        help="Mode for unified swarmlab-metal-receipt/v1 receipt (default: full).",
    )
    p_agg.add_argument("--host", default=None, help="Host identifier override.")
    p_agg.add_argument(
        "--max-age-s",
        type=float,
        default=DEFAULT_MAX_AGE_S,
        help=f"Maximum allowed receipt age in seconds (default: {DEFAULT_MAX_AGE_S}).",
    )
    p_agg.add_argument(
        "--git-timeout",
        type=float,
        default=metal_receipt.DEFAULT_GIT_TIMEOUT_S,
        help=f"Git command timeout in seconds (default: {metal_receipt.DEFAULT_GIT_TIMEOUT_S}).",
    )

    # -- gate-check --
    p_gate = sub.add_parser(
        "gate-check",
        help="Fail-closed merge-readiness gate: check-merge-train + verify receipt together.",
    )
    p_gate.add_argument("--repo", default=".", help="Path to git repository (default: .).")
    p_gate.add_argument("--base", required=True, help="Base git ref.")
    p_gate.add_argument(
        "--branches",
        required=True,
        help="Comma-separated candidate branch refs.",
    )
    p_gate.add_argument(
        "--receipt", required=True, help="Path to swarmlab-metal-receipt/v1 JSON receipt."
    )
    p_gate.add_argument(
        "--expected-sha", default=None, help="Optional explicit 40-hex expected HEAD SHA."
    )
    p_gate.add_argument(
        "--target-branch",
        default=None,
        help="Branch in --branches that --receipt attests to (optional for single branch).",
    )
    p_gate.add_argument(
        "--require-mode",
        choices=list(metal_receipt.VALID_MODES),
        default="full",
        help="Required receipt mode (default: full).",
    )
    p_gate.add_argument(
        "--require-stages",
        default=None,
        help="Comma-separated additional required passing stage names.",
    )
    p_gate.add_argument(
        "--require-base-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require receipt.base_sha == resolved merge-train base_sha "
            "(default: enabled; pass --no-require-base-match to explicitly opt out)."
        ),
    )
    p_gate.add_argument(
        "--max-age-s",
        type=float,
        default=DEFAULT_MAX_AGE_S,
        help=f"Maximum allowed receipt age in seconds (default: {DEFAULT_MAX_AGE_S}).",
    )
    p_gate.add_argument(
        "--timeout",
        type=float,
        default=metal_receipt.DEFAULT_GIT_TIMEOUT_S,
        help=f"Per-git-command timeout in seconds (default: {metal_receipt.DEFAULT_GIT_TIMEOUT_S}).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``run``, ``aggregate``, and ``gate-check``.

    Stale-receipt boundary: ``argparse.ArgumentParser.parse_args`` validates
    command-line syntax and argument types before subcommand dispatch and exits
    with ``EXIT_USAGE`` (2) on parse errors without touching the filesystem
    (pre-existing receipt output paths are NOT unlinked on exit-2 usage errors).
    After parsing succeeds, ``_cmd_run`` and ``_cmd_aggregate`` immediately
    unlink pre-existing regular receipt output files before semantic validation,
    discovery, or execution can fail closed with ``EXIT_FAIL`` (1). Callers must
    always inspect the exit status and treat any non-zero exit (1 or 2) as
    unverified.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cmd = cast(str, args.command)
        if cmd == "run":
            return _cmd_run(args)
        if cmd == "aggregate":
            return _cmd_aggregate(args)
        if cmd == "gate-check":
            return _cmd_gate_check(args)
        raise SwarmCIRunnerError("unknown_command", f"unsupported command: {cmd!r}")
    except metal_receipt.MetalReceiptError as exc:
        _print_json(
            {
                "ok": False,
                "status": "rejected",
                "reason": exc.reason,
                "error": exc.message,
            }
        )
        return EXIT_FAIL
    except RunnerCancelled as exc:
        _print_json(
            {
                "ok": False,
                "status": "cancelled",
                "reason": "cancelled",
                "error": str(exc),
            }
        )
        return EXIT_FAIL
    except OSError as exc:
        _print_json(
            {
                "ok": False,
                "status": "rejected",
                "reason": "io_error",
                "error": exc.strerror or str(exc),
            }
        )
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
