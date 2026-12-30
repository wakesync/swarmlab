"""Offline Rust kernels. Run only in a disposable, isolated Linux Witness guest.

This is a source-only adapter, not a patch applier or a security attestation.
Only the materialized files belong in agent workspaces. Never expose the pack.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Literal

_PACK = Path(__file__).resolve().parents[3] / "problems" / "rust-perf-pack-v1"
_LOCK = "9c8b5111fbd0474e5dc3047a982321e3475b19e8977b7ceecb54c759855c0cbc"
_LIMIT = 32768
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


def _run(baseline: str, source: str, reps: int, seed: int) -> str:
    rustc = shutil.which("rustc")
    if not rustc:
        raise _ToolchainError("missing rustc")
    files: dict[str, str] = json.loads(_read(_PACK / "lock.json", _LOCK))
    driver = _read(_PACK / "bench.rs", files["bench.rs"])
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
            subprocess.run(
                [*limits, "--as=4294967296", "--", *common, *args],
                cwd=tmp,
                env=options,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=True,
            )

        # Probe the actual option rather than rejecting newer compatible rustc builds.
        try:
            compile_rust("--print", "cfg")
        except (OSError, subprocess.SubprocessError) as exc:
            raise _ToolchainError("rustc alignment flag probe failed") from exc
        (root / "candidate.rs").write_text(source, encoding="ascii")
        compile_rust("--crate-type=rlib", "candidate.rs")
        (root / "baseline.rs").write_text(baseline, encoding="ascii")
        compile_rust("--crate-type=rlib", "baseline.rs")
        (root / "bench.rs").write_bytes(driver)
        compile_rust(
            "bench.rs",
            "--extern",
            "candidate=libcandidate.rlib",
            "--extern",
            "baseline=libbaseline.rlib",
        )
        proc = subprocess.run(
            [*limits, "--as=268435456", "--", "./bench", str(reps), str(seed)],
            cwd=tmp,
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=True,
        )
        return proc.stdout.decode("ascii").strip()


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
    """Grade full source against a trusted assignment, not an agent-selected task."""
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
        return Result(error=str(exc), seed=seed)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return Result(error="invalid submission or worker failure", seed=seed)
