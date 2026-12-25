#!/usr/bin/env python3
"""Compare the three arms of finished solo-vs-swarm fleet runs. Read-only.

    uv run python -B scripts/analyze_ab_run.py RUNS/solo-vs-swarm-* --json ab.json

Each ROOT holds one directory per arm: ``ROOT/ARM`` or ``ROOT/ARM/REPLICATE``. Arms pair by
root and replicate name. A ROOT without any run artifacts still counts as a block, so no winner
is named. For any other layout name every run: ``--run BLOCK ARM PATH``.
Without an output option the Markdown report goes to stdout. Output files must be new and
outside the run directories, on a path without symlinks or ``..``. Each appears complete or not
at all. If writing fails or is interrupted, outputs already in place are removed on a best-effort
basis. Two outputs are two separate links, so a SIGKILL or power loss can leave only one of them,
or a temporary ``.ab-report-*`` file. Exit status is 0 for any completed report, including one
without a conclusion, and 2 when the inputs cannot be compared.

Records are cross-checked, not authenticated: a forgery that changes every record of a run
consistently is not detected. swarmlab.rsi.coord_diagnostics lists what is and is not checked.
"""

from __future__ import annotations

import argparse
import errno
import os
import secrets
import stat
import sys
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rsi.coord_diagnostics import (
    AnalysisInputError,
    RunInput,
    analyze,
    discover_runs,
    render_json,
    render_markdown,
)

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _exists(name: str, parent: int) -> bool:
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _open_child(name: str, parent: int) -> int:
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=parent)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise AnalysisInputError("output path contains a symlink") from None
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            raise AnalysisInputError("output directory does not exist") from None
        raise


@contextmanager
def _pin_output(path: Path, protected: Sequence[Path]) -> Generator[tuple[int, str]]:
    """Check an output path and hold its directory open until the report is in place."""
    if ".." in path.parts:
        raise AnalysisInputError("output path must not contain '..'")
    if not path.name:
        raise AnalysisInputError("output path does not name a file")
    target = path.absolute()
    roots: set[tuple[int, int]] = set()
    for root in protected:
        if target.is_relative_to(root.resolve()):
            raise AnalysisInputError("output must be outside the run directories")
        with suppress(OSError):  # A run directory may be missing.
            roots.add(_identity(root.stat()))
    fd = os.open(target.anchor, _DIR_FLAGS)
    try:
        for part in (None, *target.parent.parts[1:]):
            if part is not None:
                child = _open_child(part, fd)
                os.close(fd)
                fd = child
            # The directories themselves are compared, because one can have several names.
            if _identity(os.fstat(fd)) in roots:
                raise AnalysisInputError("output must be outside the run directories")
        if _exists(path.name, fd):
            raise AnalysisInputError("output file already exists")
        yield fd, path.name
    finally:
        os.close(fd)


def _unlink_own(parent: int, name: str, own: tuple[int, int]) -> None:
    """Remove a name only if it is a link to the file this process wrote."""
    if _identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) == own:
        os.unlink(name, dir_fd=parent)


def _publish(outputs: Sequence[tuple[int, str, str]]) -> None:
    """Link every (directory, name, text) in place complete, and never overwrite.

    Errors and interrupts roll back all outputs, best effort. A crash between two links does not.
    """
    temps: list[tuple[int, str]] = []
    written: list[tuple[int, int]] = []
    attempted: list[tuple[int, str, tuple[int, int]]] = []
    try:
        for parent, _, text in outputs:
            temp = f".ab-report-{secrets.token_hex(16)}"
            temps.append((parent, temp))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(temp, flags, 0o600, dir_fd=parent), "wb") as stream:
                stream.write(text.encode("utf-8"))
                stream.flush()
                os.fchmod(stream.fileno(), 0o644)
                os.fsync(stream.fileno())
                written.append(_identity(os.fstat(stream.fileno())))
        for (parent, name, _), (_, temp), own in zip(outputs, tuple(temps), written, strict=True):
            # Recorded first, because an interrupt can arrive right after the link is made.
            attempted.append((parent, name, own))
            try:
                os.link(temp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            except FileExistsError:
                attempted.pop()  # The name belongs to someone else.
                raise
        while temps:
            parent, temp = temps[-1]
            os.unlink(temp, dir_fd=parent)
            temps.pop()
        for parent, _, _ in outputs:
            os.fsync(parent)
    except BaseException as exc:
        # Temporary files go last: while they exist, their inode numbers cannot be reused.
        for parent, name, own in attempted:
            with suppress(OSError):
                _unlink_own(parent, name, own)
        for parent, temp in temps:
            with suppress(OSError):
                os.unlink(temp, dir_fd=parent)
        if isinstance(exc, FileExistsError):
            raise AnalysisInputError("output file already exists") from None
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("roots", nargs="*", type=Path, metavar="ROOT")
    parser.add_argument(
        "--run", nargs=3, action="append", default=[], metavar=("BLOCK", "ARM", "PATH")
    )
    parser.add_argument(
        "--arm", action="append", help="Arm name, given three times to fix the set and the order."
    )
    parser.add_argument(
        "--target", type=float, help="Frontier score to time. Default: best score in each block."
    )
    parser.add_argument("--json", type=Path, metavar="PATH")
    parser.add_argument("--markdown", type=Path, metavar="PATH")
    args = parser.parse_args(argv)
    try:
        named = [RunInput(block, arm, Path(path)) for block, arm, path in args.run]
        runs, warnings = discover_runs(args.roots, args.arm or [run.arm for run in named])
        runs += named
        protected = [*args.roots, *(run.path for run in runs)]
        wanted = [
            (path, render)
            for path, render in ((args.json, render_json), (args.markdown, render_markdown))
            if path is not None
        ]
        with ExitStack() as stack:
            pins = [stack.enter_context(_pin_output(path, protected)) for path, _ in wanted]
            if len({(_identity(os.fstat(fd)), name) for fd, name in pins}) != len(pins):
                raise AnalysisInputError("--json and --markdown name the same file")
            report = analyze(runs, arms=args.arm, target=args.target, warnings=warnings)
            _publish(
                [
                    (fd, name, render(report))
                    for (fd, name), (_, render) in zip(pins, wanted, strict=True)
                ]
            )
    except AnalysisInputError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot write the report ({type(exc).__name__})")
    if not wanted:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
