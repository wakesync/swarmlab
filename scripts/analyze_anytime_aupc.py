#!/usr/bin/env python3
"""Did arm X of a finished bake-off reach the target sooner or cheaper than arm Y? Read-only.

    uv run python -B scripts/analyze_anytime_aupc.py .runs/trial --x mixed --y control \\
        --target latency=90 --primary usd:cost_to_target --json out.json

Anytime refers to anytime performance-cost curves (AUPC), evaluated on a finished study. The
decision is a fixed-sample paired bootstrap plus a conservative bounded-difference test. It is not
anytime-valid: there is no sequential stopping rule and no confidence sequence.

Choose targets and the primary comparison before looking at results. Every other comparison is
exploratory. Without an output option the Markdown report goes to stdout. Output files must be new,
outside the study, and not reached through a symbolic link. If one cannot be written, neither is.
Exit status is 0 for any completed report, including one without a winner, and 2 when the arms must
not be compared, the request is invalid or a report cannot be written.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts import EvidenceLevel
from swarmlab.telemetry.anytime_aupc import (
    AXES,
    METRICS,
    Axis,
    ComparisonRefused,
    Metric,
    Plan,
    analyze,
    render_json,
    render_markdown,
)

FLOORS = {level.name.lower(): level for level in EvidenceLevel if level >= EvidenceLevel.LIMITED}
PRIMARIES: dict[str, tuple[Axis, Metric]] = {
    f"{axis}:{metric}": (axis, metric) for axis in AXES for metric in METRICS
}
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
# Ancestors need only be searchable, not readable, where the system can express that.
_ANCESTOR = _DIRECTORY | getattr(os, "O_PATH", 0)
_NEW_FILE = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def _targets(values: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in values:
        name, separator, number = item.partition("=")
        if not separator or name in out:
            raise ComparisonRefused("give each target once, as PROBLEM=SCORE")
        try:
            out[name] = float(number)
        except ValueError:
            raise ComparisonRefused("a target score is not a number") from None
    return out


def _open_parent(path: Path) -> int:
    """Open the directory of ``path`` one step at a time, so that no step can be a link.

    That also makes ``..`` safe: it always leads to the real parent of a real directory.
    """
    parent = path.parent
    at = os.open(parent.anchor or ".", _ANCESTOR)
    try:
        for step in parent.parts[1:] if parent.anchor else parent.parts:
            below = os.open(step, _ANCESTOR, dir_fd=at)
            os.close(at)
            at = below
        return os.open(".", _DIRECTORY, dir_fd=at)
    finally:
        os.close(at)


def _entry(parent: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None


@contextmanager
def _output_parents(paths: Sequence[Path], root: Path) -> Generator[list[int]]:
    """Check the outputs, and keep their directories open until the reports are written."""
    parents: list[int] = []
    try:
        targets: set[tuple[int, int, str]] = set()
        for path in paths:
            try:
                parent = _open_parent(path)
            except OSError:
                raise ComparisonRefused(
                    "output directory is missing, unreadable or behind a symbolic link"
                ) from None
            parents.append(parent)
            if path.resolve().is_relative_to(root.resolve()):
                raise ComparisonRefused("output must be outside the study")
            if not path.name or _entry(parent, path.name) is not None:
                raise ComparisonRefused("output file already exists")
            info = os.fstat(parent)
            targets.add((info.st_dev, info.st_ino, path.name))
        if len(targets) != len(paths):
            raise ComparisonRefused("--json and --markdown name the same file")
        yield parents
    finally:
        for parent in parents:
            os.close(parent)


def _publish(outputs: Sequence[tuple[int, str, str]]) -> None:
    """Write every ``(directory, name, text)`` in full, or none. Never replaces a file."""
    staged = [
        (parent, name, f".anytime-aupc-{secrets.token_hex(16)}.tmp") for parent, name, _ in outputs
    ]
    try:
        for (parent, _, temporary), (_, _, text) in zip(staged, outputs, strict=True):
            fd = os.open(temporary, _NEW_FILE, 0o644, dir_fd=parent)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        for parent, name, temporary in staged:
            # Unlike a rename, this fails if the name was taken in the meantime.
            os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        for parent, _, _ in staged:
            os.fsync(parent)
    except BaseException:
        for parent, name, temporary in staged:
            with suppress(OSError):
                ours, found = _entry(parent, temporary), _entry(parent, name)
                # Someone else's file under that name is not ours to remove.
                if ours and found and os.path.samestat(ours, found):
                    os.unlink(name, dir_fd=parent)
        raise
    finally:
        for parent, _, temporary in staged:
            with suppress(OSError):
                os.unlink(temporary, dir_fd=parent)
                os.fsync(parent)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path, help="bake-off study root")
    parser.add_argument("--x", required=True, metavar="ARM")
    parser.add_argument("--y", required=True, metavar="ARM")
    parser.add_argument(
        "--target", required=True, action="append", metavar="PROBLEM=SCORE", help="one per problem"
    )
    parser.add_argument("--primary", required=True, choices=sorted(PRIMARIES))
    parser.add_argument("--evidence-floor", choices=sorted(FLOORS), default="limited")
    parser.add_argument("--min-replicates", type=int, default=1)
    parser.add_argument(
        "--trusted-key", action="append", default=[], metavar="HEX", help="Witness public key"
    )
    parser.add_argument("--require-signed", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--json", type=Path, metavar="PATH")
    parser.add_argument("--markdown", type=Path, metavar="PATH")
    args = parser.parse_args(argv)
    axis, metric = PRIMARIES[args.primary]
    try:
        wanted = ((args.json, render_json), (args.markdown, render_markdown))
        outputs = [(path, render) for path, render in wanted if path is not None]
        with _output_parents([path for path, _ in outputs], args.root) as parents:
            plan = Plan(
                arm_x=args.x,
                arm_y=args.y,
                targets=_targets(args.target),
                primary_axis=axis,
                primary_metric=metric,
                evidence_floor=FLOORS[args.evidence_floor],
                min_replicates=args.min_replicates,
                trusted_keys=tuple(args.trusted_key),
                require_signed=args.require_signed,
                seed=args.seed,
            )
            report = analyze(args.root, plan)
            _publish(
                [
                    (parent, path.name, render(report))
                    for parent, (path, render) in zip(parents, outputs, strict=True)
                ]
            )
    except ComparisonRefused as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot write the report ({type(exc).__name__})")
    if not outputs:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
