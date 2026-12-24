#!/usr/bin/env python3
"""Compare the three arms of finished solo-vs-swarm fleet runs. Read-only.

    uv run python -B scripts/analyze_ab_run.py RUNS/solo-vs-swarm-* --json ab.json

Each ROOT holds one directory per arm: ``ROOT/ARM`` or ``ROOT/ARM/REPLICATE``. Arms pair by
root and replicate name. For any other layout name every run: ``--run BLOCK ARM PATH``.
Without an output option the Markdown report goes to stdout. Output files must be new and
outside the run directories. Exit status is 0 for any completed report, including one
without a conclusion, and 2 when the inputs cannot be compared.

Records are cross-checked, not authenticated: a forgery that changes every record of a run
consistently is not detected. swarmlab.rsi.coord_diagnostics lists what is and is not checked.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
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


def _check_output(path: Path, protected: Sequence[Path]) -> None:
    target = path.resolve()
    if any(target.is_relative_to(root.resolve()) for root in protected):
        raise AnalysisInputError("output must be outside the run directories")
    if path.is_symlink() or path.exists():
        raise AnalysisInputError("output file already exists")
    if not target.parent.is_dir():
        raise AnalysisInputError("output directory does not exist")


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
        runs, warnings = discover_runs(args.roots)
        runs += [RunInput(block, arm, Path(path)) for block, arm, path in args.run]
        outputs = [path for path in (args.json, args.markdown) if path is not None]
        for path in outputs:
            _check_output(path, [*args.roots, *(run.path for run in runs)])
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise AnalysisInputError("--json and --markdown name the same file")
        report = analyze(runs, arms=args.arm, target=args.target, warnings=warnings)
        for path, text in (
            (args.json, render_json(report)),
            (args.markdown, render_markdown(report)),
        ):
            if path is not None:
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(text)
    except AnalysisInputError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot write the report ({type(exc).__name__})")
    if not outputs:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
