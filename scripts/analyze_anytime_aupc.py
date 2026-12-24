#!/usr/bin/env python3
"""Did arm X of a finished bake-off reach the target sooner or cheaper than arm Y? Read-only.

    uv run python -B scripts/analyze_anytime_aupc.py .runs/trial --x mixed --y control \\
        --target latency=90 --primary usd:cost_to_target --json out.json

Choose targets and the primary comparison before looking at results. Every other comparison is
exploratory. Without an output option the Markdown report goes to stdout. Output files must be new
and outside the study. Exit status is 0 for any completed report, including one without a winner,
and 2 when the arms must not be compared or the request is invalid.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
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


def _check_outputs(paths: Sequence[Path], root: Path) -> None:
    if len({path.resolve() for path in paths}) != len(paths):
        raise ComparisonRefused("--json and --markdown name the same file")
    for path in paths:
        if path.resolve().is_relative_to(root.resolve()):
            raise ComparisonRefused("output must be outside the study")
        if path.is_symlink() or path.exists():
            raise ComparisonRefused("output file already exists")
        if not path.resolve().parent.is_dir():
            raise ComparisonRefused("output directory does not exist")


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
        outputs = [path for path in (args.json, args.markdown) if path is not None]
        _check_outputs(outputs, args.root)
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
        for path, text in (
            (args.json, render_json(report)),
            (args.markdown, render_markdown(report)),
        ):
            if path is not None:
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(text)
    except ComparisonRefused as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot write the report ({type(exc).__name__})")
    if not outputs:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
