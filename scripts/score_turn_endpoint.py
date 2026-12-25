"""Score a file of turn-endpoint predictions offline, on public benchmark rows only."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters.turn_endpoint import (
    EXIT,
    FILE_CANNOT,
    FILE_PROVES,
    LIMITS,
    PROBE_CANNOT,
    PROBE_NOT_RUN,
    PROBE_PROVES,
    PROVENANCE,
    PUBLIC_SPLITS,
    REASONS,
    run,
    summary,
)


def _section(title: str, lines: tuple[str, ...]) -> str:
    return "\n".join([title, *(f"  - {line}" for line in lines), ""])


WARNINGS = tuple(
    f"{code}: {text.format(count='N', distance='D')}"
    for code, (effect, text) in REASONS.items()
    if effect == "WARNING"
)
EPILOG = "\n".join(
    [
        "Input: JSONL, or one JSON array. Both formats are new; no tool in this repository writes them.",
        "  dataset      example_id, split (train|validation|test), label (1 = turn ended, 0 = not),",
        "               feature_digest_sha256, optional language and duration_ms",
        "  predictions  example_id, score in [0, 1], one for each row of the evaluated split",
        "",
        f"Every report carries the fixed provenance label {PROVENANCE}. The origin of the data is not checked.",
        "",
        _section("Input limits:", LIMITS),
        "Output: a new 0700 directory with score.json and SCORE.md. Nothing is overwritten.",
        "Standard output: the verdict on the first line, then one line per warning.",
        "Exit codes: 0 SCORED, 1 REFUSED, 2 INCOMPLETE, 4 bad arguments or unusable output path.",
        "Warnings do not change the verdict or the exit code.",
        "",
        _section("Warnings:", WARNINGS),
        _section("What a SCORED file proves:", FILE_PROVES),
        _section("What no prediction file can prove:", FILE_CANNOT),
        "Predictor probe (Python only, not part of this command):",
        f"  {PROBE_NOT_RUN}",
        _section("  It would show:", PROBE_PROVES),
        _section("  Its limits:", PROBE_CANNOT),
        "Self-test: every run first checks that the scorer rejects its built-in hostile predictors.",
        "  It uses 40 synthetic rows and is evidence about this scorer, not about your predictions.",
    ]
)


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = Parser(
        prog="score_turn_endpoint",
        description=__doc__,
        epilog=EPILOG,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset", type=Path, help="labeled rows")
    parser.add_argument("predictions", type=Path, help="predictions to judge")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="new directory for both reports; its parent must exist (Linux)",
    )
    parser.add_argument("--split", choices=PUBLIC_SPLITS, default="test", help="default: test")
    args = parser.parse_args()
    try:
        report = run(args.dataset, args.predictions, args.out_dir, split=args.split)
    except (OSError, ValueError):
        sys.stderr.write("Could not publish: the output exists or its path is unusable.\n")
        return 4
    sys.stdout.write(summary(report))
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
