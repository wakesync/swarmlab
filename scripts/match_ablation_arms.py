"""Select ablation arms with equal family counts, equal rows and matched token totals.

    python3 -B scripts/match_ablation_arms.py SOURCE --events EVENTS.jsonl --out NEW_DIR

SOURCE holds openfrontier, unverified, sft_train, held_out_repo and held_out_harness JSONL,
already enriched. NEW_DIR must not exist. It receives the three arm files and
match_report.json. When no match is found, nothing is written, the report goes to stderr
and the exit code is 3. Unusable input exits with code 2.

run_distill_ablation.py build-ablation requires equal token totals, so pass --tolerance 0
when the output is meant for it. Copy the two held-out files into NEW_DIR before building.
"""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.arm_matcher import DEFAULT_TOLERANCE, InfeasibleMatchError, match_files


def _tolerance(value: str) -> Fraction:
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("invalid tolerance") from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--events", required=True, type=Path, help="Independently trusted router JSONL"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--tolerance",
        type=_tolerance,
        default=DEFAULT_TOLERANCE,
        help="Largest allowed (max - min) / max over the arm token totals (default 0.02)",
    )
    parser.add_argument(
        "--rows-per-family",
        type=int,
        help="Exact rows per family in every arm (default: the most the scarcest arms allow)",
    )
    parser.add_argument(
        "--drop-families",
        action="store_true",
        help="Leave out families that cannot serve all arms instead of refusing to match",
    )
    parser.add_argument(
        "--allow-convergent-answers",
        action="store_true",
        help="Let two arms give the same answer if their reasoning is separate, as build-ablation does",
    )
    args = parser.parse_args()
    try:
        report = match_files(
            args.source,
            args.events,
            args.out,
            tolerance=args.tolerance,
            rows_per_family=args.rows_per_family,
            drop_families=args.drop_families,
            allow_convergent=args.allow_convergent_answers,
        )
    except InfeasibleMatchError as exc:
        print(json.dumps(exc.report, sort_keys=True), file=sys.stderr)
        raise SystemExit(3) from exc
    except OSError as exc:
        # The full message holds the caller's paths.
        parser.error(f"cannot write the output: {exc.strerror}")
    except (ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
