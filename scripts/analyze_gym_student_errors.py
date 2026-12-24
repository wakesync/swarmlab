"""Compare arms in an eval_gym_student.py predictions file without exporting task bodies."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.student_error_analysis import Refusal, analyze, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(2, "Invalid arguments: expected --manifest FILE --predictions FILE --out DIR.\n")


def main() -> int:
    parser = _Parser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    try:
        publish(analyze(args.manifest, args.predictions), args.out)
    except Refusal as exc:
        parser.exit(1, f"Student analysis refused: {exc}.\n")
    except FileExistsError:
        parser.exit(1, "Student analysis refused: output already exists.\n")
    except (OSError, ValueError):
        parser.exit(1, "Student analysis refused: cannot publish reports.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
