"""Compare two held-out Gym checkpoint projections offline."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr import checkpoint_eval_diff as diff
from swarmlab.rlvr.heldout_eval_packs import AccessError


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = _Parser(
        prog="diff_checkpoint_evals.py",
        allow_abbrev=False,
        description=diff.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            (
                *diff.LIMITS,
                *diff.METHOD,
                "Exit: 0 promote, 1 refused, 2 hold/incomplete, 4 CLI or I/O error.",
                r"""
Automation: promote only if this script exits 0 and its entire stdout is
PROMOTE_CHECKPOINT with at most one final newline. Otherwise do not promote.
Capture stdout directly and keep stderr separate.
Check the script's own exit status, never the pipeline's.
Use a fresh --out-dir each time. diff.json is for audit only, never a fallback.

A reused folder can contain an old promoting report even after a failed run.
--help and -h exit 0 without comparing checkpoints.
A pipeline like | tee without pipefail can hide the script's failure.
Using local or export with command substitution can mask the exit status.

The example exits 0 only for promotion.
Python example (pass the command and its arguments without --out-dir):
import subprocess
import sys
import tempfile

out = tempfile.mkdtemp() + "/report"
run = subprocess.run([*sys.argv[1:], "--out-dir", out], stdout=subprocess.PIPE)
promote = run.returncode == 0 and run.stdout in (
    b"PROMOTE_CHECKPOINT",
    b"PROMOTE_CHECKPOINT\n",
)
print("promote" if promote else "do not promote")
print("Audit folder, if written:", out, file=sys.stderr)
sys.exit(0 if promote else 1)""",
            )
        ),
    )
    parser.add_argument("--base-eval", type=Path, required=True)
    parser.add_argument("--candidate-eval", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Optional original heldout_manifest.json")
    parser.add_argument(
        "--trusted-eval-key",
        action="append",
        metavar="HEX",
        help="Pinned Ed25519 public key (64 hex, repeatable). Required to promote",
    )
    parser.add_argument(
        "--min-net-gain",
        type=int,
        default=0,
        help="Net passed samples per split (0..384, default 0)",
    )
    parser.add_argument(
        "--max-split-regressions",
        type=int,
        help="Losing tasks per split (0..12, default off)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New directory under a trusted or sticky parent (Linux)",
    )
    args = parser.parse_args()
    try:
        report = diff.compare(
            args.base_eval,
            args.candidate_eval,
            manifest=args.manifest,
            min_net_gain=args.min_net_gain,
            max_split_regressions=args.max_split_regressions,
            trusted_eval_keys=args.trusted_eval_key,
        )
        diff.publish(report, args.out_dir)
    except diff.UnsafeParent:
        parser.exit(
            4, "Unsafe output parent. Use a private directory or a trusted sticky directory.\n"
        )
    except (OSError, ValueError, AccessError):
        parser.exit(4, "Invalid policy or input/output error.\n")
    print(report["verdict"])
    return {"PROMOTE_CHECKPOINT": 0, "REFUSED": 1, "HOLD": 2, "INCOMPLETE": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
