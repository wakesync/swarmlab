"""Build or verify the held-out Gym evaluation splits. Offline, runs no task code.

  build --out DIR      write a new bundle; DIR must not exist
  verify --bundle DIR  check a bundle against the packs in this repository

The bundle format is described in swarmlab.rlvr.heldout_eval_packs.

Exit codes:
  0  bundle written or verified
  1  refused: a rule is broken, a pack drifted or the output already exists
  2  incomplete: the bundle or one of its files is missing
  4  invalid arguments or a filesystem error
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.heldout_eval_packs import (
    AccessError,
    RefusedError,
    build_heldout_bundle,
    verify_heldout_bundle,
)

EXIT_CODES = {"VERIFIED": 0, "REFUSED": 1, "INCOMPLETE": 2}
EXIT_ERROR = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse messages quote the arguments, which may hold control characters.
        self.exit(EXIT_ERROR, "Invalid arguments. Run with --help for usage.\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Write a new bundle", allow_abbrev=False)
    build.add_argument("--out", type=Path, required=True, help="New output directory")
    verify = commands.add_parser("verify", help="Check a bundle", allow_abbrev=False)
    verify.add_argument("--bundle", type=Path, required=True, help="Bundle directory")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "build":
            manifest = build_heldout_bundle(args.out)
            packs = {pack: len(entry["held_out"]) for pack, entry in manifest["packs"].items()}
            result = dict(
                status="BUILT",
                manifest_sha256=manifest["sha256"],
                rows={name: entry["rows"] for name, entry in manifest["splits"].items()},
                held_out_tasks=packs,
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        found = verify_heldout_bundle(args.bundle)
    except RefusedError as exc:
        print(f"Refused: {exc}.", file=sys.stderr)
        return EXIT_CODES["REFUSED"]
    except AccessError as exc:
        print(f"Error: {exc}.", file=sys.stderr)
        return EXIT_ERROR
    print(
        json.dumps(
            dict(
                status=found.verdict,
                reason=found.reason,
                manifest_sha256=found.manifest_sha256,
                rows=found.rows,
            ),
            sort_keys=True,
        )
    )
    return EXIT_CODES[found.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
