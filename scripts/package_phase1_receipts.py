"""Package a Phase 1 solo, parallel and swarm benchmark into an external-safe bundle.

Writes summary.json, SUMMARY.md, curves.svg and bundle_manifest.json to a new directory.
The input layout is described in swarmlab.telemetry.phase1_packager.

Exit codes:
  0  bundle written, all arms complete and verified, whatever the result
  1  refused with nothing written, or written with a discrepancy or unverified provenance
  2  bundle written, but at least one arm is incomplete
  4  invalid arguments, unusable input, or output not written
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.harness._secret_guard import detect_credential
from swarmlab.telemetry.phase1_packager import EXIT_INPUT, PackagerError, package_experiment


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse messages quote the arguments, which may hold paths.
        self.exit(EXIT_INPUT, "Invalid arguments. Run with --help for usage.\n")


def main() -> int:
    parser = _Parser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--experiment", type=Path, required=True, help="Benchmark directory")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="64HEX",
        help="Trusted Witness Ed25519 key (repeatable). Without one, nothing counts as verified.",
    )
    args = parser.parse_args()
    try:
        summary = package_experiment(
            args.experiment, args.out, detect=detect_credential, witness_pubkeys=args.witness_pubkey
        )
    except PackagerError as exc:
        print(f"Not packaged: {exc}.", file=sys.stderr)
        return exc.exit_code
    print(json.dumps({"verdict": summary.verdict, "discrepancies": len(summary.discrepancies)}))
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
