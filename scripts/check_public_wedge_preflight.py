"""Check a public release offline; publish one new report directory."""

import argparse
import sys
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.mcp.wedge_preflight import preflight, publish


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = Parser(prog="check_public_wedge_preflight", description=__doc__, allow_abbrev=False)
    parser.add_argument("release", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for preflight.md and preflight.json",
    )
    for role in ("board", "witness", "policy"):
        parser.add_argument(
            f"--{role}-pubkey", help="Independently pinned Ed25519 public key, lowercase hex"
        )
    parser.add_argument(
        "--deny-hosts", type=Path, help="Extra denied hosts, one ASCII name per line"
    )
    args = parser.parse_args()
    try:
        report = preflight(
            args.release,
            witness_pubkey=args.witness_pubkey,
            board_pubkey=args.board_pubkey,
            policy_pubkey=args.policy_pubkey,
            deny_hosts=args.deny_hosts,
        )
        publish(args.output, report, release=args.release)
        print(report.verdict)
        return {"READY_FOR_WEDGE": 0, "REFUSED": 1, "INCOMPLETE": 2}[report.verdict]
    except (ValueError, OSError):
        sys.stderr.write("Preflight input or output error.\n")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
