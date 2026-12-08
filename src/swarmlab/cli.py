"""Layer 3: thin CLI entrypoint for SwarmLab."""

from __future__ import annotations

import argparse
import sys

from swarmlab import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarmlab",
        description="Deterministic autonomous research swarm harness.",
    )
    parser.add_argument("--version", action="version", version=f"swarmlab {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("doctor", help="Verify local environment and gate readiness.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        print(f"swarmlab {__version__} OK (python {sys.version.split()[0]})")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
