"""Run the SwarmLab cluster dashboard: ``python -m swarmlab.dashboard``."""

from __future__ import annotations

import argparse
import sys

from swarmlab.dashboard.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DashboardServer,
    DataSource,
    DemoSource,
    ProxySource,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m swarmlab.dashboard",
        description="Serve the SwarmLab cluster visualization dashboard.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--coordinator-url",
        metavar="URL",
        help="Cluster coordinator base URL to proxy /api/state and /api/events from.",
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Run the in-process 6-node FlashProve telemetry simulator.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default {DEFAULT_HOST}).")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default {DEFAULT_PORT})."
    )
    parser.add_argument(
        "--demo-interval",
        type=float,
        default=1.0,
        help="Simulator tick interval in seconds for --demo (default 1.0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source: DataSource
    if args.demo:
        if args.demo_interval <= 0:
            sys.stderr.write("error: --demo-interval must be positive\n")
            return 2
        source = DemoSource(interval_seconds=float(args.demo_interval))
    else:
        try:
            source = ProxySource(str(args.coordinator_url))
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
    server = DashboardServer(source, host=str(args.host), port=int(args.port))
    server.start()
    sys.stderr.write(f"swarmlab dashboard ({source.mode}) listening on {server.url}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
