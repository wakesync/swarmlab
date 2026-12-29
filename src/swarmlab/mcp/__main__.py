"""``python -m swarmlab.mcp``: run the server, or check a saved receipt."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from swarmlab.mcp.receipts import MAX_RECEIPT_BYTES, load_receipt, verify_receipt
from swarmlab.mcp.server import McpHttpServer, serve_stdio
from swarmlab.mcp.service import BountyService
from swarmlab.mcp.witness import SAMPLE_BOUNTIES, sample_witness

TOKEN_ENV = "SWARMLAB_MCP_HTTP_TOKEN"


def _public_key(text: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise argparse.ArgumentTypeError("expected 64 lowercase hex characters")
    return text


def _default_state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    return (Path(base) if base else Path.home() / ".local" / "state") / "swarmlab-mcp"


def _verify_file(path: Path, public_key: str) -> int:
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_RECEIPT_BYTES + 1)
        valid = len(raw) <= MAX_RECEIPT_BYTES and verify_receipt(
            load_receipt(raw.decode("utf-8")), public_key
        )
    except (OSError, ValueError, RecursionError):
        valid = False
    sys.stdout.write(("valid" if valid else "INVALID") + "\n")
    return 0 if valid else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarmlab.mcp", description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument(
        "--attested-runner-key",
        action="append",
        default=[],
        type=_public_key,
        help="runner public key trusted for the attested_evals track (repeatable)",
    )
    parser.add_argument("--verify-receipt", type=Path, metavar="FILE")
    parser.add_argument("--public-key", type=_public_key, help="pinned key for --verify-receipt")
    args = parser.parse_args(argv)
    if args.verify_receipt is not None:
        if args.public_key is None:
            parser.error("--verify-receipt needs --public-key")
        return _verify_file(args.verify_receipt, args.public_key)

    service = BountyService(
        args.state_dir or _default_state_dir(),
        SAMPLE_BOUNTIES,
        sample_witness(),
        principal=os.environ.get("SWARMLAB_MCP_CONTRIBUTOR", "operator"),
        attested_runner_keys=args.attested_runner_key,
    )
    service.recover()
    sys.stderr.write(f"swarmlab-mcp: receipt public key {service.public_key_hex}\n")
    if args.transport == "stdio":
        serve_stdio(service, sys.stdin.buffer, sys.stdout.buffer)
        return 0
    try:
        server = McpHttpServer(
            (args.host, args.port),
            service,
            os.environ.get(TOKEN_ENV) or None,
            contributor_id=service.principal or "operator",
        )
    except ValueError as exc:
        parser.error(f"{exc} (set {TOKEN_ENV})")
    with server:
        sys.stderr.write(f"swarmlab-mcp: http on {args.host}:{server.server_address[1]}/mcp\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
