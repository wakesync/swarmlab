"""Start the node-local inference gateway without passing secrets on argv."""

from __future__ import annotations

import argparse
import ipaddress
import os
import shlex
import signal
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from types import FrameType
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.inference_gateway import InferenceGatewayServer

ENV_FILE = Path("/etc/swarmlab/inference-gateway.env")


def load_gateway(path: Path, environ: Mapping[str, str]) -> InferenceGatewayServer:
    settings: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, raw = line.removeprefix("export ").partition("=")
            if not separator or not key.isidentifier():
                raise ValueError("invalid environment assignment")
            parts = shlex.split(raw, comments=True)
            if len(parts) > 1:
                raise ValueError("quote whitespace in environment file")
            settings[key] = parts[0] if parts else ""
    settings.update(environ)
    host = settings.get("SWARMLAB_GATEWAY_HOST", "127.0.0.1")
    if not ipaddress.IPv4Address(host).is_loopback:
        raise ValueError("gateway must bind to IPv4 loopback")
    if settings.get("SWARMLAB_MAX_BUDGET_USD"):
        # The gateway accounts tokens per slot, not dollars. A token budget is not
        # a monetary cap without trusted, model-specific upstream pricing.
        raise ValueError("USD budgets require upstream billing enforcement")
    key = settings.get("SWARMLAB_POOL_API_KEY") or settings.get("SWARMLAB_UPSTREAM_API_KEY")
    if not key or not key.strip():
        raise ValueError("upstream credential is missing")
    key = key.strip()
    url = settings["SWARMLAB_UPSTREAM_URL"]
    origin = urlsplit(url)
    if (
        not origin.hostname
        or origin.username is not None
        or origin.password is not None
        or origin.query
        or origin.fragment
    ):
        raise ValueError("upstream URL must be credential-free")
    tokens = TypeAdapter(dict[str, str]).validate_json(
        settings.get("SWARMLAB_SLOT_TOKENS_JSON", "{}"), strict=True
    )
    if key in tokens.values():
        raise ValueError("upstream key cannot be a guest token")
    config = InferenceGatewayConfig(
        bind_host=host,
        bind_port=int(settings.get("SWARMLAB_GATEWAY_PORT", "18900")),
        upstream_base_url=url,
        slot_tokens=tokens,
    )
    return InferenceGatewayServer(config, upstream_api_key=key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    args = parser.parse_args()
    stop = threading.Event()

    def on_stop(_sig: int, _frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    try:
        with load_gateway(args.env_file, os.environ):
            stop.wait()
    except (KeyError, ValueError, OSError):
        # Pydantic validation messages may include the raw input. Never log them.
        sys.stderr.write(
            "Gateway startup failed. Check bind address, credentials, slot tokens and upstream settings. Local USD limits are not supported.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
