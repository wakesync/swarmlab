"""Start the node-local inference gateway without passing secrets on argv."""

from __future__ import annotations

import argparse
import ipaddress
import os
import selectors
import shlex
import signal
import socket
import stat
import sys
import threading
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from types import FrameType
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.inference_gateway import InferenceGatewayServer

ENV_FILE = Path("/etc/swarmlab/inference-gateway.env")
MIN_SLOT_TOKEN_LEN = 24


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _read_env_file(path: Path) -> str | None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("environment path must be a regular file")
        mode = stat.S_IMODE(st.st_mode)
        if mode not in (0o600, 0o640):
            raise ValueError("environment file permissions must be 0600 or 0640")
        euid = os.geteuid()
        allowed_uids = {0} if euid == 0 else {0, euid}
        if st.st_uid not in allowed_uids:
            raise ValueError("environment file owner not permitted")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def load_gateway(path: Path, environ: Mapping[str, str]) -> InferenceGatewayServer:
    settings: dict[str, str] = {}
    raw_file = _read_env_file(path)
    if raw_file is not None:
        for line in raw_file.splitlines():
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
        origin.scheme not in ("http", "https")
        or not origin.hostname
        or origin.username is not None
        or origin.password is not None
        or origin.query
        or origin.fragment
    ):
        raise ValueError("upstream URL must be credential-free http or https")
    if origin.scheme != "https" and not _is_loopback_host(origin.hostname):
        raise ValueError("non-loopback upstream URL must use https")
    tokens = TypeAdapter(dict[str, str]).validate_json(
        settings.get("SWARMLAB_SLOT_TOKENS_JSON", "{}"), strict=True
    )
    for slot_tok in tokens.values():
        if len(slot_tok) < MIN_SLOT_TOKEN_LEN:
            raise ValueError(f"slot token must be at least {MIN_SLOT_TOKEN_LEN} characters")
        if slot_tok == key or key in slot_tok or slot_tok in key:
            raise ValueError("upstream key cannot match or overlap a guest token")
    config = InferenceGatewayConfig(
        run_id=(settings.get("SWARMLAB_RUN_ID") or "").strip() or None,
        bind_host=host,
        bind_port=int(settings.get("SWARMLAB_GATEWAY_PORT", "18900")),
        upstream_base_url=url,
        slot_tokens=tokens,
    )
    return InferenceGatewayServer(config, upstream_api_key=key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--announce-ready", action="store_true", help="Print READY after startup")
    parser.add_argument(
        "--announce-port",
        action="store_true",
        help="Print 'PORT <n>' with the bound port once listening (before READY)",
    )
    args = parser.parse_args()
    if threading.current_thread() is not threading.main_thread():
        # signal.signal() and set_wakeup_fd() only work on the main thread. Say so
        # instead of letting the ValueError look like a configuration failure.
        sys.stderr.write(
            "Gateway CLI must run on the main thread to install SIGTERM/SIGINT handlers.\n"
        )
        return 2
    stopping = False

    def on_stop(_sig: int, _frame: FrameType | None) -> None:
        # Event.set() could re-enter the non-reentrant lock held by Event.wait().
        nonlocal stopping
        stopping = True

    with ExitStack() as stack:
        # Signal plumbing is installed outside the masked startup block below so
        # its errors are never reported as bind or credential failures.
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, on_stop)
            stack.callback(signal.signal, sig, previous)

        # A socket pair also works with socket-only selectors. The wakeup byte
        # covers signals between checking stopping and entering select().
        reader, writer = socket.socketpair()
        stack.callback(reader.close)
        stack.callback(writer.close)
        reader.setblocking(False)
        writer.setblocking(False)
        selector = stack.enter_context(selectors.DefaultSelector())
        selector.register(reader, selectors.EVENT_READ)
        old_fd = signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
        stack.callback(signal.set_wakeup_fd, old_fd)

        try:
            with load_gateway(args.env_file, os.environ) as gateway:
                if not stopping:
                    announce = ""
                    if args.announce_port:
                        announce += f"PORT {gateway.server_port}\n"
                    if args.announce_ready:
                        announce += "READY\n"
                    if announce:
                        sys.stdout.write(announce)
                        sys.stdout.flush()
                # Leave shutdown to the context manager, outside the signal handler.
                while not stopping:
                    try:
                        if selector.select():
                            reader.recv(4096)  # Drain unrelated handled signals too.
                    except (InterruptedError, BlockingIOError):
                        continue
        except (KeyError, ValueError, OSError):
            # Pydantic validation messages may include the raw input. Never log them.
            sys.stderr.write(
                "Gateway startup failed. Check bind address, credentials, slot tokens and upstream settings. Local USD limits are not supported.\n"
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
