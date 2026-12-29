"""Opt-in loopback transport for the reference ledger, not a public listener.

Supply separate trusted enrollment and node-channel authentication adapters.
The latter returns a verified peer SPKI digest, never a caller-selected aud.
The local integration harness substitutes test identities for external mTLS.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from typing import Any

from swarmlab.contracts.ticket import fields, integer, pairs, reject, require
from swarmlab.core import ticket_issuer_outbox as protocol

from .service_guard import BoundedThreadingHTTPServer
from .ticket_issuer import ChangedSpec, Obj, TicketIssuer

Auth = Callable[[BaseHTTPRequestHandler], str | None]


def server(load: Callable[[], TicketIssuer], agent: Auth, node: Auth, port: int = 0):
    issuer = load() if os.getenv("SWARMLAB_GRANTS_ENABLED") == "true" else None

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def body(self) -> Obj:
            lengths = self.headers.get_all("Content-Length", [])
            require(len(lengths) == 1 and "Transfer-Encoding" not in self.headers)
            size = integer(lengths[0])
            require(0 < size <= 140000)
            raw = self.rfile.read(size)
            require(len(raw) == size and raw.isascii() and b"\\" not in raw)
            data = json.loads(
                raw.decode("ascii"),
                object_pairs_hook=pairs,
                parse_float=reject,
                parse_constant=reject,
                parse_int=integer,
            )
            require(type(data) is dict)
            return data

        def route(self) -> tuple[int, Obj]:
            if issuer is None:
                return 404, {}
            if self.command == "POST" and self.path == "/swarmlab/grants":
                owner = agent(self)
                owner = protocol.exclusive_identity(owner, node(self) if owner else None)
                if not owner:
                    raise PermissionError
                keys = self.headers.get_all("Idempotency-Key", [])
                require(len(keys) == 1)
                body = self.body()
                try:
                    return 200, dict(ticket=issuer.issue(owner, keys[0], body))
                except ChangedSpec:
                    return 409, {}
                except ValueError:
                    return 403, {}
            spki = node(self)
            spki = protocol.exclusive_identity(spki, agent(self) if spki else None)
            if not spki:
                raise PermissionError
            aud = issuer.channel(spki)
            if self.command == "GET":
                if self.path == "/swarmlab/node/hw":
                    return 200, issuer.hw(aud)
                match = re.fullmatch("/swarmlab/tickets/([0-9a-f]{64})/decision", self.path)
                if match:
                    return 200, issuer.decision(aud, match[1])
            elif self.path in (
                "/swarmlab/node/evidence",
                "/swarmlab/node/poll",
                "/swarmlab/node/query-response",
            ):
                b = self.body()
                query = self.path.endswith("/query-response")
                fields(b, "anchor head objects" + (" answers" if query else ""))
                if query:
                    require(type(b["answers"]) is list)
                if self.path.endswith("/poll"):
                    require(b["objects"] == [])
                reply = issuer.batch(aud, **b)
                return (409 if "error" in reply else 200), reply
            return 404, {}

        def do_GET(self):
            try:
                code, result = self.route()
            except PermissionError:
                code, result = 403, {}
            except KeyError:
                code, result = 404, {}
            except (ValueError, TypeError, RecursionError):
                code, result = 400, {}
            except Exception:
                code, result = 503, {}
            raw = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        do_POST = do_GET

    return BoundedThreadingHTTPServer(("127.0.0.1", port), Handler, max_connections=48)
