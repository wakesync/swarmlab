"""MCP JSON-RPC 2.0 dispatch, plus the stdio and HTTP transports."""

from __future__ import annotations

import hmac
import io
import ipaddress
import json
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Buffer, Callable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import BinaryIO, cast

from pydantic import TypeAdapter, ValidationError

from swarmlab.mcp.models import (
    ClaimLeaseArgs,
    CommitPatchArgs,
    ContributorId,
    GetReceiptArgs,
    LeaderboardArgs,
    ListBountiesArgs,
    McpError,
    SubmitPatchArgs,
    ToolArgs,
)
from swarmlab.mcp.receipts import no_duplicates
from swarmlab.mcp.service import BountyService

PROTOCOL_VERSIONS = ("2025-06-18", "2024-11-05")
SERVER_INFO = {"name": "swarmlab-mcp-prototype", "version": "0.1.0"}
INSTRUCTIONS = (
    "Work on SwarmLab bounties by submitting unified diffs. Order: swarmlab_list_bounties, "
    "swarmlab_claim_lease, swarmlab_commit_patch, swarmlab_submit_patch, swarmlab_get_receipt. "
    "Never put credentials in a patch."
)
# A patch at the size limit can grow about sixfold when JSON-escaped.
MAX_MESSAGE_BYTES = 2 * 1024 * 1024
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND = -32700, -32600, -32601
INVALID_PARAMS, INTERNAL_ERROR, NOT_INITIALIZED = -32602, -32603, -32002

type Reply = dict[str, object]
type Connection = socket.socket | tuple[bytes, socket.socket]


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error(request_id: object, code: int, message: str) -> Reply:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


@dataclass(frozen=True)
class Tool:
    description: str
    args: type[ToolArgs]
    run: Callable[[ToolArgs], dict[str, object]]
    read_only: bool


def _tool[A: ToolArgs](
    description: str, args: type[A], run: Callable[[A], dict[str, object]], read_only: bool = False
) -> Tool:
    return Tool(description, args, lambda value: run(cast(A, value)), read_only)


def build_tools(service: BountyService) -> dict[str, Tool]:
    return {
        "swarmlab_list_bounties": _tool(
            "List open bounties with their metric, baseline, current best, paths and scoring.",
            ListBountiesArgs,
            service.list_bounties,
            read_only=True,
        ),
        "swarmlab_claim_lease": _tool(
            "Claim a time-limited lease on one bounty. Returns the base files and commit rules.",
            ClaimLeaseArgs,
            service.claim_lease,
        ),
        "swarmlab_commit_patch": _tool(
            "Record the SHA-256 commitment to a patch before revealing it.",
            CommitPatchArgs,
            service.commit_patch,
        ),
        "swarmlab_submit_patch": _tool(
            "Reveal the committed unified diff and nonce. The patch is screened, then verified.",
            SubmitPatchArgs,
            service.submit_patch,
        ),
        "swarmlab_get_receipt": _tool(
            "Get status and the signed receipt by submission_id or by receipt_id (exactly one).",
            GetReceiptArgs,
            service.get_receipt,
            read_only=True,
        ),
        "swarmlab_leaderboard": _tool(
            "Read one track: open_arena ranks contributors, attested_evals ranks models.",
            LeaderboardArgs,
            service.leaderboard,
            read_only=True,
        ),
    }


def _describe(exc: ValidationError) -> str:
    """Name the bad fields without echoing their values."""
    parts: list[str] = []
    for item in exc.errors(include_url=False, include_context=False, include_input=False)[:5]:
        where = ".".join(str(part)[:64] for part in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg']}")
    return "invalid arguments: " + "; ".join(parts)


def _no_constants(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


class McpSession:
    """One client conversation. HTTP is stateless and so skips the initialize check."""

    def __init__(
        self,
        service: BountyService,
        *,
        require_initialize: bool = True,
        http_identity: str | None = None,
    ) -> None:
        self._tools = build_tools(service)
        self._identity = http_identity
        self._service = service
        self._ready = not require_initialize

    def handle(self, raw: bytes, *, identity: str | None = None) -> Reply | None:
        """Handle one message. Returns None when no reply is due."""
        try:
            message: object = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=no_duplicates,
                parse_constant=_no_constants,
            )
        except (ValueError, RecursionError):
            return _error(None, PARSE_ERROR, "invalid JSON")
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "expected one JSON-RPC object")
        request = cast(dict[str, object], message)
        request_id = request.get("id")
        id_ok = isinstance(request_id, (str, int)) and not isinstance(request_id, bool)
        method = request.get("method")
        if (
            request.get("jsonrpc") != "2.0"
            or not isinstance(method, str)
            or ("id" in request and not id_ok)
        ):
            return _error(request_id if id_ok else None, INVALID_REQUEST, "invalid request")
        if "id" not in request:
            return None
        params = request.get("params", {})
        try:
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            effective = self._identity if identity is None else identity
            result = self._dispatch(method, cast(dict[str, object], params), effective)
        except RpcError as exc:
            return _error(request_id, exc.code, exc.message)
        except Exception as exc:
            sys.stderr.write(f"swarmlab-mcp: internal error: {type(exc).__name__}\n")
            return _error(request_id, INTERNAL_ERROR, "internal error")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(
        self, method: str, params: dict[str, object], identity: str | None
    ) -> dict[str, object]:
        if method == "ping":
            return {}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            if not isinstance(wanted, str):
                raise RpcError(INVALID_PARAMS, "protocolVersion must be a string")
            self._ready = True
            return {
                "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": INSTRUCTIONS,
            }
        if method not in ("tools/list", "tools/call"):
            raise RpcError(METHOD_NOT_FOUND, "method not found")
        if not self._ready:
            raise RpcError(NOT_INITIALIZED, "send initialize first")
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": name,
                        "description": tool.description,
                        "inputSchema": tool.args.model_json_schema(),
                        "annotations": {"readOnlyHint": tool.read_only},
                    }
                    for name, tool in self._tools.items()
                ]
            }
        return self._call(params, identity)

    def _call(self, params: dict[str, object], identity: str | None) -> dict[str, object]:
        name = params.get("name")
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise RpcError(INVALID_PARAMS, "unknown tool")
        try:
            args = tool.args.model_validate(params.get("arguments", {}))
        except ValidationError as exc:
            raise RpcError(INVALID_PARAMS, _describe(exc)) from exc
        failed = False
        try:
            if (
                identity is not None
                and isinstance(args, (ClaimLeaseArgs, CommitPatchArgs, SubmitPatchArgs))
                and args.contributor_id != identity
            ):
                raise McpError("unauthorized", "contributor not registered for this bearer")
            if identity is not None and isinstance(args, SubmitPatchArgs):
                payload = self._service.submit_patch(args, background=True)
            else:
                payload = tool.run(args)
        except McpError as exc:
            failed = True
            payload = {"error": {"code": exc.code, "message": exc.message}}
        return {
            "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
            "structuredContent": payload,
            "isError": failed,
        }


def encode(reply: Reply) -> bytes:
    return json.dumps(reply, separators=(",", ":"), allow_nan=False).encode("ascii")


def serve_stdio(service: BountyService, reader: BinaryIO, writer: BinaryIO) -> None:
    """Newline-delimited JSON-RPC until end of input. Only replies go to ``writer``."""
    session = McpSession(service)
    while line := reader.readline(MAX_MESSAGE_BYTES + 1):
        if len(line) > MAX_MESSAGE_BYTES:
            while line and not line.endswith(b"\n"):
                line = reader.readline(MAX_MESSAGE_BYTES)
            reply: Reply | None = _error(None, INVALID_REQUEST, "message too large")
        elif not line.strip():
            continue
        else:
            reply = session.handle(line)
        if reply is not None:
            writer.write(encode(reply) + b"\n")
            writer.flush()


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class McpHttpServer(ThreadingHTTPServer):
    """``POST /mcp`` bridge. A non-loopback bind requires a bearer token."""

    daemon_threads = True
    max_connections = 32

    def __init__(
        self,
        address: tuple[str, int],
        service: BountyService,
        token: str | None,
        *,
        contributor_id: str = "operator",
        token_contributors: Mapping[str, str] | None = None,
        request_timeout_s: float = 15.0,
    ) -> None:
        self.request_timeout_s = request_timeout_s
        if token is not None and token_contributors is not None:
            raise ValueError("pass either token or token_contributors, not both")
        contributor_adapter: TypeAdapter[str] = TypeAdapter(ContributorId)
        token_map: dict[bytes, str] = {}
        if token is not None:
            if len(token) < 16:
                raise ValueError("the HTTP token must have at least 16 characters")
            token_map[f"Bearer {token}".encode()] = contributor_id
        elif token_contributors is not None:
            if not token_contributors:
                raise ValueError("token_contributors must not be empty")
            for tok, cid in token_contributors.items():
                if len(tok) < 16:
                    raise ValueError("the HTTP token must have at least 16 characters")
                contributor_adapter.validate_python(cid)
                token_map[f"Bearer {tok}".encode()] = cid
        if not token_map and not is_loopback(address[0]):
            raise ValueError("a non-loopback bind requires a bearer token")
        self.service = service
        self._token_map = token_map
        self.session = McpSession(
            service, require_initialize=False, http_identity=contributor_id if token else ""
        )
        self.token = token
        self._slots = threading.BoundedSemaphore(self.max_connections)
        super().__init__(address, _HttpHandler)

    def server_close(self) -> None:
        super().server_close()
        self.service.close()

    @property
    def requires_auth(self) -> bool:
        return bool(self._token_map)

    def authenticate_bearer(self, header_value: str) -> str | None:
        sent = header_value.encode("utf-8", "replace")
        matched: str | None = None
        for expected, contributor in self._token_map.items():
            if hmac.compare_digest(sent, expected):
                matched = contributor
        return matched

    def process_request(self, request: Connection, client_address: object) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Connection, client_address: object) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class _ReadDeadline(Exception):
    pass


class _RequestReader(io.RawIOBase):
    """Bound each underlying recv, including refills inside buffered readline."""

    def __init__(self, sock: socket.socket, timeout: float) -> None:
        self.sock = sock
        self.deadline = time.monotonic() + timeout

    def readable(self) -> bool:
        return True

    def readinto(self, b: Buffer, /) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise _ReadDeadline
        self.sock.settimeout(remaining)
        try:
            size = self.sock.recv_into(memoryview(b))
        except TimeoutError as exc:
            raise _ReadDeadline from exc
        if time.monotonic() >= self.deadline:
            raise _ReadDeadline
        return size


class _HttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        self.rfile.close()
        timeout = cast(McpHttpServer, self.server).request_timeout_s
        self.rfile = io.BufferedReader(_RequestReader(self.connection, timeout))
        try:
            super().handle()
        except _ReadDeadline:
            self.close_connection = True
            self.connection.settimeout(1.0)
            self.wfile.write(
                b"HTTP/1.1 408 Request Timeout\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            )

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, status: int, body: bytes = b"") -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _authenticate(self) -> tuple[int | None, str]:
        server = cast(McpHttpServer, self.server)
        if self.path != "/mcp":
            return 404, ""
        matched_identity = ""
        if not server.requires_auth:
            # Without a token, a web page must not reach us through DNS rebinding.
            host = urllib.parse.urlsplit(f"//{self.headers.get('Host', '')}").hostname
            if host is None or not is_loopback(host):
                return 403, ""
        else:
            matched = server.authenticate_bearer(self.headers.get("Authorization", ""))
            if matched is None:
                return 401, ""
            matched_identity = matched
        origin = self.headers.get("Origin")
        if origin is not None and not is_loopback(urllib.parse.urlsplit(origin).hostname or ""):
            return 403, ""
        if self.headers.get_content_type() != "application/json":
            return 415, ""
        return None, matched_identity

    def do_POST(self) -> None:
        try:
            refusal, identity = self._authenticate()
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send(400)
            return
        if refusal is not None:
            self._send(refusal)
            return
        if not 0 < length <= MAX_MESSAGE_BYTES:
            self._send(413)
            return
        try:
            body = self.rfile.read(length)
        except OSError:
            self.close_connection = True
            return
        if len(body) != length:
            self._send(400)
            return
        reply = cast(McpHttpServer, self.server).session.handle(body, identity=identity)
        if reply is None:
            self._send(202)
        else:
            self._send(200, encode(reply))

    def do_GET(self) -> None:
        self._send(405)
