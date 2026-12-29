"""Host PEP. Inject cluster.ed25519.verify at composition time (layer boundary)."""

from __future__ import annotations

import base64
import json
import re
import socket
import stat
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler
from ipaddress import IPv6Address, ip_address
from itertools import islice
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from typing import Any, Literal, cast

import cedarpy  # type: ignore[import-not-found]
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from swarmlab.core.network_grants import identity

from .network_pep import CedarAuthzEvaluator, NetworkPepManager

STEWARD = "steward.internal"
# Each address costs two policy evaluations, and the owner of the name chooses how many there are.
MAX_ADDRESSES = 64
Verify = Callable[[bytes, bytes, bytes], bool]


def hostname(value: str) -> str:
    name = value.removesuffix(".").lower()
    if (
        not value.isascii()
        or len(name) > 253
        or not re.fullmatch(
            r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]", name
        )
    ):
        raise ValueError("hostname")
    try:
        socket.inet_aton(name)
    except OSError:
        return name
    raise ValueError("literal")


def decode(part: str) -> bytes:
    raw = base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=") != part.encode():
        raise ValueError("encoding")
    return raw


class EgressLease(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", str_min_length=1)
    sub: str
    aud: str
    grant_id: str
    profile: Literal[
        "web-scrape-bulk", "ci-code-agent", "ops-autonomous-approved", "rlvr-airgap"
    ] = Field(validation_alias=AliasChoices("profile", "policy_profile"))
    allowed_domains: tuple[str, ...]
    exact_only: bool
    exp: int
    scoped_repo: str | None = None
    proxy_slot: str | int | None = None

    @classmethod
    def verify(
        cls,
        token: str,
        keys: Mapping[str, bytes],
        verify: Verify,
        node: str,
        sandbox: str,
        now: float,
    ) -> EgressLease:
        try:
            h, p, s = token.split(".")
            decoded = json.loads(decode(h))
            if not isinstance(decoded, dict):
                raise ValueError("header")
            header = cast(dict[str, Any], decoded)
            if (
                header.get("typ", "JWT") not in ("JWT", "swarmlab-egress+jwt")
                or header["alg"] != "EdDSA"
                or set(header) - {"alg", "kid", "typ"}
                or not verify(keys[header["kid"]], f"{h}.{p}".encode(), decode(s))
            ):
                raise ValueError("signature")
            lease = cls.model_validate_json(decode(p))
            if not all(re.fullmatch(r"[!-~]+", v) for v in (lease.sub, lease.grant_id)):
                raise ValueError("unsafe identity")
            if lease.sub != sandbox or lease.aud != node or not now < lease.exp:
                raise ValueError("binding")
            if not lease.exact_only and lease.profile != "web-scrape-bulk":
                raise ValueError("exact only")
            for pattern in lease.allowed_domains:
                domain = pattern if lease.exact_only else pattern.removeprefix("*.")
                if hostname(domain) != domain:
                    raise ValueError("noncanonical")
            return lease
        except Exception as exc:
            raise ValueError("invalid lease") from exc


@dataclass(frozen=True)
class SandboxBinding:
    sandbox_id: str
    generation: int
    profile: str
    grant_id: str
    lease: EgressLease
    revoked: bool = False
    index: int | None = None


class SandboxIdentityRegistry:
    def __init__(
        self,
        node: str,
        keys: Mapping[str, bytes],
        verify: Verify,
        manager: NetworkPepManager | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.node, self.keys, self.verify, self.manager, self.clock = (
            node,
            dict(keys),
            verify,
            manager,
            clock,
        )
        self.rows: dict[str, SandboxBinding] = {}
        self.lock = threading.RLock()

    def bind(
        self, ip: str, sandbox: str, generation: int, token: str, index: int | None = None
    ) -> SandboxBinding:
        lease = EgressLease.verify(token, self.keys, self.verify, self.node, sandbox, self.clock())
        b = SandboxBinding(sandbox, generation, lease.profile, lease.grant_id, lease, index=index)
        with self.lock:
            old = self.rows.get(ip)
            if generation <= 0 or (old and generation <= old.generation) or not self.live(ip, b):
                raise ValueError("stale")
            self.rows[ip] = b
        return b

    def live(self, ip: str, b: SandboxBinding) -> bool:
        if b.revoked or not self.clock() < b.lease.exp:
            return False
        m = self.manager
        if m is None:
            return True
        i = b.index
        with m.lock:
            if m.failed or i is None or not 0 <= i < len(m.slots) or identity(i).guest != ip:
                return False
            slot = m.slots[i]
            return (
                slot.sandbox == b.sandbox_id
                and slot.token == b.grant_id
                and b.lease.exp <= slot.expires
                and slot.advance(m.clock()).live(b.generation)
            )

    def lookup(self, ip: str, generation: int | None = None) -> SandboxBinding | None:
        with self.lock:
            b = self.rows.get(ip)
            if b and generation in (None, b.generation) and self.live(ip, b):
                return b
        return None

    def revoke(self, ip: str, generation: int) -> None:
        with self.lock:
            b = self.rows.get(ip)
            if b and b.generation == generation:
                self.rows[ip] = replace(b, revoked=True)


def resolve(name: str) -> Iterable[str]:
    return [str(row[4][0]) for row in socket.getaddrinfo(name + ".", None, type=socket.SOCK_STREAM)]


def normalized(value: str) -> str:
    if "%" in value:
        raise ValueError("scope")
    ip = ip_address(value)
    return str(ip.ipv4_mapped or ip) if isinstance(ip, IPv6Address) else str(ip)


class SwarmlabAuthzEngine:
    def __init__(
        self, registry: SandboxIdentityRegistry, resolver: Callable[[str], Iterable[str]] = resolve
    ):
        self.registry = registry
        self.resolver: Callable[[str], Iterable[str]] = resolver
        self.steward_up = True
        self.bundle = CedarAuthzEvaluator([])
        if not self.bundle.ready:
            raise ValueError("invalid policies")

    def evaluate(self, case: dict[str, Any], entities: list[dict[str, Any]]) -> str:
        try:

            def uid(kind: str, name: str) -> str:
                return f"SwarmLab::{kind}::{json.dumps(name)}"

            ctx = dict(case["context"])
            if "dst_ip" in ctx:
                ctx["dst_ip"] = {"__extn": {"fn": "ip", "arg": str(ip_address(ctx["dst_ip"]))}}
            req = {
                "principal": uid("Sandbox", case["principal"]),
                "resource": uid(*case["resource"]),
                "action": uid("Action", case["action"]),
                "context": ctx,
            }
            result = cedarpy.is_authorized(req, self.bundle.policies, entities, self.bundle.schema)  # pyright: ignore[reportUnknownMemberType]
            if not result.diagnostics.errors and result.decision.value == "Allow":
                return "Allow"
        except Exception:
            return "Deny"
        return "Deny"

    def permits(self, b: SandboxBinding, name: str, **ctx: Any) -> bool:
        lease = b.lease
        matched = name != STEWARD and any(
            name == p or (p.startswith("*.") and name.endswith(p[1:]))
            for p in lease.allowed_domains
        )
        group = {"type": "SwarmLab::DomainGroup", "id": b.grant_id}
        attrs: dict[str, Any] = {
            "sandbox_id": b.sandbox_id,
            "grant_id": b.grant_id,
            "node_id": lease.aud,
            "policy_profile": b.profile,
            "egress_groups": [{"__entity": group}],
            "capabilities": [],
        }
        if lease.scoped_repo:
            attrs["scoped_repo"] = lease.scoped_repo
        entities: list[dict[str, Any]] = [
            {
                "uid": {"type": "SwarmLab::Sandbox", "id": b.sandbox_id},
                "attrs": attrs,
                "parents": [],
            },
            {"uid": group, "attrs": {}, "parents": []},
            {
                "uid": {"type": "SwarmLab::Host", "id": name},
                "attrs": {},
                "parents": [group] if matched else [],
            },
        ]
        return (
            self.evaluate(
                {
                    "principal": b.sandbox_id,
                    "resource": ["Host", name],
                    "action": "egress.connect" if ctx else "dns.resolve",
                    "context": ctx or {"qtype": "A"},
                },
                entities,
            )
            == "Allow"
        )

    def authorize(
        self,
        ip: str,
        listener: int,
        authority: str,
        method: str = "GET",
        generation: int | None = None,
    ) -> tuple[int, dict[str, str]]:
        deny: tuple[int, dict[str, str]] = (403, {})
        try:
            b = self.registry.lookup(ip, generation)
            if not b or (method.upper() == "CONNECT") != (listener == 19102):
                return deny
            source = {
                19100: "tls_sni",
                19101: "http_host",
                19102: "connect_authority",
                19103: "tls_sni",
            }[listener]
            host, sep, p = authority.partition(":")
            name = hostname(host)
            if (listener == 19100 and sep) or (listener == 19102 and not sep):
                return deny
            port = int(p) if sep else (80 if listener == 19101 else 443)
            if (sep and p not in ("80", "443")) or (
                listener != 19102 and port != (80 if listener == 19101 else 443)
            ):
                return deny
            internal = name == STEWARD
            if internal != (listener == 19103) or not self.permits(b, name):
                return deny
            if internal and not self.steward_up:
                return 503, {}
            # UDS has no IP; use a policy-only public sentinel, never a dial target.
            raw = ["1.1.1.1"] if internal else list(islice(self.resolver(name), MAX_ADDRESSES + 1))
            if len(raw) > MAX_ADDRESSES:
                return deny
            addresses = [normalized(a) for a in raw]
            # As in network_pep, also enforce G2 on the canonical mapped form.
            checks = set(addresses) | {str(ip_address(a)) for a in raw}
            if not addresses or not all(
                self.permits(
                    b,
                    name,
                    dst_ip=a,
                    dst_port=port,
                    name_source=source,
                    route="steward" if internal else "fast",
                )
                for a in checks
            ):
                return deny
            if self.registry.lookup(ip, b.generation) is not b:
                return deny
            headers = {
                "x-swarmlab-sandbox-id": b.sandbox_id,
                "x-swarmlab-grant-id": b.grant_id,
                "x-swarmlab-generation": str(b.generation),
            }
            if not internal:
                dst = addresses[0]
                headers["x-swarmlab-pinned-dst"] = (
                    f"[{dst}]:{port}" if ":" in dst else f"{dst}:{port}"
                )
            return 200, headers
        except Exception:
            return deny

    def server(self, path: str) -> ThreadingUnixStreamServer:
        """Serve same-uid Envoy inside a host-only runtime directory."""
        endpoint = Path(path)
        try:
            mode = endpoint.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(mode):
                raise FileExistsError(path)
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(1)
                try:
                    probe.connect(path)
                except ConnectionRefusedError:
                    endpoint.unlink()
                else:
                    raise FileExistsError(path)
        engine = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def address_string(self) -> str:
                return "envoy"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def check(self) -> None:
                h = self.headers
                if (
                    h.get("Transfer-Encoding")
                    or h.get("Content-Length", "0") != "0"
                    or h.get("x-pep-listener") not in ("19100", "19101", "19102", "19103")
                    or any(
                        len(h.get_all(k, [])) > 1
                        for k in ("x-pep-ip", "x-pep-listener", "x-pep-name", "x-pep-method")
                    )
                ):
                    self.send_error(403)
                    return
                status, headers = engine.authorize(
                    h.get("x-pep-ip", ""),
                    int(h.get("x-pep-listener", "0")),
                    h.get("x-pep-name", ""),
                    h.get("x-pep-method", self.command),
                )
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_CONNECT = (
                check
            )

        server = ThreadingUnixStreamServer(path, Handler, bind_and_activate=False)
        server.daemon_threads = True
        try:
            server.server_bind()
            endpoint.chmod(0o600)
            server.server_activate()
        except OSError:
            server.server_close()
            raise
        return server
