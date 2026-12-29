"""Verify an operator-pinned grant and normalized request at each admission CAS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from swarmlab.contracts.ticket import (
    LIMITS,
    decode,
    request_digest,
    require,
    ticket_id,
    ticket_signed_bytes,
)
from swarmlab.core import ticket_issuer_outbox as protocol

from .ed25519 import verify


class PrincipalAdapter(Protocol):
    def owner(self, session: object) -> str: ...


@dataclass(frozen=True)
class Policy:
    audience: str
    owners: frozenset[str]
    revisions: frozenset[tuple[str, str, str]]
    manifest: str
    version: int
    ceilings: dict[str, int]


@dataclass(frozen=True)
class Pin:
    key: bytes
    start: int
    cutoff: int
    verify_until: int
    status: str
    purpose: str
    policy: Policy


PROFILES = {
    "fp-verify-v1": dict(
        vcpus=2, mem_mib=2048, work_mib=512, op_timeout_s=600, runtime_s=900, infer_tokens=0
    )
}


def window(p: dict[str, Any], now: int, early: int = 0):
    require(type(now) is int and type(early) is int and 0 <= early <= 30)
    require(p["iat"] <= p["nbf"] < p["exp"] <= p["iat"] + 900)
    require(protocol.in_window(p["nbf"], p["exp"], now, early))


def admit(
    wire: str,
    registry: dict[tuple[str, str], Pin],
    node: Policy,
    owner: str,
    request: dict[str, Any],
    now: int,
    early: int = 0,
    revoked: frozenset[str] = frozenset(),
):
    p, sig = decode(wire)
    pin = registry.get((p["iss"], p["kid"]))
    if pin is None:
        raise ValueError("unknown issuer")
    require(
        protocol.key_accepts(
            pin.status, pin.purpose, pin.start, pin.cutoff, pin.verify_until, p["iat"], now
        )
    )
    require(len(pin.key) == 32 and verify(pin.key, ticket_signed_bytes(p), sig))
    window(p, now, early)
    require(p["iss"] == "steward-grants" and ticket_id(p) not in revoked)
    request_digest(request)
    require(p.get("sub") == owner == request["owner"] and request["ticket"] == ticket_id(p))
    require(p["kind"] == "verify" and p["profile"] == request["profile"] in PROFILES)
    work = p["work"]
    require(all(request[k] == v for k, v in work.items()))
    for scope in (pin.policy, node):
        require(
            scope.version == node.version and p["aud"] == scope.audience and owner in scope.owners
        )
        require((work["repo"], work["commit"], work["workload"]) in scope.revisions)
        require(request["manifest"] == scope.manifest)
    limits = p["limits"]
    for k in LIMITS:
        require(
            limits[k]
            <= min(caps[k] for caps in (pin.policy.ceilings, node.ceilings, PROFILES[p["profile"]]))
        )
    for k in ("vcpus", "mem_mib", "work_mib"):
        require(LIMITS[k][0] <= request[k] <= limits[k])
    require(request["timeout_s"] == 600 == limits["op_timeout_s"])
    return p
