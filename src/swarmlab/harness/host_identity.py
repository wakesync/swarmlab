"""Decide whether two self-reported worker names mean the same machine."""

from __future__ import annotations

import ipaddress
import socket
from functools import lru_cache

from swarmlab.contracts.models import normalize_host_name

LOCAL_HOST = "<local-host>"
_LOCAL_NAMES = frozenset(
    ("localhost", "localhost.localdomain", "localhost4", "localhost6", "ip6-localhost")
)


@lru_cache(maxsize=1)
def _own_names() -> frozenset[str]:
    """This machine's names. Cached because the FQDN lookup may ask a resolver."""
    names = {normalize_host_name(name) for name in (socket.gethostname(), socket.getfqdn())}
    names |= {name.partition(".")[0] for name in names if not _is_ip(name)}
    return frozenset(names - {""})


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def canonical_host_identity(host: str) -> str:
    """Collapse spelling, loopback and own-name aliases of ``host`` to one identity."""
    name = normalize_host_name(host)
    if _is_ip(name):
        address = ipaddress.ip_address(name)
        if address.is_loopback or address.is_unspecified:
            return LOCAL_HOST
    if name in _LOCAL_NAMES or name.endswith(".localhost") or name in _own_names():
        return LOCAL_HOST
    return name


def is_same_host(first: str | None, second: str | None) -> bool:
    """True when both names are one machine, or when either name is missing."""
    left, right = canonical_host_identity(first or ""), canonical_host_identity(second or "")
    return not left or not right or left == right
