"""Pure fail-closed nftables ruleset generator and static validator.

Generates an ``inet`` nftables table for a :class:`CyberRangeTopology` that:

- Enforces explicit ``policy drop`` on ``input``, ``forward``, and ``output``
  chains scoped to the range bridge interface. Each chain starts with one
  scope rule that returns traffic not touching the range bridge to the rest of
  the host firewall, so the drop policy never applies to host SSH, the
  management mesh, or another range slot on the same node.
- Explicitly drops all IPv6 traffic, all internet egress, management mesh
  ``10.77.0.0/24``, loopback ``127.0.0.0/8``, link-local ``169.254.0.0/16``,
  CGNAT/Tailscale ``100.64.0.0/10``, and all RFC1918 space outside
  ``10.88.<slot>.0/24``.
- Permits ONLY intra-range traffic between attacker slots and declared owned
  target microVM ``(ip, protocol, port)`` tuples inside ``10.88.<slot>.0/24``
  plus ``established,related`` return traffic.

This module is pure: it never invokes ``nft`` or any subprocess.

Deployment assumptions that this module cannot check:

- The rendered text has not been loaded into, or syntax-checked by, a real
  ``nft`` binary.
- Traffic between two microVMs on the same bridge is switched at layer 2. The
  ``inet`` forward chain only sees it when the host routes between taps or has
  ``br_netfilter`` bridge filtering enabled. Without that, the per-target
  ``(ip, protocol, port)`` allowlist is not enforced for intra-bridge traffic.
"""

from __future__ import annotations

import ipaddress
import re

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.adapters.cyber_range.topology import CyberRangeTopology
from swarmlab.contracts.hashing import sha256_text

__all__ = [
    "FORBIDDEN_ALWAYS_DROP_CIDRS",
    "MAX_RULESET_BYTES",
    "NftablesValidationError",
    "NftablesValidationReceipt",
    "render_nftables_ruleset",
    "validate_nftables_ruleset",
]

MAX_RULESET_BYTES = 256 * 1024

FORBIDDEN_ALWAYS_DROP_CIDRS: tuple[str, ...] = (
    "10.77.0.0/24",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "100.64.0.0/10",
    "172.16.0.0/12",
    "192.168.0.0/16",
)

_FORBIDDEN_NETWORKS: tuple[ipaddress.IPv4Network, ...] = tuple(
    ipaddress.IPv4Network(cidr, strict=True) for cidr in FORBIDDEN_ALWAYS_DROP_CIDRS
)

_SHELL_METACHARS = ("$", "`", "|", "&", ">", "<", "\\", "'", "\x00")
_REQUIRED_CHAINS: tuple[str, ...] = ("input", "forward", "output")
_CHAIN_START_RE = re.compile(r"^chain\s+(input|forward|output)\s*\{$")
_CHAIN_HEADER_RE = re.compile(
    r"^type\s+filter\s+hook\s+(input|forward|output)\s+priority\s+0;\s+policy\s+drop;$"
)
_ANY_CHAIN_HEADER_RE = re.compile(
    r"^type\s+filter\s+hook\s+(input|forward|output)\s+priority\s+0;\s+policy\s+(drop|accept);$"
)
_TABLE_START_RE = re.compile(r"^table\s+inet\s+([a-z0-9_]+)\s*\{$")
_IPV4_OR_CIDR_RE = re.compile(r"(?<![0-9.])(\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?)(?![0-9./])")
_DADDR_RE = re.compile(r"\bip\s+daddr\s+(\d{1,3}(?:\.\d{1,3}){3})(?![0-9./])")
_DPORT_RE = re.compile(r"\b(tcp|udp)\s+dport\s+(\d{1,5})\b")
_FORBIDDEN_VERDICT_RE = re.compile(r"\b(masquerade|snat|dnat|redirect|jump|goto|queue|continue)\b")


class NftablesValidationError(ValueError):
    """Raised when an nftables ruleset fails fail-closed containment validation."""


class NftablesValidationReceipt(BaseModel):
    """Structured receipt emitted when an nftables ruleset passes static validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool = True
    table_name: str = Field(min_length=1)
    bridge_iface: str = Field(min_length=1)
    range_cidr: str = Field(min_length=1)
    allowed_target_count: int = Field(ge=1)
    ruleset_sha256: str = Field(min_length=64, max_length=64)


def _table_name(topology: CyberRangeTopology) -> str:
    return f"swarmlab_range_{topology.slot_config.slot}"


def _scope_rule(chain_name: str, bridge: str) -> str:
    """Return the rule that hands non-range traffic back to the host firewall.

    ``accept`` in a base chain only ends evaluation of that chain. Other base
    chains on the same hook still run, so this never overrides host policy.
    """
    if chain_name == "input":
        return f'iifname != "{bridge}" accept'
    if chain_name == "output":
        return f'oifname != "{bridge}" accept'
    return f'iifname != "{bridge}" oifname != "{bridge}" accept'


def _attacker_source_expr(topology: CyberRangeTopology) -> str:
    slot = topology.slot_config.slot
    if topology.slot_config.attacker_ips:
        ordered = ", ".join(sorted(topology.slot_config.attacker_ips))
        return f"{{ {ordered} }}"
    return f"10.88.{slot}.2-10.88.{slot}.254"


def render_nftables_ruleset(topology: CyberRangeTopology) -> str:
    """Render a deterministic, fail-closed nftables ruleset for ``topology``."""
    table = _table_name(topology)
    bridge = topology.slot_config.bridge_iface
    range_cidr = topology.slot_config.cidr
    gateway_ip = topology.slot_config.gateway_ip
    attacker_src = _attacker_source_expr(topology)
    sorted_targets = sorted(
        topology.targets, key=lambda item: (item.host_ip, item.port, item.protocol)
    )

    lines: list[str] = [
        f"table inet {table} {{",
        "    chain input {",
        "        type filter hook input priority 0; policy drop;",
        f"        {_scope_rule('input', bridge)}",
        f'        iifname "{bridge}" meta nfproto ipv6 drop',
    ]
    for cidr in FORBIDDEN_ALWAYS_DROP_CIDRS:
        lines.append(f'        iifname "{bridge}" ip saddr {cidr} drop')
        lines.append(f'        iifname "{bridge}" ip daddr {cidr} drop')
    lines.extend(
        [
            f'        iifname "{bridge}" ip saddr 10.0.0.0/8 ip saddr != {range_cidr} drop',
            f'        iifname "{bridge}" ip daddr 10.0.0.0/8 ip daddr != {range_cidr} drop',
            f'        iifname "{bridge}" ip saddr != {range_cidr} drop',
            f'        iifname "{bridge}" ip daddr != {range_cidr} drop',
        ]
    )
    for target in sorted_targets:
        lines.append(
            f'        iifname "{bridge}" ip saddr {target.host_ip} '
            f"ip daddr {gateway_ip} ct state established,related accept"
        )
    lines.extend(
        [
            f'        iifname "{bridge}" drop',
            "    }",
            "",
            "    chain forward {",
            "        type filter hook forward priority 0; policy drop;",
            f"        {_scope_rule('forward', bridge)}",
            "        meta nfproto ipv6 drop",
        ]
    )
    for cidr in FORBIDDEN_ALWAYS_DROP_CIDRS:
        lines.append(f"        ip daddr {cidr} drop")
        lines.append(f"        ip saddr {cidr} drop")
    lines.extend(
        [
            f"        ip daddr 10.0.0.0/8 ip daddr != {range_cidr} drop",
            f"        ip saddr 10.0.0.0/8 ip saddr != {range_cidr} drop",
            f"        ip daddr != {range_cidr} drop",
            f"        ip saddr != {range_cidr} drop",
            f'        iifname "{bridge}" oifname "{bridge}" ip saddr {range_cidr} '
            f"ip daddr {range_cidr} ct state established,related accept",
        ]
    )
    for target in sorted_targets:
        lines.append(
            f'        iifname "{bridge}" oifname "{bridge}" ip saddr {attacker_src} '
            f"ip daddr {target.host_ip} {target.protocol} dport {target.port} ct state new accept"
        )
    lines.extend(
        [
            "        drop",
            "    }",
            "",
            "    chain output {",
            "        type filter hook output priority 0; policy drop;",
            f"        {_scope_rule('output', bridge)}",
            f'        oifname "{bridge}" meta nfproto ipv6 drop',
        ]
    )
    for cidr in FORBIDDEN_ALWAYS_DROP_CIDRS:
        lines.append(f'        oifname "{bridge}" ip daddr {cidr} drop')
        lines.append(f'        oifname "{bridge}" ip saddr {cidr} drop')
    lines.extend(
        [
            f'        oifname "{bridge}" ip daddr 10.0.0.0/8 ip daddr != {range_cidr} drop',
            f'        oifname "{bridge}" ip saddr 10.0.0.0/8 ip saddr != {range_cidr} drop',
            f'        oifname "{bridge}" ip daddr != {range_cidr} drop',
            f'        oifname "{bridge}" ip saddr != {range_cidr} drop',
        ]
    )
    for target in sorted_targets:
        lines.append(
            f'        oifname "{bridge}" ip saddr {gateway_ip} '
            f"ip daddr {target.host_ip} {target.protocol} dport {target.port} accept"
        )
    lines.extend(
        [
            f'        oifname "{bridge}" drop',
            "    }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _check_shell_safety(ruleset: str) -> None:
    if not ruleset or not ruleset.strip():
        raise NftablesValidationError("nftables ruleset is empty")
    encoded = ruleset.encode("utf-8")
    if len(encoded) > MAX_RULESET_BYTES:
        raise NftablesValidationError(f"nftables ruleset exceeds {MAX_RULESET_BYTES} bytes")
    for ch in _SHELL_METACHARS:
        if ch in ruleset:
            raise NftablesValidationError(
                f"forbidden shell metacharacter detected in ruleset: {ch!r}"
            )
    for idx, ch in enumerate(ruleset):
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\t"):
            raise NftablesValidationError(
                f"forbidden control character 0x{code:02x} at offset {idx}"
            )
    for line_no, raw_line in enumerate(ruleset.splitlines(), start=1):
        stripped = raw_line.strip()
        if ";" in stripped and _ANY_CHAIN_HEADER_RE.fullmatch(stripped) is None:
            raise NftablesValidationError(
                f"semicolon only permitted in chain policy header, rejected line {line_no}"
            )


def _parse_table_and_chains(
    ruleset: str,
    expected_table: str,
) -> dict[str, list[str]]:
    chains: dict[str, list[str]] = {}
    in_table = False
    table_closed = False
    current_chain: str | None = None

    for line_no, raw_line in enumerate(ruleset.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if not in_table:
            if table_closed:
                raise NftablesValidationError(
                    f"unexpected content after closing table brace on line {line_no}"
                )
            match = _TABLE_START_RE.fullmatch(line)
            if match is None:
                raise NftablesValidationError(
                    f"expected 'table inet {expected_table} {{' on line {line_no}"
                )
            if match.group(1) != expected_table:
                raise NftablesValidationError(
                    f"unexpected table name {match.group(1)!r}, expected {expected_table!r}"
                )
            in_table = True
            continue

        if current_chain is None:
            if line == "}":
                in_table = False
                table_closed = True
                continue
            chain_match = _CHAIN_START_RE.fullmatch(line)
            if chain_match is None:
                raise NftablesValidationError(
                    f"unexpected statement outside chain on line {line_no}: {line!r}"
                )
            chain_name = chain_match.group(1)
            if chain_name in chains:
                raise NftablesValidationError(f"duplicate chain {chain_name!r} on line {line_no}")
            chains[chain_name] = []
            current_chain = chain_name
            continue

        if line == "}":
            current_chain = None
            continue

        chains[current_chain].append(line)

    if in_table or current_chain is not None or not table_closed:
        raise NftablesValidationError("unbalanced braces in nftables ruleset")
    return chains


def _extract_ip_networks(line: str) -> list[ipaddress.IPv4Network]:
    networks: list[ipaddress.IPv4Network] = []
    for token in _IPV4_OR_CIDR_RE.findall(line):
        try:
            net = ipaddress.IPv4Network(token, strict=False)
        except ValueError as exc:
            raise NftablesValidationError(f"invalid IPv4 address/CIDR {token!r} in rule") from exc
        networks.append(net)
    return networks


def _validate_accept_rule(
    chain_name: str,
    line: str,
    topology: CyberRangeTopology,
    declared_target_ips: set[str],
    declared_tuples: set[tuple[str, str, int]],
    seen_forward_targets: set[tuple[str, str, int]],
) -> None:
    bridge = topology.slot_config.bridge_iface
    range_net = topology.slot_config.network
    gateway_ip = topology.slot_config.gateway_ip

    if "ip6" in line or "ipv6" in line:
        raise NftablesValidationError(f"accept rule in {chain_name} references IPv6")
    if "!" in line:
        raise NftablesValidationError(f"accept rule in {chain_name} cannot use negated matches")

    if chain_name == "forward":
        required_scope = f'iifname "{bridge}" oifname "{bridge}"'
        if required_scope not in line:
            raise NftablesValidationError(
                f"forward accept rule missing bridge scope {required_scope!r}"
            )
    elif chain_name == "input":
        if f'iifname "{bridge}"' not in line:
            raise NftablesValidationError("input accept rule missing bridge iifname scope")
    elif chain_name == "output" and f'oifname "{bridge}"' not in line:
        raise NftablesValidationError("output accept rule missing bridge oifname scope")

    networks = _extract_ip_networks(line)
    if not networks:
        raise NftablesValidationError(
            f"accept rule in {chain_name} must explicitly restrict IPv4 addresses to {range_net}"
        )
    for net in networks:
        for forbidden in _FORBIDDEN_NETWORKS:
            if net.overlaps(forbidden):
                raise NftablesValidationError(
                    f"accept rule in {chain_name} leaks forbidden CIDR {forbidden}: {net}"
                )
        if not net.subnet_of(range_net):
            raise NftablesValidationError(
                f"accept rule in {chain_name} references IP/CIDR outside {range_net}: {net}"
            )

    if "ct state established,related" in line:
        if chain_name == "input":
            daddr_match = _DADDR_RE.search(line)
            if daddr_match is None or daddr_match.group(1) != gateway_ip:
                raise NftablesValidationError(
                    f"input established accept rule must target gateway {gateway_ip}"
                )
        return

    daddr_match = _DADDR_RE.search(line)
    dport_match = _DPORT_RE.search(line)
    if daddr_match is None or dport_match is None:
        raise NftablesValidationError(
            f"new-connection accept rule in {chain_name} must specify exact ip daddr and dport"
        )
    dest_ip = daddr_match.group(1)
    proto = dport_match.group(1)
    port = int(dport_match.group(2))
    if dest_ip not in declared_target_ips:
        raise NftablesValidationError(
            f"accept rule in {chain_name} references undeclared target IP {dest_ip!r}"
        )
    target_tuple = (dest_ip, proto, port)
    if target_tuple not in declared_tuples:
        raise NftablesValidationError(
            f"accept rule in {chain_name} references undeclared target tuple {target_tuple!r}"
        )
    if chain_name == "forward":
        seen_forward_targets.add(target_tuple)


def validate_nftables_ruleset(
    ruleset: str,
    topology: CyberRangeTopology,
) -> NftablesValidationReceipt:
    """Validate an nftables ruleset fail-closed against ``topology``.

    Structural checks run first so a rejection names the specific problem. The
    final check requires the text to be byte-identical to
    :func:`render_nftables_ruleset` for this topology, so any ruleset that is
    not the canonical rendering is rejected even if it passes every
    structural check.
    """
    _check_shell_safety(ruleset)
    expected_table = _table_name(topology)
    chains = _parse_table_and_chains(ruleset, expected_table)

    for required in _REQUIRED_CHAINS:
        if required not in chains:
            raise NftablesValidationError(f"missing required chain {required!r}")

    range_cidr = topology.slot_config.cidr
    bridge = topology.slot_config.bridge_iface
    declared_target_ips = {target.host_ip for target in topology.targets}
    declared_tuples = {
        (target.host_ip, target.protocol, target.port) for target in topology.targets
    }
    seen_forward_targets: set[tuple[str, str, int]] = set()

    for chain_name in _REQUIRED_CHAINS:
        rules = chains[chain_name]
        if not rules:
            raise NftablesValidationError(f"chain {chain_name!r} is empty")
        header_match = _CHAIN_HEADER_RE.fullmatch(rules[0])
        if header_match is None or header_match.group(1) != chain_name:
            raise NftablesValidationError(
                f"chain {chain_name!r} missing explicit 'policy drop;' hook header"
            )

        scope_rule = _scope_rule(chain_name, bridge)
        if len(rules) < 2 or rules[1] != scope_rule:
            raise NftablesValidationError(
                f"chain {chain_name!r} missing bridge scope rule {scope_rule!r} after policy header"
            )

        body = rules[2:]
        first_accept_idx = next(
            (idx for idx, rule in enumerate(body) if re.search(r"\baccept\b", rule)),
            len(body),
        )
        prefix_drops = body[:first_accept_idx]

        if not any("meta nfproto ipv6 drop" in rule for rule in prefix_drops):
            raise NftablesValidationError(
                f"chain {chain_name!r} must drop IPv6 before any accept rule"
            )
        for cidr in FORBIDDEN_ALWAYS_DROP_CIDRS:
            if not any(f"ip daddr {cidr} drop" in rule for rule in prefix_drops):
                raise NftablesValidationError(
                    f"chain {chain_name!r} missing explicit drop for forbidden CIDR {cidr}"
                )
        if not any(
            f"ip daddr 10.0.0.0/8 ip daddr != {range_cidr} drop" in rule for rule in prefix_drops
        ):
            raise NftablesValidationError(
                f"chain {chain_name!r} missing RFC1918 10.0.0.0/8 outside-{range_cidr} drop"
            )
        if not any(f"ip daddr != {range_cidr} drop" in rule for rule in prefix_drops):
            raise NftablesValidationError(
                f"chain {chain_name!r} missing egress drop outside {range_cidr}"
            )

        for rule in body:
            if _FORBIDDEN_VERDICT_RE.search(rule):
                raise NftablesValidationError(
                    f"forbidden nftables verdict/NAT action in chain {chain_name!r}: {rule!r}"
                )
            if "policy accept" in rule:
                raise NftablesValidationError(f"chain {chain_name!r} cannot use policy accept")
            if re.search(r"\baccept\b", rule):
                _validate_accept_rule(
                    chain_name,
                    rule,
                    topology,
                    declared_target_ips,
                    declared_tuples,
                    seen_forward_targets,
                )

    missing_targets = declared_tuples - seen_forward_targets
    if missing_targets:
        raise NftablesValidationError(
            f"forward chain missing accept rules for declared targets: {sorted(missing_targets)}"
        )

    if ruleset != render_nftables_ruleset(topology):
        raise NftablesValidationError(
            "ruleset is not byte-identical to the canonical rendering for this topology"
        )

    return NftablesValidationReceipt(
        ok=True,
        table_name=expected_table,
        bridge_iface=topology.slot_config.bridge_iface,
        range_cidr=range_cidr,
        allowed_target_count=len(declared_tuples),
        ruleset_sha256=sha256_text(ruleset),
    )
