"""Pure fail-closed nftables policy artifact generator and static checker.

Generates a deterministic ``inet`` nftables policy artifact for a
:class:`CyberRangeTopology` that:

- Enforces explicit ``policy drop`` on ``input``, ``forward``, and ``output``
  chains scoped to the range bridge interface. Each chain starts with one
  scope rule that hands traffic not touching the range bridge back to the rest
  of the host firewall, so the drop policy does not match host SSH, the
  management mesh, or another range slot on the same node.
- Explicitly drops all IPv6 traffic, all internet egress, management mesh
  ``10.77.0.0/24``, loopback ``127.0.0.0/8``, link-local ``169.254.0.0/16``,
  CGNAT/Tailscale ``100.64.0.0/10``, and all RFC1918 space outside
  ``10.88.<slot>.0/24``.
- Denies all attacker-initiated ``forward`` traffic by default when
  ``attacker_ips`` is empty (``allow_any_slot_attacker=False``). Explicit
  ``attacker_ips`` allowlists or an explicit ``allow_any_slot_attacker=True``
  opt-in are required before any ``forward`` accept rules are emitted.
- Permits ONLY declared owned target microVM ``(ip, protocol, port)`` tuples
  inside ``10.88.<slot>.0/24`` plus ``established,related`` return traffic.

IMPORTANT: Static policy artifact only (NOT live kernel containment).

- This module is pure: it never invokes ``nft`` or any subprocess, never loads
  rules into a kernel, and never proves runtime host enforcement.
- A :class:`NftablesPolicyArtifactReceipt` attests ONLY that the rendered text
  is byte-identical to the canonical static policy artifact for the validated
  topology. It is NEVER proof of live kernel isolation.
- Do NOT install this table blindly in a shared host network namespace without
  first auditing host firewall hook priorities, confirming no conflicting
  tables exist, and verifying your bridge/L2 topology. Traffic between two
  microVMs on the same Linux bridge is switched at layer 2; the ``inet``
  ``forward`` chain only evaluates it when the host routes between taps or has
  ``br_netfilter`` bridge filtering enabled. Without that, per-target
  ``(ip, protocol, port)`` filtering is not enforced for intra-bridge L2 frames.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.adapters.cyber_range.topology import (
    CyberRangeTopology,
    revalidate_topology,
)
from swarmlab.contracts.hashing import sha256_text

__all__ = [
    "FORBIDDEN_ALWAYS_DROP_CIDRS",
    "MAX_RULESET_BYTES",
    "AttackerPolicyMode",
    "NftablesPolicyArtifactReceipt",
    "NftablesValidationError",
    "NftablesValidationReceipt",
    "render_nftables_ruleset",
    "validate_nftables_ruleset",
]

# Bounds the worst-case valid /24 slot rendering (up to 253 disjoint host IPs,
# peaking around ~300 KiB for 126 attacker IPs x 127 targets).
MAX_RULESET_BYTES = 512 * 1024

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
_QUOTED_LITERAL_RE = re.compile(r'"[^"]*"')


def _strip_quoted_identifiers(line: str) -> str:
    """Mask double-quoted interface names before scanning nftables syntax tokens."""
    return _QUOTED_LITERAL_RE.sub('""', line)


type AttackerPolicyMode = Literal["deny_all", "explicit_allowlist", "any_slot_host_opt_in"]


class NftablesValidationError(ValueError):
    """Raised when an nftables policy artifact fails static canonical validation."""


class NftablesPolicyArtifactReceipt(BaseModel):
    """Static policy artifact check receipt (never proof of live kernel containment)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool = True
    enforcement_status: Literal["static_artifact_only"] = "static_artifact_only"
    live_kernel_enforced: Literal[False] = False
    attacker_policy: AttackerPolicyMode
    table_name: str = Field(min_length=1)
    bridge_iface: str = Field(min_length=1)
    range_cidr: str = Field(min_length=1)
    allowed_target_count: int = Field(ge=1)
    allowed_forward_target_count: int = Field(ge=0)
    ruleset_sha256: str = Field(min_length=64, max_length=64)


NftablesValidationReceipt = NftablesPolicyArtifactReceipt


def _table_name(topology: CyberRangeTopology) -> str:
    return f"swarmlab_range_{topology.slot_config.slot}"


def _scope_rule(chain_name: str, bridge: str) -> str:
    """Return the rule that hands non-range traffic back to the host firewall.

    ``accept`` in a base chain only ends evaluation of that chain. Other base
    chains on the same hook still run, so this does not override host policy.
    """
    if chain_name == "input":
        return f'iifname != "{bridge}" accept'
    if chain_name == "output":
        return f'oifname != "{bridge}" accept'
    return f'iifname != "{bridge}" oifname != "{bridge}" accept'


def _resolve_attacker_policy(
    topology: CyberRangeTopology,
    *,
    allow_any_slot_attacker: object,
) -> tuple[AttackerPolicyMode, str | None]:
    if not isinstance(allow_any_slot_attacker, bool):
        raise NftablesValidationError("allow_any_slot_attacker must be a bool")
    slot = topology.slot_config.slot
    if topology.slot_config.attacker_ips:
        if allow_any_slot_attacker:
            raise NftablesValidationError(
                "allow_any_slot_attacker=True cannot be combined with explicit attacker_ips"
            )
        ordered = ", ".join(sorted(topology.slot_config.attacker_ips))
        return ("explicit_allowlist", f"{{ {ordered} }}")
    if allow_any_slot_attacker:
        return ("any_slot_host_opt_in", f"10.88.{slot}.2-10.88.{slot}.254")
    return ("deny_all", None)


def render_nftables_ruleset(
    topology: CyberRangeTopology,
    *,
    allow_any_slot_attacker: bool = False,
) -> str:
    """Render the canonical static nftables policy artifact for ``topology``.

    When ``topology.slot_config.attacker_ips`` is empty and
    ``allow_any_slot_attacker`` is ``False`` (the default), the ``forward``
    chain emits zero attacker ``accept`` rules (fail-closed deny-all).
    """
    validated = revalidate_topology(topology)
    _, attacker_src = _resolve_attacker_policy(
        validated,
        allow_any_slot_attacker=allow_any_slot_attacker,
    )
    table = _table_name(validated)
    bridge = validated.slot_config.bridge_iface
    range_cidr = validated.slot_config.cidr
    gateway_ip = validated.slot_config.gateway_ip
    sorted_targets = sorted(
        validated.targets, key=lambda item: (item.host_ip, item.port, item.protocol)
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
        ]
    )
    if attacker_src is not None:
        lines.append(
            f'        iifname "{bridge}" oifname "{bridge}" ip saddr {range_cidr} '
            f"ip daddr {range_cidr} ct state established,related accept"
        )
        for target in sorted_targets:
            lines.append(
                f'        iifname "{bridge}" oifname "{bridge}" ip saddr {attacker_src} '
                f"ip daddr {target.host_ip} {target.protocol} dport {target.port} "
                "ct state new accept"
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
        if "#" in raw_line:
            raise NftablesValidationError(
                f"comments ('#') are not permitted in canonical nftables rulesets (line {line_no})"
            )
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
        if not line:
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
    seen_output_targets: set[tuple[str, str, int]],
) -> None:
    bridge = topology.slot_config.bridge_iface
    range_net = topology.slot_config.network
    gateway_ip = topology.slot_config.gateway_ip
    unquoted = _strip_quoted_identifiers(line)

    if "ip6" in unquoted or "ipv6" in unquoted:
        raise NftablesValidationError(f"accept rule in {chain_name} references IPv6")
    if "!" in unquoted:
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

    networks = _extract_ip_networks(unquoted)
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
    elif chain_name == "output":
        seen_output_targets.add(target_tuple)


def validate_nftables_ruleset(
    ruleset: str,
    topology: CyberRangeTopology,
    *,
    allow_any_slot_attacker: bool = False,
) -> NftablesPolicyArtifactReceipt:
    """Validate an nftables policy artifact fail-closed against ``topology``.

    Structural checks run first so rejections name the specific violation. The
    final check requires the text to be byte-identical to
    :func:`render_nftables_ruleset` for this topology and attacker policy,
    rejecting any inline or standalone comments, extra statements, swapped
    ordering, missing restrictions, or widened attacker ranges.

    The returned :class:`NftablesPolicyArtifactReceipt` certifies static text
    validation ONLY; it never proves live host kernel enforcement.
    """
    validated = revalidate_topology(topology)
    attacker_policy, _ = _resolve_attacker_policy(
        validated,
        allow_any_slot_attacker=allow_any_slot_attacker,
    )
    _check_shell_safety(ruleset)
    expected_table = _table_name(validated)
    chains = _parse_table_and_chains(ruleset, expected_table)

    for required in _REQUIRED_CHAINS:
        if required not in chains:
            raise NftablesValidationError(f"missing required chain {required!r}")

    range_cidr = validated.slot_config.cidr
    bridge = validated.slot_config.bridge_iface
    declared_target_ips = {target.host_ip for target in validated.targets}
    declared_tuples = {
        (target.host_ip, target.protocol, target.port) for target in validated.targets
    }
    seen_forward_targets: set[tuple[str, str, int]] = set()
    seen_output_targets: set[tuple[str, str, int]] = set()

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
            (
                idx
                for idx, rule in enumerate(body)
                if re.search(r"\baccept\b", _strip_quoted_identifiers(rule))
            ),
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

        forward_accept_count = 0
        for rule in body:
            unquoted_rule = _strip_quoted_identifiers(rule)
            if _FORBIDDEN_VERDICT_RE.search(unquoted_rule):
                raise NftablesValidationError(
                    f"forbidden nftables verdict/NAT action in chain {chain_name!r}: {rule!r}"
                )
            if "policy accept" in unquoted_rule:
                raise NftablesValidationError(f"chain {chain_name!r} cannot use policy accept")
            if re.search(r"\baccept\b", unquoted_rule):
                if chain_name == "forward":
                    forward_accept_count += 1
                _validate_accept_rule(
                    chain_name,
                    rule,
                    validated,
                    declared_target_ips,
                    declared_tuples,
                    seen_forward_targets,
                    seen_output_targets,
                )

        if chain_name == "forward" and attacker_policy == "deny_all" and forward_accept_count > 0:
            raise NftablesValidationError(
                "forward chain cannot contain accept rules when attacker_ips is empty "
                "and allow_any_slot_attacker is False"
            )

    missing_output = declared_tuples - seen_output_targets
    if missing_output:
        raise NftablesValidationError(
            f"output chain missing accept rules for declared targets: {sorted(missing_output)}"
        )

    if attacker_policy != "deny_all":
        missing_forward = declared_tuples - seen_forward_targets
        if missing_forward:
            raise NftablesValidationError(
                f"forward chain missing accept rules for declared targets: "
                f"{sorted(missing_forward)}"
            )

    canonical = render_nftables_ruleset(
        validated,
        allow_any_slot_attacker=allow_any_slot_attacker,
    )
    if ruleset != canonical:
        raise NftablesValidationError(
            "ruleset is not byte-identical to the canonical rendering for this topology"
        )

    return NftablesPolicyArtifactReceipt(
        ok=True,
        enforcement_status="static_artifact_only",
        live_kernel_enforced=False,
        attacker_policy=attacker_policy,
        table_name=expected_table,
        bridge_iface=validated.slot_config.bridge_iface,
        range_cidr=range_cidr,
        allowed_target_count=len(declared_tuples),
        allowed_forward_target_count=(0 if attacker_policy == "deny_all" else len(declared_tuples)),
        ruleset_sha256=sha256_text(ruleset),
    )
