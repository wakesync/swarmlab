// Global invariants. forbid always overrides permit, so these hold for every
// profile no matter what a later file permits.

// G1. No egress to non-public IPv4 space. This list must stay a superset of
// the nftables @no_egress_v4 backstop set (spec section 4.3).
@id("G1-no-private-v4")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when
{
  context.dst_ip.isIpv4() &&
  (context.dst_ip.isInRange(ip("0.0.0.0/8")) ||
   context.dst_ip.isInRange(ip("10.0.0.0/8")) ||
   context.dst_ip.isInRange(ip("100.64.0.0/10")) ||
   context.dst_ip.isInRange(ip("127.0.0.0/8")) ||
   context.dst_ip.isInRange(ip("169.254.0.0/16")) ||
   context.dst_ip.isInRange(ip("172.16.0.0/12")) ||
   context.dst_ip.isInRange(ip("192.0.0.0/24")) ||
   context.dst_ip.isInRange(ip("192.0.2.0/24")) ||
   context.dst_ip.isInRange(ip("192.88.99.0/24")) ||
   context.dst_ip.isInRange(ip("192.168.0.0/16")) ||
   context.dst_ip.isInRange(ip("198.18.0.0/15")) ||
   context.dst_ip.isInRange(ip("198.51.100.0/24")) ||
   context.dst_ip.isInRange(ip("203.0.113.0/24")) ||
   context.dst_ip.isInRange(ip("224.0.0.0/4")) ||
   context.dst_ip.isInRange(ip("240.0.0.0/4")))
};
// Notes on G1: 10/8 covers WireGuard 10.77.0.0/24 and the TAP pool
// 10.200.0.0/16. 100.64/10 covers Tailscale CGNAT. 169.254/16 covers the
// metadata endpoint. 198.18/15 is also the synthetic DNS answer range, so a
// guest can never make Envoy dial a synthetic address.

// G2. No egress to non-public IPv6 space. Guests are IPv4-only, but Envoy may
// dial AAAA upstreams.
@id("G2-no-private-v6")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when
{
  context.dst_ip.isIpv6() &&
  (context.dst_ip.isInRange(ip("::/96")) ||
   context.dst_ip.isInRange(ip("::1/128")) ||
   context.dst_ip.isInRange(ip("::ffff:0:0/96")) ||
   context.dst_ip.isInRange(ip("64:ff9b::/96")) ||
   context.dst_ip.isInRange(ip("64:ff9b:1::/48")) ||
   context.dst_ip.isInRange(ip("100::/64")) ||
   context.dst_ip.isInRange(ip("2001::/32")) ||
   context.dst_ip.isInRange(ip("2001:db8::/32")) ||
   context.dst_ip.isInRange(ip("2002::/16")) ||
   context.dst_ip.isInRange(ip("fc00::/7")) ||
   context.dst_ip.isInRange(ip("fe80::/10")) ||
   context.dst_ip.isInRange(ip("fec0::/10")) ||
   context.dst_ip.isInRange(ip("ff00::/8")))
};
// Notes on G2: ::/96 covers unspecified and deprecated IPv4-compatible
// addresses. ::ffff:0:0/96 is IPv4-mapped (belt and braces: the shim unwraps
// these to IPv4 first). 64:ff9b::/96 and 64:ff9b:1::/48 are NAT64, 2001::/32
// is Teredo, and 2002::/16 is 6to4. All of them embed arbitrary IPv4.
// fc00::/7 is ULA and includes Tailscale fd7a:115c:a1e0::/48.

// G3. Only 443, and 80 where a profile allows it. Raw TCP with no
// attributable hostname never reaches policy because nftables drops it.
@id("G3-ports")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when { context.dst_port != 443 && context.dst_port != 80 };

// G4. The air-gapped profile cannot perform any action. It has no TAP at all,
// and this is the policy-level statement of the same invariant.
@id("G4-airgap-no-egress")
forbid (
  principal is SwarmLab::Sandbox,
  action,
  resource
)
when { principal.policy_profile == "rlvr-airgap" };

// G5. No sandbox ever force-pushes, deletes refs, writes the default branch,
// or edits CI workflows.
@id("G5-git-hard-limits")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"github.branch_push",
  resource
)
when
{
  context.force ||
  context.deletes_ref ||
  context.touches_github_workflows ||
  context.branch == "main" ||
  context.branch == "master" ||
  context.branch like "refs/*" ||
  context.branch like "*..*" ||
  context.branch == "swarmlab/"
};

// G6. No sandbox ever changes repository settings.
@id("G6-no-repo-settings")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"github.repo_settings_update",
  resource
);

// G7. The route is one of exactly two values.
@id("G7-route-values")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when { context.route != "fast" && context.route != "steward" };

// G8. steward.internal is reachable only on the steward route. It is never
// on the fast path, so credentialed calls cannot leak out of the Steward bridge.
@id("G8-steward-host-route")
forbid (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when { (context.route == "steward") != (resource == SwarmLab::Host::"steward.internal") };

// G9. Require a known hostname attribution mechanism.
@id("G9-name-source")
forbid (principal is SwarmLab::Sandbox, action == SwarmLab::Action::"egress.connect", resource)
unless { ["tls_sni", "connect_authority", "http_host"].contains(context.name_source) };
