// web-scrape-bulk: hosts allowlisted by the lease, on 80/443, fast path only.
@id("P20-scrape-egress")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when
{
  principal.policy_profile == "web-scrape-bulk" &&
  context.route == "fast" &&
  resource in principal.egress_groups
};

@id("P20-scrape-dns")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"dns.resolve",
  resource
)
when
{
  context.qtype == "A" && principal.policy_profile == "web-scrape-bulk" &&
  resource in principal.egress_groups
};
