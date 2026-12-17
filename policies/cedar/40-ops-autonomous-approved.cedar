// ops-autonomous-approved: all egress is denied except steward.internal, and
// every action is a Steward capability. A Cedar Allow here is necessary but
// not sufficient. Steward's budget windows, payload-hash binding, and manual
// approval (202 pending_approval) still apply after it.
@id("P40-ops-egress-steward")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource == SwarmLab::Host::"steward.internal"
)
when
{
  principal.policy_profile == "ops-autonomous-approved" &&
  context.route == "steward"
};

@id("P40-ops-dns")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"dns.resolve",
  resource == SwarmLab::Host::"steward.internal"
)
when { context.qtype == "A" && principal.policy_profile == "ops-autonomous-approved" };

@id("P40-ops-invoke")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"steward.invoke",
  resource
)
when
{
  principal.policy_profile == "ops-autonomous-approved" &&
  resource in principal.capabilities &&
  context.payload_sha256 != ""
};
