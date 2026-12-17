// ci-code-agent: package registries on the fast path (TLS only). GitHub is
// reachable only through the Steward route and the trusted push bridge.
@id("P30-ci-egress-fast")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource
)
when
{
  principal.policy_profile == "ci-code-agent" &&
  context.route == "fast" &&
  context.dst_port == 443 &&
  (context.name_source == "tls_sni" || context.name_source == "connect_authority") &&
  resource in principal.egress_groups
};

@id("P30-ci-egress-steward")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"egress.connect",
  resource == SwarmLab::Host::"steward.internal"
)
when
{
  principal.policy_profile == "ci-code-agent" &&
  context.route == "steward"
};

@id("P30-ci-dns")
permit (
  principal is SwarmLab::Sandbox,
  action == SwarmLab::Action::"dns.resolve",
  resource
)
when
{
  context.qtype == "A" && principal.policy_profile == "ci-code-agent" &&
  (resource in principal.egress_groups ||
   resource == SwarmLab::Host::"steward.internal")
};

// Push and draft-PR only to the scoped repo and only under swarmlab/.
// Cedar `like` patterns are literals, so the prefix is fixed per profile.
// Steward refuses to mint a ci-code-agent grant whose branch_prefix is not
// exactly "swarmlab/".
@id("P30-ci-git")
permit (
  principal is SwarmLab::Sandbox,
  action in
    [SwarmLab::Action::"github.branch_push",
     SwarmLab::Action::"github.pr_create_draft"],
  resource
)
when
{
  principal.policy_profile == "ci-code-agent" &&
  principal has scoped_repo &&
  resource.full_name == principal.scoped_repo &&
  context.branch != "swarmlab/" && !(context.branch like "*..*") &&
  context.branch like "swarmlab/*"
};
