# SwarmLab v2 sandbox and policy architecture (pointer)

Status: proposed, not implemented. Nothing under `src/` uses this yet.

The full spec, `SWARMLAB-V2-SANDBOX-POLICY-ARCHITECTURE.md` (2026-12-17, red-team revision), lives in the orchestrator workspace, not in this repo. This page records the decisions that the in-repo policy skeleton depends on, so the skeleton can be reviewed on its own.

## In-repo artifact

[`policies/cedar/`](../../policies/cedar/) contains:

- `swarmlab.cedarschema`: the `SwarmLab` namespace, with actions `egress.connect`, `dns.resolve`, `github.branch_push`, `github.pr_create_draft`, `github.repo_settings_update`, and `steward.invoke`.
- `00-global-invariants.cedar`: forbids G1-G8. These block non-public v4/v6 egress (including `0.0.0.0/8`, `100.64.0.0/10`, ULA, link-local, IPv4-mapped, NAT64, and 6to4), restrict ports to 80/443, keep air-gapped sandboxes from ever egressing, and stop force-push, ref deletion, writes to main/master, workflow edits, and repo-settings changes. They also allow only the two route values and keep `steward.internal` on the Steward route only.
- One permit file per profile: `rlvr-airgap` (no permits), `web-scrape-bulk`, `ci-code-agent`, `ops-autonomous-approved`.
- `tests/cases.json` (47 request -> expected-decision cases) and `check.py`.

Validation: `check.py` with cedarpy 4.12.2 passes schema validation and all 47 cases. Removing the invariants file turns 17 cases red. Neither `cedar-analysis` invariant proofs nor CI are wired in yet. To run the check:

```sh
uv venv /tmp/cedarvenv && uv pip install --python /tmp/cedarvenv/bin/python cedarpy
/tmp/cedarvenv/bin/python -B policies/cedar/check.py
```

## Decisions the skeleton assumes

- **Trusted context only.** A host component fills every entity attribute and context field. Guests never supply them. For example, the push bridge computes `force`, `deletes_ref`, and `touches_github_workflows` from the uploaded bundle.
- **Identity.** Each VM gets a `/30` and a deterministic MAC on its own TAP. A per-TAP `netdev` ingress chain pins source MAC, source IP, and ARP, and drops all IPv6. The sandbox is identified by its guest source IP after redirect.
- **Egress.** TCP 443 and 80 are transparently redirected into node-local Envoy. Envoy reads the SNI on 443 and the `Host` header on 80, and never intercepts TLS. QUIC, all other UDP, and all other TCP are dropped.
- **DNS.** A per-node synthetic stub answers allowed `A` queries with addresses from `198.18.0.0/15`. Routing uses SNI/Host, not the guest's destination IP. The authz shim resolves the name itself and Cedar-checks every resolved address (G1/G2). Envoy dials only the pinned, vetted address. An nftables `output` backstop on Envoy's uid rejects non-public destinations.
- **IPv4-mapped IPv6.** Cedar's `ip()` rejects the dotted `::ffff:a.b.c.d` form, so the shim unwraps these to IPv4 before evaluation. G2 also forbids `::ffff:0:0/96` in hex form.
- **Branch prefix.** `like` patterns are literals, so the `ci-code-agent` branch prefix is fixed at `swarmlab/`. Steward refuses to mint grants with any other prefix.
- **Ordering.** A Cedar Deny is final. A Cedar Allow is necessary but not sufficient: Steward's stateful evaluators (rolling windows, spend caps, manual approval, payload-hash binding) still run after it.
- **Ports.** The v2 egress plane reserves `19100-19119`. `18950/18951` are the run2 swarm router and fleet status ports, and are not reused.
