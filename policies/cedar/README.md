# Cedar verification and trusted inputs

Run `uv run --frozen python -B policies/cedar/check.py` from the repo root.
The full pytest gate runs the same checker with locked cedarpy. Each tagged
case must deny even with a universal permit, then allow when only its named
forbid is removed. Neither pass accepts diagnostic errors.

The shim must require a clean Allow: NoDecision, missing entities, malformed
requests and any evaluation errors mean Deny, even alongside a permit.
Only fixtures marked `fail_closed` expect errors or NoDecision.

- On fast egress, `dst_ip` is the pinned upstream. For `steward.internal`
  the trusted proxy binds the Steward route to local Envoy listener 19103.
  The fixtures use fixed `93.184.215.14` as a schema placeholder only, never
  a dial target. Port 443 is the logical service port. Do not pass a synthetic
  DNS answer or TAP address as the upstream: G1 blocks both by design.
- Witness replay uses an `rlvr-airgap` sandbox with no network access. Any
  subsequent publication uses a separate control-plane principal.
- The bridge must validate `branch` as a normalized short Git branch name
  before push or draft PR authorization. Reject full refs, traversal and
  empty suffixes. The CI grant requires `swarmlab/` plus a branch suffix.
- DNS permits only A queries. G9 requires a known hostname source; CI fast
  egress accepts only TLS SNI or CONNECT authority.
