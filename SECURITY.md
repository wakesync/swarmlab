# Security Policy

## Threat Model

SwarmLab assumes that every agent-generated patch, tool invocation, and research attempt is untrusted until verified by the independent Witness inside an isolated sandbox.

- **Patch Guard (`swarmlab.sandbox.patch_guard`):** Rejects path traversal, absolute paths, symlink escapes, binary payloads, and edits to frozen verifier or oracle paths before any code executes.
- **Sandbox Labeling:** Only audited microVM isolation (`openswarm_firecracker`, delegating to `dmarzzz/OpenSwarm`) may record `security_acceptance=True`. Local process and Docker runs are explicitly tagged `security_acceptance=False` and must never be represented as hostile-code containment.
- **No Credential Injection:** Model provider keys stay outside guest execution environments and are never written to receipts, trajectories, or ledger files.
- **Public Hygiene:** Deterministic CI checks reject secrets, private proxy endpoints, and local host paths before merge.

## Reporting a Vulnerability

Please open a GitHub Security Advisory on `wakesync/swarmlab` rather than filing a public issue for sandbox escapes, Witness forgery, or credential leaks.
