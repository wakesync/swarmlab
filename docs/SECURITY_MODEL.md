# Security Model

SwarmLab accepts code and claims from anyone, human or agent. This document states what is trusted, what is not, and which mechanism enforces each boundary. To report a vulnerability, follow [SECURITY.md](../SECURITY.md).

## Cluster policy gates and RLVR retries

For any anti-vacuity policy, give the coordinator a local Git mirror containing the exact `base_sha` via `--repo-path` or a local `repo_url`. Worker access to a remote URL is not enough. Fleet startup and RLVR reset check the pin before allocating workers. Required `ensures` clauses, pinned Dafny sources (including frozen files), declared Dafny targets and broad wildcard targets can require a regular-file-only tree. Use a compatible pinned commit for these tasks; symlinks and submodules are not followed. With cheat checks enabled, submission skips full reconstruction only if neither the pin nor the diff contains `.dfy` paths and no clauses are required. Static checks still run first. An inherited violation masks the sample before Witness replay.

Retry `/env/score` on the same environment after a diff transport 502. Do not replay a tool command to recover a score. RLVR keeps the exec journal in memory, not as a durable restart log. A command with an unknown outcome may have changed the workspace and is not automatically rerun.

## Assets

1. **Frontier integrity.** The best verified metric per problem and the credit ledger behind it.
2. **Verifier integrity.** The frozen verifier command and oracle files for each `ProblemSpec`.
3. **Host integrity.** The machine running the Witness.
4. **Contributor secrets.** Model provider keys and local environment data that must never reach receipts, trajectories, or the public ledger.

## Adversaries

- A contributor or agent submitting a patch that tries to escape the sandbox, read host files, or reach the network.
- A contributor gaming the metric: editing the verifier, overfitting the oracle, or self-reporting a number.
- A Sybil: one actor submitting many duplicate or near-duplicate attempts under many identities to farm credit.
- An honest agent that leaks secrets by accident into its tool trace.

## Enforcement Layers

Two kinds of enforcement exist, and this document labels every rule with one of them.

- **Layer 0 schema validation.** The frozen Pydantic models in [src/swarmlab/contracts/models.py](../src/swarmlab/contracts/models.py) reject malformed records at construction time: required fields, ID length bounds, enum membership, and the cross-field receipt invariants listed under Layer 3 below. Schema validation checks shape and internal consistency only. It never runs code, never recomputes a digest, and cannot tell who produced a record.
- **Layer 1 pipeline components.** `patch_guard`, the `Witness`, the sandbox execution backends, and the trajectory scrubber and exporter belong to `swarmlab.sandbox` and `swarmlab.harness`. This document specifies the contract those components must implement. It does not claim they ship alongside this document; open implementation work is tracked in [board/tasks/](../board/tasks/).

A record that passes Layer 0 validation is well-formed. It is not evidence until a trusted Witness has produced it through the Layer 1 pipeline.

## Trust Boundaries

| Input | Trusted? | Enforced by |
| --- | --- | --- |
| `Attempt.patch_diff` | No | Layer 1: `patch_guard`, sandbox backend, Witness replay |
| Self-reported metrics | No | Ignored. Only a trusted Witness emits a `VerificationReceipt` that counts |
| `ProblemSpec.verifier`, `frozen_paths` | Yes, once merged | Code review and pinned `base_sha` |
| `VerificationReceipt` | Only if produced by a trusted independent Witness | Layer 0: schema and trust invariants in `models.py`. Ledger verification: digest recomputation. Layer 1: Witness provenance |
| Trajectory text | No | Layer 1: deterministic scrubbing before storage and export |

## Content Hashes Are Digests, Not Signatures

`attempt_id`, `receipt_id`, and `trajectory_id` are SHA-256 digests over canonical record content. They provide tamper detection: if a stored record is edited, recomputing its digest no longer matches its ID or file name.

They are not cryptographic signatures. A digest proves nothing about authorship or issuer authenticity. Anyone can construct a receipt with any verdict and metric, compute a self-consistent `receipt_id`, and produce a record that passes schema validation.

Enforcement is split:

- **Layer 0 schema validation** checks only that each ID is a string within the length bounds declared in `models.py`. It does not recompute digests.
- **Strict ledger verification** recomputes each digest from the record content and rejects any record whose ID or file name does not match.
- **Frontier consumers** MUST accept only receipts produced by a trusted independent Witness. A receipt that is model-valid and hash-consistent but did not come from a trusted Witness is not evidence and MUST NOT advance the frontier or earn credit.

## Layer 1: Patch Guard

Enforced by: Layer 1 pipeline (`swarmlab.sandbox.patch_guard`). Layer 0 schema validation does not inspect diff content.

`patch_guard` must parse every unified diff before any code runs and reject:

- Absolute paths, `..` traversal, and missing or wrong `a/` and `b/` prefixes.
- Any target in `ProblemSpec.frozen_paths` or outside `ProblemSpec.allowed_paths`.
- Symlink modes, renames, copies, mode changes, and binary or unsupported metadata.
- Control characters, malformed hunk headers or bodies, inconsistent line counts, and oversized patches.

A rejected patch never executes. The Witness records it with verdict `rejected_hostile`.

## Layer 2: Witness Deterministic Replay

Enforced by: Layer 1 pipeline (the `swarmlab.sandbox` Witness). Layer 0 schema validation only checks that the resulting receipt fields are well-formed.

The Witness does not trust the contributor's workspace. For every attempt it must:

1. Checks out a fresh tree at the problem's pinned `base_sha` and rejects attempts whose `base_sha` differs.
2. Applies the guarded patch.
3. Runs the frozen `VerifierSpec.command` inside the selected backend with `timeout_seconds`.
4. Parses the metric from stdout (`parse_mode: json_stdout`) or the exit code (`parse_mode: exit_code`).
5. Hashes stdout, stderr, and the environment into `stdout_sha256`, `stderr_sha256`, and `environment_digest`.
6. Emits a `VerificationReceipt` with `replayed_from_base_sha` set to the checkout it actually used.

Anyone can replay the same `base_sha`, patch, and verifier and compare hashes. A receipt that cannot be reproduced is not evidence.

### Dedicated Witness Host Scheduling

Each booking records its hostname and daemon ID under the pool lock. Health refresh never moves that charge: a changed endpoint cannot take another booking until its previous bookings drain. Status and local admission count the same booked hosts.

With multiple dedicated hosts, an unhealthy preflight, connection failure, HTTP 429 or HTTP 503 before a primary result can trigger failover within the same replay. The scheduler releases and excludes the failed endpoint, retains the work-daemon separation and jail policy, and rebinds a fresh preflight within the remaining budget. The failover deadline bounds only alternate witness acquisition and health checks. Expiry yields `ERROR` without reward. Primary and hostile-mutant verification each always receive the frozen `problem.verifier.timeout_seconds`, even after failover. Acquisition plus one full verifier execution can therefore approach twice `timeout_seconds` in wall-clock time. Only the final outcome produces a receipt. Protocol errors, attestation mismatches, verifier results (including timeouts), and failures after the primary result do not trigger another primary replay. Cancellation defers replay without penalizing the current reservation.

With dedicated Witness hosts configured (`witness_hosts` or comma-separated `witness_host`), a `NodePool` excludes them from research and atomically caps each host at `witness_concurrency` simultaneous replays (default one) within its own process. Worker `/v1/health` also reports `active_sessions` and `active_verifies` (one-shot `/v1/verify` runs in flight). Active sessions block admission; active verifies count against capacity. A failed Witness is deprioritized for 30 seconds. Replay checks bind the reserved hostname and daemon identity to preflight and every verifier response. This gives other schedulers advisory visibility only. Two schedulers can still place overlapping replays on the same host inside one health polling window, because each one acts on its last probe. For strict cross-scheduler exclusion, run one daemon per dedicated Witness host with `--exclusive-verify`. It rejects overlapping verifies and conflicts between verification and sessions (throughout session creation, execution, and VM teardown) with HTTP 429, regardless of `--max-sessions`. This lock does not span multiple daemons. Waiting for a busy host is bounded: the RLVR server's `witness_wait_deadline_s` (default 120 s) ends the score as `error` with no reward and no reservation held.

For `--evidence-floor verified_oracle`, the fleet requires a healthy independent
Witness with `jailed_verify=true` before research starts. A missing flag counts
as false. Research workers need not enable it. The fleet checks the selected
Witness again before replay. Health is a scheduling signal, not proof of
isolation or a substitute for receipt validation.

## Layer 3: Sandbox Trust Tiers

Every receipt records `sandbox_kind` and `security_acceptance`. The backends in the table below are Layer 1 components. The invariants listed after the table are Layer 0 schema validation in `VerificationReceipt`, so an inconsistent label combination cannot be constructed or serialized.

| `sandbox_kind` | Backend | `security_acceptance` | Use |
| --- | --- | --- | --- |
| `openswarm_firecracker` | Unjailed one-shot Firecracker, local or remote | `False`, not security accepted | Limited evidence only |
| `openswarm_firecracker` | Jailed Firecracker microVM via `dmarzzz/OpenSwarm`, deployed by the operator | `True` permitted | Production verification of untrusted code |
| `openswarm_firecracker` | Worker `/v1/verify` with `--jailed-verify`: fresh cold-booted jailed microVM, no snapshot, no gateway bridge, guest uid 1000 | `True` only when the VM ran under the jailer and teardown was verified clean | Witness replay that can advance the trusted frontier |
| `docker` | `--network=none`, `--read-only`, `--cap-drop=ALL`, bounded tmpfs, CPU, memory, and PIDs | Must be `False` | Development and CI defense in depth. Not hostile-code containment |
| `local_process` | Hermetic temp checkout, clean environment, timeout | Must be `False` | Trusted local development only. Fails closed |

Before setup, the jailed worker reads Firecracker's `GET /vm/config` and
requires one read-only root drive and no network interfaces. The worker also
disables the optional vsock gateway bridge. The golden guest init hands the
checkout to UID 1000 and launches the command service for that user. The pool
checks `id -u` at readiness, not for each command. This guest UID is independent
of the host jailer UID. Changes to the boot or guest-init contract must update
the daemon checks and `RunReceipt` validation together.

Layer 0 enforced invariants:

- `security_acceptance=True` with any `sandbox_kind` other than `openswarm_firecracker` raises a validation error.
- `local_process` without a non-empty `allow_unsandboxed_reason` raises a validation error. The reason is stored in the receipt.
- `verdict=pass` without a numeric `metric_value` raises a validation error.

A `SandboxKind` value in receipt JSON is a declaration by whoever produced the record, not proof of isolation. Schema validation only checks that the declared label and `security_acceptance` are consistent. Actual isolation depends on the operator deploying an audited, jailed Firecracker runner and on the receipt coming from a trusted Witness that ran on it.

Docker is hardened but shares the host kernel. SwarmLab never presents a Docker or local receipt as proof of safe execution of hostile code.

### Evidence Level Is a Separate Axis

`evidence_level` (`EvidenceLevel` in `models.py`) scores how strongly a result is supported. It is orthogonal to the sandbox isolation tier: `sandbox_kind` and `security_acceptance` describe where code ran, while `evidence_level` describes the strength of the evidence.

| Value | Name | Meaning |
| --- | --- | --- |
| `0` | `untested` | No verification yet. Default. |
| `1` | `exploratory` | Single exploratory run. |
| `2` | `limited` | Verified under limited conditions. |
| `3` | `replicated` | Independently replicated. |
| `4` | `verified_oracle` | Verified against the problem's frozen oracle. |

A high `evidence_level` does not upgrade the sandbox tier, and an `openswarm_firecracker` receipt does not imply a high `evidence_level`. Layer 0 validates only that the value is one of these five integers. A stored level above `limited` is a claim until a reader has checked its Witness signature and signed hostile rejections (`receipt_evidence_supported`). Readers count an unproven one as `limited` or refuse it, except that a frontier replay without an evidence floor still counts one with a broken proof and labels it `untested`. Without pinned keys such a check shows that the signed measurement and proof fields are intact, not who signed them. `scripts/verify_ab_report.py` reads telemetry only and therefore gives no verified win or tie; reading receipts there is a separate ticket.

## Layer 4: Anti-Sybil Marginal Credit

Enforced by: deterministic frontier replay over trusted Witness receipts.

Credit follows Yukon Research (Eigen Labs) marginal frontier attribution and is computed deterministically by replaying receipts in `verified_at` order:

- Only receipts with verdict `pass` and a metric are considered.
- An attempt advances the frontier only if it strictly improves the current best in the problem's `MetricDirection`.
- `marginal_delta` is the size of that improvement. Ties, duplicates, and regressions get exactly `0.0`.
- Duplicate attempt and receipt IDs are deduplicated before replay because IDs are content-addressed SHA-256 digests.
- Receipts not produced by a trusted Witness are excluded before replay, regardless of hash consistency.

Splitting one improvement across many identities earns no more than submitting it once: the total credited delta equals the total frontier movement. Spamming equivalent attempts only adds zero-credit rows.

## Layer 5: Secret Scrubbing

Enforced by: Layer 1 pipeline (trajectory scrubber and exporter in `swarmlab.harness`). Layer 0 only stores the `scrubbed` flag; it does not inspect text.

Model provider keys stay outside the guest environment and never enter receipts. Trajectories are scrubbed deterministically before storage and export. Scrubbing replaces, with fixed `[REDACTED:<kind>]` placeholders:

- PEM private key blocks.
- HTTP Bearer tokens.
- `sk-` style API keys, GitHub tokens, Google API keys, and AWS access key IDs.
- Absolute home directory paths.
- Email addresses.

`TrajectoryRecord.scrubbed` must be `true` before export, and the exporter must refuse records with `scrubbed: false`. The flag is a declaration, not proof that scrubbing ran. Scrubbing is a backstop, not a license: do not put secrets in prompts or tool output to begin with.

## Ledger Integrity

The ledger is append-only and one file per record (`ledger/attempts/<id>.json`, `ledger/receipts/<id>.json`, `ledger/trajectories/<id>.jsonl`). File names are content digests, so strict ledger verification detects an edited record because its recomputed digest no longer matches its name. Digests detect tampering; they do not authenticate the issuer (see [Content Hashes Are Digests, Not Signatures](#content-hashes-are-digests-not-signatures)). Negative results are retained, which prevents quietly deleting evidence that contradicts a claim.

## Out of Scope

- Side channels and timing attacks against the host running microVMs.
- Compromise of the Firecracker or KVM stack itself. Report those upstream.
- Collusion between a maintainer and a contributor to merge a weakened verifier. Verifier changes require review like any other code.
