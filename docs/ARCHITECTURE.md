# SwarmLab Architecture

## First-Principles Problem

Independent researchers and small labs cannot match frontier labs by buying more centralized API quota. They can compete by combining:

1. **Mechanical verification** so correctness does not bottleneck on human or LLM review.
2. **Multiplayer BYO-compute / BYO-subscription participation** so many independent humans and agents push a shared public frontier with anti-Sybil marginal credit.
3. **Trajectory capture by default** so every token spent exploring, verifying, failing, or rescuing feeds future RLVR/GRPO and LoRA training runs (from cloud bursts to dedicated multi-GPU nodes).

## Four-Layer Architecture

### Layer 0: Contracts, Content-Addressed Ledger, Invariants, and Frontier Math (`swarmlab.contracts`)
- Frozen Pydantic v2 models with strict validation at construction time.
- Domain-separated content-addressed SHA-256 identifiers for attempts, receipts, and trajectories.
- Append-only one-file-per-record layout (`ledger/attempts/`, `ledger/receipts/`, `ledger/trajectories/`) so concurrent agent PRs do not conflict.
- Layer 0 ledger invariant auditor (`check_ledger_invariants`) checking content hashes, referential integrity, evidence ceilings, acyclic lineage, and `REPLAY_MUTANT` frontier consistency.
- Yukon-style anti-Sybil marginal frontier-delta attribution: credit accrues strictly when a verified attempt strictly improves on the prior frontier. Duplicate, equivalent, or regressing attempts earn `0.0` credit.
- 0-4 evidence scoring rubric adapted from `dmarzzz/swarm-dynamics-lab`.
- **Constraint:** Zero subprocess calls and zero network I/O.

### Layer 1A: Sandbox, Anti-Vacuity Gate, and Independent Witness (`swarmlab.sandbox`)
- `patch_guard`: parses unified diffs and enforces strict path allowlists, frozen verifier denylists, and anti-traversal / anti-symlink checks before execution.
- `anti_vacuity`: Surface B static AST/spec-binding checks and Surface C hostile-mutant verification; bypasses resolve to `Verdict.REJECTED_VACUOUS`.
- `ExecutionBackend` protocol with explicit trust labeling adapted from `dmarzzz/OpenSwarm`:
  - `OpenSwarmBackend`: delegates to jailed Firecracker microVMs + Witness replay (`security_acceptance=True`, only tier eligible for `EvidenceLevel.VERIFIED_ORACLE`).
  - `DockerBackend`: `--network=none`, `--read-only`, `--cap-drop=ALL`, bounded tmpfs/CPU/memory/PIDs (`security_acceptance=False`).
  - `LocalProcessBackend`: hermetic temp checkout + clean env + timeout (`security_acceptance=False`, fails closed without `allow_unsandboxed_reason`).
- `Witness`: checks out pinned `base_sha`, verifies patch boundaries, runs the frozen verifier command and hostile mutants, hashes stdout/stderr/environment, and emits a tamper-evident `VerificationReceipt`.

### Layer 1B: Model-Agnostic Research Harness and Trajectory Flywheel (`swarmlab.harness`)
- `ModelAdapter` protocol: completely provider-agnostic. Supports any OpenAI-compatible endpoint (local vLLM/SGLang on multi-GPU nodes or hosted APIs), external CLI coding agents (BYO-sub mode), and scripted mock adapters for deterministic CI.
- `ResearchLoop`: autonomous `autoresearch` / Yukon cycle with bounded K-turn verifier-in-the-loop repair and monotonic frontier promotion; retains negative results.
- `TrajectoryStore` & `TrajectoryExporter`: deterministic secret scrubbing + JSONL export for RLVR/GRPO, DPO preference pairs, and SFT training.
- `TaskBoard`: git-native YAML task board (`board/tasks/`) for multi-agent coordination.

### Layer 2: Problem Adapters, Cluster Orchestration, and Read-Only Dashboard (`swarmlab.adapters`, `swarmlab.cluster`, `swarmlab.dashboard`)
- `swarmlab.adapters.flashprove`: anchored to `wakesync/flashprove` (`research/results.yaml` schema v1, deterministic CPU verification oracles, content-addressed `problems/flashprove/lock.json`).
- `swarmlab.cluster`: bare-metal Firecracker cluster configuration, host-side inference gateway with per-slot token budgets and egress controls, and multi-node coordinator.
- `swarmlab.dashboard`: read-only telemetry server and UI (zero subprocess/sandbox imports).
- `swarmlab.cluster.fleet_runner`: 24/7 or bounded dispatcher of `swarmlab.harness.live_agent.LiveMicroVMAgent` rollouts over worker daemons. Sessions run on the least-loaded healthy node. Witness capacity is reserved on a healthy daemon whose per-process `daemon_id` (from `/v1/health`, `/v1/sessions` and `/v1/verify`) differs from the work session daemon, on a different host whenever one is healthy; URLs that report the same `daemon_id` are aliases and never count as independent. With no independent daemon the episode is deferred (`allow_same_node_witness` is a single-node debug override capped at `LIMITED` without security acceptance). `swarmlab.cluster.live_gate.PatchGuardGate` runs `patch_guard` before replay. Dafny Surface B checks inspect both the diff and the patched files in a disposable Git index. The coordinator needs the pinned local mirror (`--repo-path` or a local problem path); reconstruction failure is an infrastructure error. The live agent never imports `swarmlab.sandbox`.
- Live Witness receipts certify the executed daemon envelope, not the requested parameters: the primary replay and every Surface C hostile replay must report the pinned `base_sha` (equal to the session diff base), `patch_sha256` of the exact submitted patch bytes, `verify_cmd_sha256`, a non-empty `environment_digest` (persisted in the receipt), the expected Witness `daemon_id`, and isolation flags in `runner_receipt`. Any mismatch or old-shape reply is `ERROR` with `security_acceptance=False`. Frontier hints and positive learning rewards require security-accepted receipts at or above the evidence floor; shared hint prose is neutralized and fenced as untrusted.
- Live USD budgets reserve an upper bound before every paid call: the full serialized wire request (one token per byte plus framing) and the `max_tokens` ceiling at a verified per-model price (`--price MODEL=IN,OUT`; unknown paid models fail closed). Zero, missing or incomplete usage on a paid route, malformed replies, timeouts and dropped connections hold the reservation as spent; only explicit free routes settle at `$0`.
- `LiveMicroVMAgent` keeps an append-only exec journal (`exec_started` before `/v1/sessions/{id}/exec`, `exec_completed` after). An interrupted command is recorded as `exec_unknown`, reported to the model as `unknown`, and never re-executed.
- `swarmlab.rlvr`: HTTP RLVR environment server and stdlib client that expose the same microVM sessions and Witness reward to external `verl` / `prime-rl` trainers. `/env/reset` reserves work and independent Witness capacity together, returning `503` if unavailable. `/env/score` returns `reward` and `learning_reward` against the fixed task baseline, never against earlier rollouts. Order-dependent ledger credit (`info.frontier_reward`, `info.marginal_delta`, `info.promoted`) is metadata only. Drop samples with `trainable: false` and null reward, including transport and attestation failures. `max_envs` covers live and pending environments (slots are reserved before VM allocation and held through remote delete). The RLVR server and the fleet status/SSE server refuse non-loopback binds without a bearer token and bound concurrent connections.
- `swarmlab.telemetry`: domain-agnostic SwarmEvent v1 firehose. `TelemetryStore` (SQLite WAL, strict per-run monotonic `seq`), a fail-closed scrubber with `full` / `summary_only` export projection, a deterministic gzip chunk + keyframe flusher whose `manifest.json` is written last and binds every chunk/keyframe SHA-256 (`swarmlab telemetry flush|verify`), a stdlib SigV4 Cloudflare R2 publisher (immutable objects first, short-TTL manifest last), and an OpenSwarm public-export importer (`swarmlab telemetry import-openswarm`). Imported bundles carry `source_runtime=openswarm_native` and an explicit note that public exports drive DVR playback only and are not OpenSwarm Witness replay evidence. Use the **public `run_id` returned by flush/import** to verify or publish the bundle: summary export maps free-form run and entity identifiers to opaque hashes. WAL imports commit the source runtime and fixed attestation with the events. Flushing a legacy run with no provenance fails closed; re-import from the sealed source rather than guessing its runtime. The publisher accepts HTTPS R2 account origins by default; custom DNS hosts require both an explicit allowlist and opt-in. Network imports are confined to `r2_publisher.py`; telemetry may import only its own layer and contracts within SwarmLab.
- `swarmlab.dashboard.static_export`: deterministic, zero-CDN static frontier explorer built from a verified `LedgerStore` (`scripts/build_frontier_site.py --ledger <dir> --out <dir> --verify`). Fails closed on ledger invariant, determinism, or leak-scan failure; emits an exporter-owned SHA-256 `manifest.json` and byte-identical rebuilds. Publishes by staging in a sibling directory and switching into place via a single atomic directory exchange (`renameat2` `RENAME_EXCHANGE` on Linux / `renamex_np` `RENAME_SWAP` on macOS) so readers never observe an absent output path, and only replaces an output directory that is empty or a complete, clean prior bundle; `--verify-only` re-checks a deployed bundle without writing. Shows both trust tiers: all receipts, and a verified oracle tier that admits a receipt only when it is a PASS with `security_acceptance=True` and `evidence_level == VERIFIED_ORACLE` (E4). A security-accepted receipt at a lower evidence level (for example `LIMITED`, E2) is excluded from that tier's rows, points, frontier and credit. The E4 KPI counts attempts with at least one such receipt and reads the same in both tiers. The bundle carries one `schema_version` (currently 2) across `frontier.json`, the manifest and the viewer, `index.html` loads `explorer.js?v=<schema>-<hash>` to defeat stale caches, the exporter and `--verify-only` reject mixed-version bundles, and the viewer refuses any other data version with a re-export or hard-refresh message instead of rendering partially. It also shows per-contributor and per-model-family marginal credit with zero-credit passes, and every negative verdict.

### Layer 3: Thin CLI and Deterministic Gate Runner (`swarmlab.cli`, `scripts/gate.py`)
- Thin command-line interface exposing `doctor`, `frontier`, `verify`, `replay`, `board`, `export-trajectories`, `import-flashprove`, and `step` (`propose`, `guard`, `witness`, `record` JSON stdio protocol for `.smithers/workflows/research-loop.ts`).
- `scripts/gate.py`: hashes `src/`, `tests/`, `scripts/`, and root manifests before and after every gate run, refuses unexpected mutations or bytecode in source directories, delegates step caching to `.smithers/gate-runner.ts` (with `--no-smithers` Python fallback), and writes JSON receipts to `.runs/gates/`.

## Private round recovery (offline Slice 7A)

`cluster.resume.RoundJournal` is a host-side SQLite WAL journal for one run. Use one connection per coordinator thread. Reserve a cost ceiling before dispatch; `stage` checks the turn identity, response hash, guarded text delta, resulting workspace hash and pinned file-digest verdict. Alternatively, record a terminal refusal, budget exhaustion or failure without fabricating a completion. Only `seal` publishes board posts, verdicts and frontier changes, in agent-ID order in one transaction. A staged turn survives a crash without becoming visible in the next round's inputs until the barrier seals. Reserved but unfinished slots stay pending. Accounting covers the host's declared micro-unit ceilings and settled costs, not independently verified provider invoices.

`cluster.recovery_bundle.export_checkpoint(journal, directory)` writes **private** compressed patches, event chunks, a barrier snapshot and an immutable digest-named manifest. `manifest.json` is the atomic latest pointer. Keep the entire directory in access-controlled storage, separate from public DVR data: responses, board drafts and workspace bytes are not redacted. The public flusher and publisher do not accept journal events or a private manifest. Transfer the directory privately before running:

```sh
swarmlab verify --bundle checkpoint --replay-oracle
swarmlab resume --run-id example --bundle checkpoint --dry-run
swarmlab resume --run-id example --bundle checkpoint
swarmlab resume --run-id example
```

Verification replays sealed history and the staged tail in disposable storage without inference. Restore installs the journal in `.runs/resume/example` only after validation and never overwrites an existing journal. To pin a generation, supply `checkpoint/manifests/<trusted-sha256>.json`: self-hashes alone do not authenticate the producer or prove freshness. The offline oracle checks a file digest in a `work/` text tree. It runs no bundle commands and does not produce a Witness receipt.

For non-streaming `POST /v1/chat/completions`, supply one 64-hex `Idempotency-Key` or `X-SwarmLab-Turn-Key`. A retry within the same token's replay window returns the completed body; a conflicting payload gets `409`, an in-flight duplicate gets `425`, and a recently evicted response gets `410` rather than another upstream call. Each slot has its own share of the entry, byte and in-flight budgets, including across token rotations. With the default 1024 tracked slots, each gets 16 completed replies (512 KiB total), four in-flight keys and 64 eviction fingerprints. Across all 1024 slots, the worst-case retained reply bodies and headers total 512 MiB, excluding Python object and index overhead. A complete reply too large for its slot returns `502` on the initial call and leaves a fingerprint, so a replay gets `410` without another upstream charge. Fingerprints expire after one hour or when their slot's window fills. A forgotten key is admitted as new; consult the durable journal before retrying outside the window. Reuse the same slot token on worker respawn to retain replay identity. Backend generations fence late responses after retirement.

Gateway-backed fleets: set `FleetConfig.gateway` to a `cluster.gateway_lease.GatewayRoute` that wraps the host-side `InferenceGatewayServer`. Each episode then leases its worker's own gateway slot (`fleet-<worker slot>`) before node capacity is reserved. The lease re-arms that slot's deadline, token counters and accounting epoch, and it is released on every exit path. Each request sends the slot token plus `X-SwarmLab-Turn-Key = sha256(["swarmlab-turn-key/v1", run_id, episode_id, turn])` and `X-SwarmLab-Attempt-Id = episode_id`. The turn index advances only after a successful completion. An ambiguous transport failure is retried with the same key, so the gateway replays the completed reply instead of making another upstream call. A busy slot defers the episode. Without `gateway`, fleets talk to their direct endpoint exactly as before. The cache lives in gateway memory: this does not promise provider-side exactly-once billing after an ambiguous transport failure or a gateway restart. This slice does not provision cloud instances, fetch checkpoints from a URL, or attest GPU hardware.

## Playbooks

Scoped operational playbooks routed from [AGENTS.md](../AGENTS.md):

- [docs/playbooks/research-attempt.md](playbooks/research-attempt.md)
- [docs/playbooks/adapter-build.md](playbooks/adapter-build.md)
- [docs/playbooks/adversarial-review.md](playbooks/adversarial-review.md)
- [docs/playbooks/gate-triage.md](playbooks/gate-triage.md)
