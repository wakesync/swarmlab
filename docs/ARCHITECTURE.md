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
- `swarmlab.telemetry`: domain-agnostic SwarmEvent v1 firehose. `TelemetryStore` (SQLite WAL, strict per-run monotonic `seq`), a fail-closed scrubber with `full` / `summary_only` export projection, a deterministic gzip chunk + keyframe flusher whose `manifest.json` is written last and binds every chunk/keyframe SHA-256 (`swarmlab telemetry flush|verify`), a stdlib SigV4 Cloudflare R2 publisher (immutable objects first, short-TTL manifest last), and an OpenSwarm public-export importer (`swarmlab telemetry import-openswarm`). Imported bundles carry `source_runtime=openswarm_native` and an explicit note that public exports drive DVR playback only and are not OpenSwarm Witness replay evidence. Use the **public `run_id` returned by flush/import** to verify or publish the bundle: summary export maps free-form run and entity identifiers to opaque hashes. WAL imports commit the source runtime and fixed attestation with the events. Flushing a legacy run with no provenance fails closed; re-import from the sealed source rather than guessing its runtime. The publisher accepts HTTPS R2 account origins by default; custom DNS hosts require both an explicit allowlist and opt-in. Network imports are confined to `r2_publisher.py`; telemetry may import only its own layer and contracts within SwarmLab.
- `swarmlab.dashboard.static_export`: deterministic, zero-CDN static frontier explorer built from a verified `LedgerStore` (`scripts/build_frontier_site.py --ledger <dir> --out <dir> --verify`). Fails closed on ledger invariant, determinism, or leak-scan failure; emits an exporter-owned SHA-256 `manifest.json` and byte-identical rebuilds. Publishes by staging in a sibling directory and switching into place via a single atomic directory exchange (`renameat2` `RENAME_EXCHANGE` on Linux / `renamex_np` `RENAME_SWAP` on macOS) so readers never observe an absent output path, and only replaces an output directory that is empty or a complete, clean prior bundle; `--verify-only` re-checks a deployed bundle without writing. Shows both trust tiers (all receipts vs `security_acceptance` E4 only), per-contributor and per-model-family marginal credit with zero-credit passes, and every negative verdict.

### Layer 3: Thin CLI and Deterministic Gate Runner (`swarmlab.cli`, `scripts/gate.py`)
- Thin command-line interface exposing `doctor`, `frontier`, `verify`, `replay`, `board`, `export-trajectories`, `import-flashprove`, and `step` (`propose`, `guard`, `witness`, `record` JSON stdio protocol for `.smithers/workflows/research-loop.ts`).
- `scripts/gate.py`: hashes `src/`, `tests/`, `scripts/`, and root manifests before and after every gate run, refuses unexpected mutations or bytecode in source directories, delegates step caching to `.smithers/gate-runner.ts` (with `--no-smithers` Python fallback), and writes JSON receipts to `.runs/gates/`.

## Playbooks

Scoped operational playbooks routed from [AGENTS.md](../AGENTS.md):

- [docs/playbooks/research-attempt.md](playbooks/research-attempt.md)
- [docs/playbooks/adapter-build.md](playbooks/adapter-build.md)
- [docs/playbooks/adversarial-review.md](playbooks/adversarial-review.md)
- [docs/playbooks/gate-triage.md](playbooks/gate-triage.md)
