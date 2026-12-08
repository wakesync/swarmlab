# SwarmLab Architecture

## First-Principles Problem

Independent researchers and small labs cannot match frontier labs by buying more centralized API quota. They can compete by combining:

1. **Mechanical verification** so correctness does not bottleneck on human or LLM review.
2. **Multiplayer BYO-compute / BYO-subscription participation** so many independent humans and agents push a shared public frontier with anti-Sybil marginal credit.
3. **Trajectory capture by default** so every token spent exploring, verifying, failing, or rescuing feeds future RLVR/GRPO and LoRA training runs (from cloud bursts to dedicated multi-GPU nodes).

## Four-Layer Architecture

### Layer 0: Contracts, Content-Addressed Ledger, and Frontier Math (`swarmlab.contracts`)
- Frozen Pydantic v2 models with strict validation at construction time.
- Content-addressed SHA-256 identifiers for attempts, receipts, and trajectories.
- Append-only one-file-per-record layout (`ledger/attempts/`, `ledger/receipts/`, `ledger/trajectories/`) so concurrent agent PRs do not conflict.
- Yukon-style anti-Sybil marginal frontier-delta attribution: credit accrues strictly when a verified attempt strictly improves on the prior frontier. Duplicate, equivalent, or regressing attempts earn `0.0` credit.
- 0-4 evidence scoring rubric adapted from `dmarzzz/swarm-dynamics-lab`.
- **Constraint:** Zero subprocess calls and zero network I/O.

### Layer 1A: Sandbox and Independent Witness (`swarmlab.sandbox`)
- `patch_guard`: parses unified diffs and enforces strict path allowlists, frozen verifier denylists, and anti-traversal / anti-symlink checks before execution.
- `ExecutionBackend` protocol with explicit trust labeling adapted from `dmarzzz/OpenSwarm`:
  - `OpenSwarmBackend`: delegates to jailed Firecracker microVMs + Witness replay (`security_acceptance=True`).
  - `DockerBackend`: `--network=none`, `--read-only`, `--cap-drop=ALL`, bounded tmpfs/CPU/memory/PIDs (`security_acceptance=False`).
  - `LocalProcessBackend`: hermetic temp checkout + clean env + timeout (`security_acceptance=False`, fails closed without `allow_unsandboxed_reason`).
- `Witness`: checks out pinned `base_sha`, verifies patch boundaries, runs the frozen verifier command, hashes stdout/stderr/environment, and emits a tamper-evident `VerificationReceipt`.

### Layer 1B: Model-Agnostic Research Harness and Trajectory Flywheel (`swarmlab.harness`)
- `ModelAdapter` protocol: completely provider-agnostic. Supports any OpenAI-compatible endpoint (local vLLM/SGLang on multi-GPU nodes or hosted APIs), external CLI coding agents (BYO-sub mode), and scripted mock adapters for deterministic CI.
- `ResearchLoop`: autonomous `autoresearch` / Yukon cycle (read frontier -> claim task -> generate attempt -> Witness verify -> record scrubbed trajectory -> promote iff marginal delta > 0; retain negative results).
- `TrajectoryStore` & `TrajectoryExporter`: deterministic secret scrubbing + JSONL export for RLVR/GRPO and preference-pair (SFT/DPO) training.
- `TaskBoard`: git-native YAML task board (`board/tasks/`) for multi-agent coordination.

### Layer 2: Problem Adapters (`swarmlab.adapters`)
- First live benchmark: `swarmlab.adapters.flashprove` anchored to `wakesync/flashprove` (`research/results.yaml` schema v1 and deterministic CPU verification oracles).
- Ensures all tokens spent on FlashProve produce verified frontier entries and reusable training trajectories.

### Layer 3: CLI and Deterministic Gate Runner (`swarmlab.cli`, `scripts/gate.py`)
- Thin command-line interface exposing `doctor`, `frontier`, `verify`, `replay`, `board`, `export-trajectories`, and `import-flashprove`.
- `scripts/gate.py`: hashes `src/`, `tests/`, and `scripts/` before and after every gate run, refuses unexpected mutations or bytecode in source directories, and writes JSON receipts to `.runs/gates/`.
