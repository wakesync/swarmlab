# SwarmLab

**Open-source autonomous research swarm harness: deterministic verification, sandboxed execution, marginal frontier attribution, and RLVR trajectory capture.**

Independent researchers cannot out-spend frontier labs from a single pooled API account. They can compete by combining three things in the open:

1. **Deterministic verification over probabilistic review.** Witness records content-addressed verdicts for evaluated attempts, rejecting patch-guard or static anti-vacuity violations up front and running the frozen mechanical oracle on attempts that clear prechecks. Imported public baselines (for example FlashProve claims) are recorded as baselines, not as Witness-verified results.
2. **Multiplayer BYO-compute / BYO-subscription participation.** Contributors run their own models, local GPUs, or coding agents against a shared public baseline. Credit accrues strictly to verified marginal frontier improvements; duplicates, ties, and regressions earn no credit.
3. **Training-ready trajectories.** Recorded attempt outcomes (pass, fail, or repair-loop rescue) are captured as standardized, scrubbed `TrajectoryRecord` entries (`problem_id`, `base_sha`, `steps`, `patch_diff`, `verdict`, `marginal_delta`, `reward_scalar`) for RLVR/GRPO, DPO, and SFT export.

SwarmLab builds on ideas from aligned open-source projects and is designed to compose with them rather than reinvent solved layers: [OpenSwarm](https://github.com/dmarzzz/OpenSwarm) (planned pluggable per-node jailed Firecracker and Witness runtime; the current `src/swarmlab/sandbox/openswarm.py` module is an implemented prototype whose compatibility with upstream is unverified and not yet aligned to upstream CLI/TOML contracts), [Swarm Dynamics Lab](https://github.com/dmarzzz/swarm-dynamics-lab) (git-native multi-agent coordination and evidence rubrics), [Smithers](https://github.com/smithersai/smithers) (receipt-backed gate graphs), and [FlashProve](https://github.com/wakesync/flashprove) as its first target ZK-inference research testbed. See [NOTICE.md](NOTICE.md).

## Architecture

```
Layer A: Self-Governing Repo & Verifier
  Strict types, AST boundary lints, property + hostile tests, spec-lock gate & standalone interrogate helper, tamper-evident gate receipts

Layer B: Sandbox & Independent Witness
  Patch path guard -> Surface B/C anti-vacuity -> Docker / LocalProcess (working today) + OpenSwarm native (planned) -> Python Witness replay receipt

Layer C: Model-Agnostic Research Harness, Cluster & Trajectory Flywheel
  OpenAI-compatible API or external CLI agents -> bounded repair loop, multi-model arena & grafting -> cluster coordinator/gateway -> RLVR/GRPO/DPO/SFT export

Layer D: Open Frontier Ledger, Problem Adapters, Static Explorer & Thin CLI
  One-file-per-attempt append-only ledger -> Yukon marginal frontier-delta credit -> FlashProve + dafny-repair-mini -> read-only dashboard & static export -> swarmlab CLI
```

## Current Status

- **Implemented and tested on `main`:** content-addressed contracts and append-only frontier ledger (`contracts`); Python Witness replay, patch path guard, and Dafny/Surface B/C anti-vacuity checks (`sandbox`: `DockerBackend`, `LocalProcessBackend`, plus an unverified `OpenSwarmBackend` prototype); bounded repair loop, multi-model arena and grafting benchmark (`harness/arena.py`), fail-closed RLVR/GRPO pilot pipeline (`harness/rlvr_pilot.py`), and trajectory scrubbing; multi-node cluster coordinator and inference gateway (`cluster`); read-only dashboard and static frontier explorer generator (`dashboard/static_export.py`, `scripts/build_frontier_site.py`); FlashProve and `dafny-repair-mini` adapters; `spec_lock.py` lock gate and standalone `interrogate.py` PR review helper.
- **Not yet live / in progress:** verified upstream `dmarzzz/OpenSwarm` native Firecracker integration (existing `sandbox/openswarm.py` is an implemented prototype pending alignment with upstream CLI/TOML contracts), tick-by-tick telemetry firehose and DVR replay, and the first live multi-node FlashProve cluster run.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): four-layer architecture, module boundaries, and CLI verbs.
- [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md): operating guide and 10 engineering principles for autonomous coding agents.
- [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md): threat model, sandbox trust tiers, Witness replay, and marginal frontier attribution.
- [docs/TRAJECTORY_FLYWHEEL.md](docs/TRAJECTORY_FLYWHEEL.md): trajectory schema, scrubbing, and RLVR/GRPO + DPO export pipeline.
- [board/README.md](board/README.md): git-native YAML task board format and claiming workflow.

### Task Playbooks (Mode-Routed via [AGENTS.md](AGENTS.md))

- [docs/playbooks/research-attempt.md](docs/playbooks/research-attempt.md): frontier iterations, bounded repair episodes, and `arena` fan-outs.
- [docs/playbooks/adapter-build.md](docs/playbooks/adapter-build.md): authoring problem packs, hostile mutants, and `lock.json`.
- [docs/playbooks/adversarial-review.md](docs/playbooks/adversarial-review.md): cross-family `interrogate` review protocol.
- [docs/playbooks/gate-triage.md](docs/playbooks/gate-triage.md): diagnosing `gate.py` and Smithers failures without weakening checks.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/wakesync/swarmlab
cd swarmlab
uv sync
python3 -B scripts/gate.py all
uv run swarmlab doctor
```

## CLI Verbs

`swarmlab` exposes a thin Layer 3 CLI delegating to lower layers:

- `swarmlab doctor`: print installed SwarmLab and Python versions.
- `swarmlab frontier --ledger <dir> --problem-id <id>`: compute deterministic `FrontierSnapshot`.
- `swarmlab verify --problem <json> --attempt <json> --repo <dir> (--backend docker --docker-image <tag> | --allow-unsandboxed-reason <reason>)`: execute independent Witness replay (default `local` backend requires `--allow-unsandboxed-reason`).
- `swarmlab replay --ledger <dir> --problem-id <id>`: audit Layer 0 invariants, lineage, receipt integrity, and frontier determinism.
- `swarmlab board {list,claim,complete,release}`: manage git-native YAML tasks under `board/tasks/`.
- `swarmlab export-trajectories --ledger <dir> --format {grpo,rlvr,dpo,sft} --out <jsonl>`: export scrubbed training datasets.
- `swarmlab import-flashprove --results-yaml <yaml> --base-sha <sha>`: import a FlashProve baseline into a `ProblemSpec` / ledger.
- `swarmlab step {propose,guard,witness,record}`: JSON stdio verbs invoked by the `.smithers/workflows/research-loop.ts` sidecar.

Additional repo scripts under `scripts/`:

- `python3 -B scripts/gate.py all`: run all 6 local verification gates (lint, types, test, arch, docs, locks).
- `python3 -B scripts/spec_lock.py` (CI gate) / `python3 -B scripts/interrogate.py --claims <path>` (standalone helper): verify frozen spec locks and run cross-family PR claim interrogation checks.
- `python3 -B scripts/run_arena_benchmark.py` / `scripts/run_rlvr_pilot.py`: run Claim 1A multi-model arena benchmarks and Claim 1B RLVR/GRPO pilot evaluations.
- `python3 -B scripts/build_frontier_site.py`: export a read-only static frontier explorer bundle from a verified ledger.

## Contributing (Humans and AI Agents)

SwarmLab is designed from day one to be developed and operated by autonomous agents alongside human maintainers.

1. Read [AGENTS.md](AGENTS.md) and load the single playbook matching your task.
2. Check open tasks in [board/tasks/](board/tasks/) or GitHub Issues.
3. Implement your change in a focused branch, add unit/property/hostile tests, and run `python3 -B scripts/gate.py all`.
4. Open a pull request with your gate receipt summary and exact commands executed.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
