# SwarmLab

**Open-source autonomous research swarm harness: deterministic verification, sandboxed execution, marginal frontier attribution, and RLVR trajectory capture.**

Independent researchers cannot out-spend frontier labs from a single pooled API account. They can compete by combining three things in the open:

1. **Deterministic verification over probabilistic review.** Every research claim, patch, and metric is checked by a frozen mechanical oracle and recorded as a content-addressed receipt.
2. **Multiplayer BYO-compute / BYO-subscription participation.** Contributors run their own models, local GPUs, or coding agents against a shared public baseline. Credit accrues strictly to verified marginal frontier improvements, never to duplicate or sybil submissions.
3. **Zero wasted tokens.** Every rollout (pass, fail, or orchestrator rescue) is captured as a standardized, scrubbed trajectory `(problem, base_sha, tool_trace, patch, gate_verdicts, metric_delta)` ready for RLVR/GRPO and LoRA training.

SwarmLab composes aligned open-source building blocks instead of reinventing them: [OpenSwarm](https://github.com/dmarzzz/OpenSwarm) for jailed Firecracker isolation and Witness replay, [Swarm Dynamics Lab](https://github.com/dmarzzz/swarm-dynamics-lab) for git-native multi-agent coordination and evidence rubrics, [Smithers](https://github.com/smithersai/smithers) for receipt-backed gate graphs, and [FlashProve](https://github.com/wakesync/flashprove) as its first live ZK-inference research testbed. See [NOTICE.md](NOTICE.md).

## Architecture

```
Layer A: Self-Governing Repo & Verifier
  Strict types, AST boundary lints, property + hostile tests, tamper-evident gate receipts

Layer B: Sandbox & Independent Witness
  Patch path guard -> Surface B/C anti-vacuity -> OpenSwarm Firecracker (production) / Docker / LocalProcess -> Replay receipt

Layer C: Model-Agnostic Research Harness & Trajectory Flywheel
  OpenAI-compatible API (vLLM/SGLang/cloud) or external CLI agents -> bounded repair loop -> RLVR/DPO/SFT JSONL export

Layer D: Open Frontier Ledger, Problem Adapters & Thin CLI
  One-file-per-attempt append-only ledger -> Yukon marginal frontier-delta credit -> FlashProve + dafny-repair-mini -> swarmlab CLI
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): four-layer architecture, module boundaries, and CLI verbs.
- [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md): operating guide and 10 engineering principles for autonomous coding agents.
- [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md): threat model, sandbox trust tiers, Witness replay, and anti-Sybil guarantees.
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

- `swarmlab doctor`: verify local environment readiness.
- `swarmlab frontier --ledger <dir> --problem-id <id>`: compute deterministic `FrontierSnapshot`.
- `swarmlab verify --problem <json> --attempt <json> --repo <dir>`: execute independent Witness replay.
- `swarmlab replay --ledger <dir> --problem-id <id>`: audit Layer 0 invariants, lineage, receipt integrity, and frontier determinism.
- `swarmlab board {list,claim,complete,release}`: manage git-native YAML tasks under `board/tasks/`.
- `swarmlab export-trajectories --ledger <dir> --format {grpo,rlvr,dpo,sft} --out <jsonl>`: export scrubbed training datasets.
- `swarmlab import-flashprove --results-yaml <yaml> --base-sha <sha>`: import a FlashProve baseline into a `ProblemSpec` / ledger.
- `swarmlab step {propose,guard,witness,record}`: JSON stdio verbs invoked by the `.smithers/workflows/research-loop.ts` sidecar.

## Contributing (Humans and AI Agents)

SwarmLab is designed from day one to be developed and operated by autonomous agents alongside human maintainers.

1. Read [AGENTS.md](AGENTS.md) and load the single playbook matching your task.
2. Check open tasks in [board/tasks/](board/tasks/) or GitHub Issues.
3. Implement your change in a focused branch, add unit/property/hostile tests, and run `python3 -B scripts/gate.py all`.
4. Open a pull request with your gate receipt summary and exact commands executed.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
