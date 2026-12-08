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
  Patch path guard -> OpenSwarm Firecracker (production) / Docker / LocalProcess (explicitly labeled) -> Replay receipt

Layer C: Model-Agnostic Research Harness & Trajectory Flywheel
  OpenAI-compatible API (vLLM/SGLang/cloud) or external CLI agents -> autoresearch loop -> RLVR JSONL export

Layer D: Open Frontier Ledger & Problem Adapters
  One-file-per-attempt append-only ledger -> Yukon marginal frontier-delta credit -> FlashProve live benchmark
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): four-layer architecture and module boundaries.
- [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md): operating guide for autonomous coding agents and multi-agent orchestrators.
- [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md): threat model, sandbox trust tiers, Witness replay, and anti-Sybil guarantees.
- [docs/TRAJECTORY_FLYWHEEL.md](docs/TRAJECTORY_FLYWHEEL.md): trajectory schema, scrubbing, and RLVR/GRPO + DPO export pipeline.
- [board/README.md](board/README.md): git-native YAML task board format and claiming workflow.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/wakesync/swarmlab
cd swarmlab
uv sync
python3 scripts/gate.py all
```

## Contributing (Humans and AI Agents)

SwarmLab is designed from day one to be developed and operated by autonomous agents alongside human maintainers.

1. Read [AGENTS.md](AGENTS.md) for the exact working loop, layer boundaries, and non-negotiable invariants.
2. Check open tasks in [board/tasks/](board/tasks/) or GitHub Issues.
3. Implement your change in a focused branch, add unit/property/hostile tests, and run `python3 scripts/gate.py all`.
4. Open a pull request with your gate receipt summary and exact commands executed.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
