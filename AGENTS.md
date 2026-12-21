# AGENTS.md

Mode router and operating contract for every AI agent and human contributor working in `wakesync/swarmlab`. Read this first, then load ONLY the playbook matching your task.

## Mode Router (Load One Playbook)

| Task Type | Playbook to Load |
| --- | --- |
| Running benchmark iterations, repair episodes, or `arena` fan-outs | [docs/playbooks/research-attempt.md](docs/playbooks/research-attempt.md) |
| Building or updating a problem adapter, hostile mutants, or `lock.json` | [docs/playbooks/adapter-build.md](docs/playbooks/adapter-build.md) |
| Reviewing a PR across model families or auditing a frontier claim | [docs/playbooks/adversarial-review.md](docs/playbooks/adversarial-review.md) |
| Diagnosing a `shadow-stack gate`, CI, or Smithers sidecar failure | [docs/playbooks/gate-triage.md](docs/playbooks/gate-triage.md) |
| General repo onboarding, claiming tasks, and engineering principles | [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) |

## Canonical Commands

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

Run from repository root after `uv sync`:

```bash
SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all      # Run all deterministic gates with tamper-evident receipts
uv run --locked shadow-stack gate lint     # ruff check + format check
uv run --locked shadow-stack gate types    # pyright --strict
uv run --locked shadow-stack gate test     # pytest (unit, property, hostile, integration)
uv run --locked shadow-stack gate arch     # AST layer boundaries
uv run --locked shadow-stack gate runtime_lint  # pipe cleanup, signal handlers, telemetry network access
uv run --locked shadow-stack gate docs     # local Markdown link + index discoverability check
```

Keep all caches, build artifacts, and run logs outside `src/` and `tests/` (`.runs/`, `.build/`, `.venv/`, `.flows/`). `uv run --locked shadow-stack gate` hashes `src/`, `tests/`, `scripts/`, and root manifests before and after each gate and fails if any command mutates tracked source trees or leaves bytecode behind.

## Module Architecture and Layer Boundaries

Imports MUST flow strictly downward. Never create upward or circular imports:

```
swarmlab.contracts   (Layer 0: immutable models, hashing, append-only ledger, invariants, frontier math; NO subprocess/network)
        ^
swarmlab.sandbox     (Layer 1: patch guard, anti-vacuity gate, execution backends, independent Witness verifier)
swarmlab.harness     (Layer 1: model-agnostic adapters, research/repair loop, trajectory store/exporter, task board)
        ^
swarmlab.adapters    (Layer 2: concrete problem packs: FlashProve, dafny-repair-mini)
swarmlab.cluster     (Layer 2: multi-node Firecracker cluster coordinator and inference gateway)
swarmlab.dashboard   (Layer 2: read-only telemetry viewer; NO sandbox/harness/subprocess imports)
        ^
swarmlab.cli         (Layer 3: thin CLI entrypoint; only layer allowed to call print())
```

## Non-Negotiable Trust Invariants

1. **Every submitted attempt is untrusted.** Never apply a patch without running `patch_guard` first. Reject path traversal (`..`), absolute paths, symlink escapes, binary patches, and any modification to frozen verifier/oracle files.
2. **Never fabricate sandbox security.** Only an audited microVM isolation backend (`openswarm` Firecracker) may set `security_acceptance=True` and earn `EvidenceLevel.VERIFIED_ORACLE`. `docker` and `local` backends MUST record `security_acceptance=False`, and `local` MUST fail closed unless an explicit `allow_unsandboxed_reason` is recorded in the receipt.
3. **Every score is a deterministic replay.** Never trust an agent's self-reported metric. Receipts are produced exclusively by the independent Witness running the fixed verifier on a fresh checkout of `base_sha`, guarded by Surface B/C anti-vacuity checks.
4. **Anti-Sybil marginal credit.** Credit accrues strictly to verified marginal improvement over the current frontier. Submitting duplicate, equivalent, or regressing attempts yields exactly `0.0` marginal credit.
5. **One file per record.** Append-only ledger entries live in individual content-addressed files (`ledger/attempts/<id>.json`, `ledger/receipts/<id>.json`, `ledger/trajectories/<id>.jsonl`) so concurrent agents never collide on a monolithic JSON file.
6. **Public hygiene (zero private leakage).** Never commit private API keys, internal proxy/provider aliases, local machine home paths, or private chat/channel identifiers. Keep all model interfaces strictly provider-agnostic.
7. **Retain negative results.** Failed, timed-out, or vacuous attempts are evidence. Record them honestly with receipts rather than deleting them.

## Working Loop

1. Claim or reference a single scoped task from `board/tasks/` or GitHub Issues.
2. Load only the matching playbook from the Mode Router above and read the target module and its tests before writing code.
3. Make the smallest clean change that satisfies the contract, with unit + edge-case tests (and Hypothesis property tests or hostile tests for invariants).
4. Run `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` and confirm exit code `0`.
5. Keep diffs focused, commit cleanly, and include the exact commands and gate receipt path in your PR description.

## Style Rules

- Strict Python 3.12+ type annotations everywhere (`pyright --strict` must pass with 0 errors).
- Zero `noqa`, `type: ignore`, or `pyright: ignore` suppressions.
- No `print()` outside `src/swarmlab/cli.py`, `scripts/`, and `tests/`.
- Declarative, concise documentation. No em-dashes in docs, YAML, or comments.
- Cite exact file paths and commands for every claim.
