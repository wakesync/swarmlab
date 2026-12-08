# AGENTS.md

Operating manual for every AI agent and human contributor working in `wakesync/swarmlab`. Read this before your first edit.

## Canonical Commands

Run from repository root after `uv sync`:

```bash
python3 scripts/gate.py all      # Run all deterministic gates with tamper-evident receipts
python3 scripts/gate.py lint     # ruff check + format check
python3 scripts/gate.py types    # pyright --strict
python3 scripts/gate.py test     # pytest (unit, property, hostile, integration)
```

Keep all caches, build artifacts, and run logs outside `src/` and `tests/` (`.runs/`, `.build/`, `.venv/`). `scripts/gate.py` hashes `src/`, `tests/`, and `scripts/` before and after each gate and fails if any command mutates tracked source trees or leaves bytecode behind.

## Module Architecture and Layer Boundaries

Imports MUST flow strictly downward. Never create upward or circular imports:

```
swarmlab.contracts   (Layer 0: immutable models, hashing, append-only ledger, frontier math; NO subprocess/network)
        ^
swarmlab.sandbox     (Layer 1: patch guard, execution backends, independent Witness verifier)
swarmlab.harness     (Layer 1: model-agnostic adapters, research loop, trajectory store, task board)
        ^
swarmlab.adapters    (Layer 2: concrete problem packs, starting with FlashProve)
        ^
swarmlab.cli         (Layer 3: thin CLI entrypoint; only layer allowed to call print())
```

## Non-Negotiable Trust Invariants

1. **Every submitted attempt is untrusted.** Never apply a patch without running `patch_guard` first. Reject path traversal (`..`), absolute paths, symlink escapes, binary patches, and any modification to frozen verifier/oracle files.
2. **Never fabricate sandbox security.** Only an audited microVM isolation backend (`openswarm` Firecracker) may set `security_acceptance=True`. `docker` and `local` backends MUST record `security_acceptance=False`, and `local` MUST fail closed unless an explicit `allow_unsandboxed_reason` is recorded in the receipt.
3. **Every score is a deterministic replay.** Never trust an agent's self-reported metric. Receipts are produced exclusively by the independent Witness running the fixed verifier on a fresh checkout of `base_sha`.
4. **Anti-Sybil marginal credit.** Credit accrues strictly to verified marginal improvement over the current frontier. Submitting duplicate, equivalent, or regressing attempts yields exactly `0.0` marginal credit.
5. **One file per record.** Append-only ledger entries live in individual content-addressed files (`ledger/attempts/<id>.json`, `ledger/receipts/<id>.json`, `ledger/trajectories/<id>.jsonl`) so concurrent agents never collide on a monolithic JSON file.
6. **Public hygiene (zero private leakage).** Never commit private API keys, internal proxy/provider aliases, local machine home paths, or private chat/channel identifiers. Keep all model interfaces strictly provider-agnostic.
7. **Retain negative results.** Failed or non-improving attempts are evidence. Record them honestly with receipts rather than deleting them.

## Working Loop

1. Claim or reference a single scoped task from `board/tasks/` or GitHub Issues.
2. Read the target module and its tests before writing code.
3. Make the smallest clean change that satisfies the contract, with unit + edge-case tests (and Hypothesis property tests or hostile tests for invariants).
4. Run `python3 scripts/gate.py all` and confirm exit code `0`.
5. Keep diffs focused, commit cleanly, and include the exact commands and test results in your PR description.

## Style Rules

- Strict Python 3.12+ type annotations everywhere (`pyright --strict` must pass with 0 errors).
- No `print()` outside `src/swarmlab/cli.py`, `scripts/`, and `tests/`.
- Declarative, concise documentation. No em-dashes in docs or comments.
- Cite exact file paths and commands for every claim.
