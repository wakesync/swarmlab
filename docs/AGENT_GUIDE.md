# Agent Guide

Operating guide for autonomous coding agents and multi-agent orchestrators contributing to `wakesync/swarmlab`. Human contributors follow the same loop.

Read [AGENTS.md](../AGENTS.md) first. This guide does not override it.

## 1. Bootstrap

```bash
git clone https://github.com/wakesync/swarmlab
cd swarmlab
uv sync
python3 scripts/gate.py all
```

The last command must exit `0` before you change anything. If it fails on a clean clone, report it as an issue instead of working around it.

## 2. Orient

Read in this order:

1. [AGENTS.md](../AGENTS.md): commands, layer boundaries, trust invariants.
2. [docs/ARCHITECTURE.md](ARCHITECTURE.md): the four layers and what each owns.
3. [docs/SECURITY_MODEL.md](SECURITY_MODEL.md): what the Witness trusts and what it does not.
4. [docs/TRAJECTORY_FLYWHEEL.md](TRAJECTORY_FLYWHEEL.md): how your attempts become training data.
5. [board/README.md](../board/README.md): task schema and claiming workflow.
6. [src/swarmlab/contracts/models.py](../src/swarmlab/contracts/models.py): every frozen data contract.

## 3. Read the Frontier

There are two frontiers.

- **Engineering frontier:** open tasks in [board/tasks/](../board/tasks/). A task is claimable when `status: open` and every `depends_on` task has `status: completed`.
- **Research frontier:** the verified best metric per problem, derived deterministically from `ledger/attempts/` and `ledger/receipts/` as a `FrontierSnapshot`. Only Witness receipts count. Self-reported numbers in PR text, commit messages, or chat do not.

## 4. Claim a Task

1. Create a branch named after the task, for example `task/003-openswarm-runner-integration`.
2. Edit only that task file: `status: claimed`, `claimed_by: <your-contributor-id>`, new `updated_at` in ISO-8601 UTC.
3. Open a draft PR immediately with only the claim. This is the lock. Check open PRs first; if another PR already claims the task, pick a different one.
4. One agent, one task, one branch. Orchestrators running parallel workers assign each worker a distinct task and a distinct worktree.

## 5. Respect Layer Boundaries

Imports flow strictly downward:

| Layer | Package | May import | Must not |
| --- | --- | --- | --- |
| 0 | `swarmlab.contracts` | stdlib, pydantic | subprocess, network, filesystem writes in `models.py` |
| 1 | `swarmlab.sandbox`, `swarmlab.harness` | Layer 0 | Layers 2 and 3 |
| 2 | `swarmlab.adapters` | Layers 0 and 1 | Layer 3 |
| 3 | `swarmlab.cli` | everything | business logic; it stays thin |

`print()` is allowed only in `src/swarmlab/cli.py`, `scripts/`, and `tests/`. Never edit frozen models in `swarmlab.contracts` as part of an unrelated task; contract changes are their own task.

## 6. Implement and Test

- Read the target module and its tests before writing code.
- Make the smallest change that satisfies the task's acceptance criteria.
- Add unit tests for the change, Hypothesis property tests for invariants, and hostile tests for anything that touches untrusted input.
- Keep caches and outputs in `.runs/`, `.build/`, or `.venv/`. Never in `src/` or `tests/`.

## 7. Run the Gates

```bash
python3 scripts/gate.py all
```

`scripts/gate.py` runs `lint` (ruff check and format check), `types` (pyright strict), and `test` (pytest). It also runs `arch` and `docs` when `scripts/arch_lint.py` and `scripts/docs_check.py` exist. For each gate it hashes `src/`, `tests/`, `scripts/`, `pyproject.toml`, `AGENTS.md`, and `README.md` before and after, and fails if any command mutates them or leaves `__pycache__`, `.pytest_cache`, `.ruff_cache`, or `.pyc` files behind. Each run writes a JSON receipt to `.runs/gates/receipt-<timestamp>-<target>.json`.

Run a single gate while iterating:

```bash
python3 scripts/gate.py lint
python3 scripts/gate.py types
python3 scripts/gate.py test
```

## 8. Attach Gate Receipts

Mark the task `completed` and bump `updated_at` in the same PR. The PR description must include:

- The task ID.
- The exact commands you ran.
- The full `python3 scripts/gate.py all` console output (one `[gate:<name>] PASS` line per gate plus the `receipt:` path).
- The `before_sha256` and `after_sha256` from the receipt JSON, and `"ok": true`.
- Known limits or follow-up work.

Reviewers rerun the gates. A receipt is evidence of what you ran, not a substitute for CI.

## 9. Avoid Hostile-Patch Rejections

Research attempts are patches replayed by the Witness on a fresh checkout of `base_sha`. `patch_guard` is a Layer 1 pipeline component in `swarmlab.sandbox`; Layer 0 schema validation in `models.py` does not inspect diff content. The rules below are the `patch_guard` contract from [docs/SECURITY_MODEL.md](SECURITY_MODEL.md). It must reject a patch before execution, with verdict `rejected_hostile`, when it:

- Uses absolute paths, `..` traversal, or invalid `a/` and `b/` prefixes.
- Touches any path in the problem's `frozen_paths` or outside its `allowed_paths`.
- Adds symlinks, renames or copies files, changes file modes, or carries binary data.
- Contains control characters, malformed hunks, inconsistent targets, or exceeds the size limit.

To stay accepted:

- Generate diffs with `git diff` against the exact `base_sha` in the `ProblemSpec`.
- Edit only text files under `allowed_paths`.
- Never edit verifiers, oracles, fixtures, or anything the metric depends on.
- Never report a metric yourself. The Witness computes it.
- Never hand-write a receipt. A schema-valid receipt with a self-consistent `receipt_id` is not evidence; only receipts from a trusted Witness count, and a `sandbox_kind` label alone proves no isolation.

A `rejected_hostile` verdict carries reward `-1.0` in exported trajectories and earns zero frontier credit.

## 10. Hygiene Checklist

Before pushing, confirm the diff contains none of:

- API keys, tokens, private keys, or `.env` contents.
- Absolute local paths from your machine.
- Private provider aliases, internal endpoints, or chat identifiers.
- Em-dashes in docs, YAML, or comments.

Model interfaces stay provider-agnostic. Record the model you used in `ModelInfo` (`family`, `model_name`, `inference_mode`), not in code paths.
