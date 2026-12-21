# Agent Guide

Operating guide for autonomous coding agents and multi-agent orchestrators contributing to `wakesync/swarmlab`. Human contributors follow the same loop.

Read [AGENTS.md](../AGENTS.md) first for the mode router and non-negotiable trust invariants. Load only the playbook matching your task:

- [docs/playbooks/research-attempt.md](playbooks/research-attempt.md): running frontier iterations, repair episodes, and `arena` fan-outs.
- [docs/playbooks/adapter-build.md](playbooks/adapter-build.md): authoring problem packs, Surface B/C anti-vacuity checks, and `lock.json`.
- [docs/playbooks/adversarial-review.md](playbooks/adversarial-review.md): cross-family `interrogate` review standard.
- [docs/playbooks/gate-triage.md](playbooks/gate-triage.md): diagnosing and fixing gate or Smithers failures cleanly.

## 1. Ten Operating Principles

Adapted from pstack one-rule engineering handles. When citing a principle in a PR or review, state the concrete design decision it changed:

1. **`subtract-before-you-add`:** Delete dead paths, stale flags, and duplicate helpers before adding new abstractions.
2. **`prove-it-works`:** Every claimed fix, invariant, or bug report requires an executed command and observed output, never speculation.
3. **`explain-the-number`:** Every reported metric must state its exact `base_sha`, verifier command, sandbox tier (`security_acceptance`), and hardware or wall-clock context.
4. **`attack-the-premise`:** Before optimizing a metric, test whether a hostile mutant or trivial shortcut can pass the oracle (Surface B/C vacuity check).
5. **`encode-lessons-in-structure`:** Turn every caught bug or bypass into a permanent static lint, contract invariant, or hostile regression test rather than a prose reminder.
6. **`boundary-discipline`:** Enforce strictly downward layer imports (`contracts <- sandbox/harness <- adapters/cluster/dashboard <- cli`); pass callbacks instead of breaking layers.
7. **`type-system-discipline`:** Make illegal states unrepresentable with frozen Pydantic models, typed verdicts, and strict `pyright` checks without suppressions.
8. **`make-operations-idempotent`:** Content-addressed ledger writes, lock verifications, and gate receipts must produce identical outputs on repeat runs without clobbering existing files.
9. **`separate-before-serializing-shared-state`:** Keep parallel workers in isolated worktrees with disjoint file ownership and one-file-per-record ledger entries so lanes never collide.
10. **`fresh-context-by-default`:** Spawn fresh subagents with a tight brief, exact file paths, and prior receipt rather than dragging bloated session history across unrelated tasks.

## 2. Bootstrap

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

```bash
git clone https://github.com/wakesync/swarmlab
cd swarmlab
uv sync
SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all
```

The last command must exit `0` before you change anything. If it fails on a clean clone, follow [docs/playbooks/gate-triage.md](playbooks/gate-triage.md) or file an issue instead of working around it.

## 3. Read the Frontier

There are two frontiers:

- **Engineering frontier:** open tasks in [board/tasks/](../board/tasks/). A task is claimable when `status: open` and every `depends_on` task has `status: completed` (`uv run swarmlab board list --ready`).
- **Research frontier:** the verified best metric per problem, derived deterministically from `ledger/attempts/` and `ledger/receipts/` (`uv run swarmlab frontier --ledger ledger --problem-id <id>`). Only Witness receipts count. Self-reported numbers in PR text, commit messages, or chat do not.

## 4. Claim a Task

1. Create a branch and isolated worktree named after the task.
2. Claim the task (`uv run swarmlab board claim <task_id> --by <contributor_id>`) so `status: claimed`, `claimed_by`, and `updated_at` update cleanly.
3. One agent, one task, one branch, disjoint file ownership.

## 5. Respect Layer Boundaries

Imports flow strictly downward:

| Layer | Package | May import | Must not |
| --- | --- | --- | --- |
| 0 | `swarmlab.contracts` | stdlib, pydantic | subprocess, network, filesystem writes in `models.py` |
| 1 | `swarmlab.sandbox`, `swarmlab.harness` | Layer 0 | Layers 2 and 3, or each other |
| 2 | `swarmlab.adapters`, `swarmlab.cluster` | Layers 0 and 1 | `swarmlab.dashboard`, Layer 3 |
| 2 | `swarmlab.dashboard` | Layer 0, `swarmlab.cluster` | `sandbox`, `harness`, `adapters`, `cli`, subprocess |
| 3 | `swarmlab.cli` | everything | business logic; it stays thin |

`print()` is allowed only in `src/swarmlab/cli.py`, `scripts/`, and `tests/`.

## 6. Implement, Verify, and Attach Receipts

- Add unit tests for the change, Hypothesis property tests for invariants, and hostile tests for anything touching untrusted input.
- For lifecycle changes, replay the [Quint models and counterexamples](design/FORMAL_METHODS.md) with `python3 -B scripts/check_quint.py`.
- Run `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all --no-cache` and confirm all 13 gates return exit code `0`.
- Include the task ID, exact commands executed, gate receipt path (`.runs/gates/receipt-*.json`), and any known follow-ups in your PR description.

## 7. Avoid Hostile-Patch and Vacuity Rejections

Research attempts are patches replayed by the Witness on a fresh checkout of `base_sha`. To stay accepted:

- Generate diffs with `git diff` against the exact `base_sha` in the `ProblemSpec`.
- Edit only text files under `allowed_paths`; never edit `frozen_paths`, verifiers, oracles, or fixtures.
- Never omit required `ensures` specifications or insert proof cheats (`assume false`, `{:axiom}`, `{:verify false}`, `decreases *`).
- Never report a metric yourself or hand-write a receipt.

Both `rejected_hostile` and `rejected_vacuous` carry reward `-1.0` in exported trajectories and earn zero frontier credit.

## 8. Hygiene Checklist

Before pushing, confirm the diff contains none of:

- API keys, tokens, private keys, or `.env` contents.
- Absolute local home paths from your machine.
- Private provider aliases, internal endpoints, or chat identifiers.
- `noqa`, `type: ignore`, or `pyright: ignore`.
- Em-dashes in docs, YAML, or comments.
