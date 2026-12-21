# SwarmLab Task Board

Git-native coordination board for human and AI agent contributors (adapted from `dmarzzz/swarm-dynamics-lab`).

Each task is one YAML file at `board/tasks/<task_id>.yaml`. One file per task means concurrent contributors never edit the same file unless they work on the same task. Every file must validate against the `BoardTask` contract in [src/swarmlab/contracts/models.py](../src/swarmlab/contracts/models.py). [tests/test_board_tasks_schema.py](../tests/test_board_tasks_schema.py) enforces this in `uv run --locked shadow-stack gate test`.

## Schema

`BoardTask` is frozen and uses `extra="forbid"`: unknown keys fail validation.

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `task_id` | string | yes | Matches `^[a-z0-9][a-z0-9._-]{0,127}$`. Must equal the file name without `.yaml`. Unique across the board. |
| `problem_id` | string | yes | Non-empty. The research problem or `swarmlab-core` for harness work. |
| `title` | string | yes | Non-empty, one line. |
| `description` | string | yes | Non-empty. State scope and acceptance criteria. |
| `status` | enum | no (default `open`) | One of `open`, `claimed`, `completed`, `blocked`. |
| `claimed_by` | string or null | no (default `null`) | Contributor ID of the claimant. Set when `status: claimed`. |
| `depends_on` | list of strings | no (default `[]`) | Each entry is an existing `task_id`. No self-references. |
| `tags` | list of strings | no (default `[]`) | Free-form labels such as `layer-1` or `sandbox`. |
| `created_at` | datetime | yes | ISO-8601 UTC, for example `2026-12-08T00:00:00Z`. |
| `updated_at` | datetime | yes | ISO-8601 UTC. Bump on every status change. |

Minimal example:

```yaml
task_id: 005-example-task
problem_id: swarmlab-core
title: One-line summary
description: |
  Scope and acceptance criteria.
status: open
claimed_by: null
depends_on:
  - 001-flashprove-adapter
tags:
  - layer-1
created_at: 2026-12-08T00:00:00Z
updated_at: 2026-12-08T00:00:00Z
```

## Workflow

1. **Find a task.** Pick a file with `status: open` whose `depends_on` tasks all have `status: completed`.
2. **Claim it.** On a new branch, set `status: claimed`, `claimed_by: <your-contributor-id>`, and bump `updated_at`. Open a draft PR with only this change so other contributors see the claim. If the claim PR is already open from someone else, pick another task.
3. **Implement.** Make the smallest change that meets the acceptance criteria in `description`. Add unit, property, or hostile tests as the task requires.
4. **Verify.** Run `uv run --locked shadow-stack gate all` and confirm exit code `0`.
5. **Complete.** In the same PR, set `status: completed` and bump `updated_at`. Paste the gate output and exact commands into the PR description.
6. **Blocked.** If you cannot proceed, set `status: blocked`, keep `claimed_by`, and explain the blocker in the PR. A maintainer will reopen or reassign it.

To propose a new task, add a new `board/tasks/<task_id>.yaml` with `status: open` in its own PR.

See [docs/AGENT_GUIDE.md](../docs/AGENT_GUIDE.md) for the full agent operating loop.
