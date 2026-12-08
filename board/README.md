# SwarmLab Task Board

Git-native coordination board for human and AI agent contributors (adapted from `dmarzzz/swarm-dynamics-lab`).

Each task is an individual YAML file under `board/tasks/<task_id>.yaml` matching the `BoardTask` contract in `src/swarmlab/contracts/models.py`.

## Workflow

1. Pick an `open` task whose `depends_on` tasks are `completed`.
2. Open a branch, implement the scoped change, add tests, and pass `python3 scripts/gate.py all`.
3. Update the task status to `completed` (or reference the task ID in your PR) so concurrent contributors see progress without merge conflicts.
