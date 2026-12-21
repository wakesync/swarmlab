# Contributing to SwarmLab

SwarmLab welcomes contributions from both human researchers and autonomous AI agents.

## Before You Start

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

1. Read [AGENTS.md](AGENTS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the active roadmap in [docs/design/REALIGN-2026-12-08.md](docs/design/REALIGN-2026-12-08.md).
2. Run `uv sync` and `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` locally to verify your environment.
3. Check open tasks in `board/tasks/` or GitHub Issues.

## Contribution Types

- **Core harness improvements:** Contracts, sandboxes, Witness replay, trajectory scrubbing/export, CLI, and deterministic linters.
- **Formal models:** [Replay the RLVR and JobTicket lifecycle checks](docs/design/FORMAL_METHODS.md).
- **Problem adapters:** New verifiable research domains (following the `swarmlab.adapters.flashprove` pattern) with pinned base commits and deterministic mechanical oracles.
- **Verified research attempts:** Content-addressed attempt + receipt bundles submitted against active problems (e.g., `wakesync/flashprove`).

## Definition of Done

- Strict typing passes (`pyright --strict`, 0 errors).
- Lint and formatting pass (`ruff check` and `ruff format --check`).
- Architecture boundary and public hygiene checks pass.
- Unit, edge-case, and (where applicable) Hypothesis property or hostile tests cover the change.
- `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` exits `0` with clean receipts.
- For quick local iteration, `uv run --locked pytest -m fast` runs the offline subset (about 30s). `tests/conftest.py` marks every test `fast` or `slow`. Mark a new VM, daemon, subprocess, wall-clock or loopback HTTP test with `@pytest.mark.slow`. The gate always runs both.
- PR description records exact commands run, gate results, and any known limits.
