# Playbook: Gate Triage

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

Use this playbook when `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` or GitHub CI fails.

Read [AGENTS.md](../../AGENTS.md) first. Never weaken a gate, delete a hostile test, or add lint/type suppressions to make CI green.

## 1. Identify the Exact Failing Gate and Verdict

Inspect the latest receipt under `.runs/gates/latest.json` or rerun one of the 13 targets:

```bash
uv run --locked shadow-stack gate lint
uv run --locked shadow-stack gate types
uv run --locked shadow-stack gate test
uv run --locked shadow-stack gate arch
uv run --locked shadow-stack gate docs
uv run --locked shadow-stack gate hygiene
uv run --locked shadow-stack gate runtime_lint
uv run --locked shadow-stack gate vacuity
uv run --locked shadow-stack gate drift
uv run --locked shadow-stack gate patch_guard
uv run --locked shadow-stack gate locks
uv run --locked shadow-stack gate quint
uv run --locked shadow-stack gate itf
```

Distinguish between `FAILED` (a deterministic check found a real defect) and `INFRA_FAIL` (dirty source tree, forbidden bytecode artifacts, timeout, or missing sidecar dependency).

## 2. Common Root Causes and Clean Fixes

- **`INFRA_FAIL: Forbidden cache artifacts present before run`:**
  A direct `python` or `pytest` call wrote `__pycache__` or `.pyc` files into `src/`, `tests/`, or `scripts/`. Always pass `-B` (`python3 -B`) or `PYTHONDONTWRITEBYTECODE=1`, and clean stale caches before re-running:
  ```bash
  find src tests scripts -name __pycache__ -type d -exec rm -rf {} +
  ```
- **`[gate:lint]` failures:**
  Run `uv run --locked ruff format --no-cache src tests scripts` for formatting and fix lint findings cleanly in code. Do not add `noqa`.
- **`[gate:types]` failures:**
  Fix strict annotations for `pyright --strict`. Do not add `type: ignore` or `pyright: ignore`.
- **`[gate:arch]` failures:**
  - Layer violation: move shared pure types into `swarmlab.contracts` or inject callbacks instead of importing upward/sideways (`harness` must never import `sandbox` or `adapters`).
- **`[gate:runtime_lint]` failures:**
  - Check runtime guards, forbidden calls and file-specific network imports in `scripts/arch_lint.py`.
- **`[gate:patch_guard]` failures:**
  - Verify `SHADOW_STACK_PATCH_GUARD_BASE` against the trusted comparison commit. Frozen paths are `.github/workflows/**`, `shadow-stack.toml`, `pyproject.toml`, and `uv.lock`; revert unintended edits to those files or request maintainer approval scoped to the exact HEAD and frozen paths.
- **`[gate:hygiene]` failures:**
  - Hygiene violation: remove API key prefixes, PEM headers, absolute home paths, or em dashes from code, comments, and Markdown.
- **`[gate:docs]` failures:**
  Every Markdown file under `docs/` must be linked from at least one entry point (`README.md`, `docs/ARCHITECTURE.md`, or `CONTRIBUTING.md`), and every relative link must resolve to an existing file.
- **Research loop type errors:** run `pnpm install --frozen-lockfile` and `pnpm run typecheck` in `.smithers/`.

## 3. Keep Findings as Findings

If a test or invariant catches a real bug, fix the implementation and keep or strengthen the regression test. Record the final green receipt path after `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` exits `0`.
