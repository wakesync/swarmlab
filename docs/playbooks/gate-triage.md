# Playbook: Gate Triage

Use this playbook when `python3 scripts/gate.py all` or GitHub CI fails.

Read [AGENTS.md](../../AGENTS.md) first. Never weaken a gate, delete a hostile test, or add lint/type suppressions to make CI green.

## 1. Identify the Exact Failing Gate and Verdict

Inspect the latest receipt under `.runs/gates/receipt-*.json` or rerun a single target:

```bash
python3 -B scripts/gate.py lint
python3 -B scripts/gate.py types
python3 -B scripts/gate.py test
python3 -B scripts/gate.py arch
python3 -B scripts/gate.py docs
```

CI splits `gate.py all` across parallel runners: `gate (static)` runs `gate.py static` (every gate except `test`), and `gate (test-1)` to `gate (test-16)` run one shard each. The required `gates` check passes only if all of them pass. Reproduce a failing shard locally with:

```bash
python3 -B scripts/gate.py test --shard 2/16
```

`gate.py all --jobs 4` runs gates and test shards side by side, without the Smithers cache. A shard that fails there is run again alone. If it then passes, the result is `INFRA_FAIL`, because only the load broke it.

New test files are assigned to a shard automatically. If one shard becomes much slower than the others, update `TEST_SECONDS` in `scripts/gate.py` from the `junit-shard-*.xml` files in the CI artifacts. `tests/test_gate_shards.py` fails if the table names a deleted file or if more than 10% of the test files are unmeasured.

Skipped tests do not fail a gate. When there are any, `gate.py` prints `skipped: N in <files>` under the gate, and the receipt lists each location and reason in `skipped_tests`. If a pytest command ended without a summary, `skipped_count` is absent, which means unknown and not zero.

Distinguish between `FAILED` (a deterministic check found a real defect) and `INFRA_FAIL` (dirty source tree, forbidden bytecode artifacts, timeout, or missing sidecar dependency).

## 2. Common Root Causes and Clean Fixes

- **`INFRA_FAIL: Forbidden cache artifacts present before run`:**
  A direct `python` or `pytest` call wrote `__pycache__` or `.pyc` files into `src/`, `tests/`, or `scripts/`. Always pass `-B` (`python3 -B`) or `PYTHONDONTWRITEBYTECODE=1`, and clean stale caches before re-running:
  ```bash
  find src tests scripts -name __pycache__ -type d -exec rm -rf {} +
  ```
- **`[gate:lint]` failures:**
  Run `uv run --locked ruff format src tests scripts` for formatting and fix lint findings cleanly in code. Do not add `noqa`.
- **`[gate:types]` failures:**
  Fix strict annotations for `pyright --strict`. Do not add `type: ignore` or `pyright: ignore`.
- **`[gate:arch]` failures:**
  - Layer violation: move shared pure types into `swarmlab.contracts` or inject callbacks instead of importing upward/sideways (`harness` must never import `sandbox` or `adapters`).
  - Hygiene violation: remove API key prefixes, PEM headers, absolute home paths, or em dashes from code, comments, and Markdown.
- **`[gate:docs]` failures:**
  Every Markdown file under `docs/` must be linked from at least one entry point (`README.md`, `docs/ARCHITECTURE.md`, or `CONTRIBUTING.md`), and every relative link must resolve to an existing file.
- **Smithers sidecar mismatch or timeout:**
  Verify with `python3 -B scripts/gate.py all --no-smithers` to separate sidecar cache issues from Python gate failures, then check `.smithers/pnpm-lock.yaml` (`pnpm install --frozen-lockfile && pnpm run typecheck`).

## 3. Keep Findings as Findings

If a test or invariant catches a real bug, fix the implementation and keep or strengthen the regression test. Record the final green receipt path after `python3 -B scripts/gate.py all` exits `0`.
