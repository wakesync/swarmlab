# Playbook: Adapter Build

Use this playbook when adding or updating a Layer 2 problem adapter (`src/swarmlab/adapters/`) or problem pack under `problems/<pack_id>/`.

Read [AGENTS.md](../../AGENTS.md) first for module boundaries and hygiene rules.

## 1. Scope and Layer Discipline

- Adapters live in Layer 2 (`swarmlab.adapters`). They may import Layer 0 (`swarmlab.contracts`) and Layer 1 (`swarmlab.sandbox`, `swarmlab.harness`), and must NEVER import `swarmlab.cli` or `swarmlab.dashboard`.
- Keep adapter builders pure and offline-testable: no network calls, no `print()`, and deterministic SHA-256 digests.

## 2. Anti-Vacuity by Construction (Surfaces A, B, and C)

Every problem adapter must make oracle gaming detectable before credit or positive RLVR reward is awarded:

1. **Strict path boundaries:** Define minimal `allowed_paths` and explicit `frozen_paths` covering verifiers, fixtures, tests, examples, and lock files.
2. **Surface B static gate:** Specify required postconditions, predicates, or banned cheat patterns (`AntiVacuityConfig`) when the domain supports static AST/source inspection.
3. **Surface C hostile-mutant suite:** Ship at least two hostile mutants per task or benchmark (for example a proof cheat and a spec-weakening edit) and verify in tests that every hostile mutant is rejected with `Verdict.REJECTED_VACUOUS` or `Verdict.FAIL`.
4. **Honest imported baselines:** External benchmark numbers imported from YAML/JSON are claims (`EvidenceLevel.EXPLORATORY` or `REPLICATED`), never `VerificationReceipt` objects and never `EvidenceLevel.VERIFIED_ORACLE`.

## 3. Content-Addressed Pack Locks

1. Pin the canonical fields that define what a score means (`problem_id`, `repo_url`, `direction`, `allowed_paths`, `frozen_paths`, `baseline_metric`, `verifier`, or full task manifests) in `problems/<pack_id>/lock.json`.
2. Provide a fail-closed `verify_*_lock(...)` helper that rejects duplicate JSON keys, missing fields, malformed JSON, and digest drift.
3. Add a unit test asserting that the checked-in `lock.json` matches the adapter code and that mutating any pinned field causes verification to fail.

## 4. Verification Before PR

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

1. Remove any stray `__pycache__` directories under `src/`, `tests/`, and `scripts/`.
2. Run `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all` and confirm all 13 gates (`patch_guard`, `hygiene`, `vacuity`, `drift`, `runtime_lint`, `itf`, `lint`, `types`, `quint`, `test`, `arch`, `docs`, `locks`) exit `0`.
3. Include the gate receipt path and exact command output in your PR description.
