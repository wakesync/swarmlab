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

### Hostile checker protocol

A Surface C command (`AntiVacuityConfig`, fleet `--hostile-cmd`) must report a judgment. A nonzero exit alone is not a rejection. The Witness runs each command once per replicate, after the primary passes:

| Exit | Entire stdout, with one final LF | Result |
| --- | --- | --- |
| 42 | `SWARMLAB-HOSTILE-V1 REJECT` | mutant rejected, continue |
| 0 | `SWARMLAB-HOSTILE-V1 ACCEPT` | mutant accepted: `Verdict.REJECTED_VACUOUS` |
| anything else | anything | no judgment: `Verdict.ERROR` |

- Both records need empty stderr and a complete run. A timeout, cut output, crash or missing checker is `ERROR`. By default 20 counted errors in a row stop a fleet.
- Give one plain command that ends in `--swarmlab-hostile-v1`, without shell logic, launchers such as `env` or `timeout`, shell names or `NAME=value` prefixes. Others are refused before any spending.
- The flag declares the protocol. It does not make a checker trustworthy. Never import patched code into the judge, and never forward the output or exit code of a child as its verdict.
- Test one accepted and one rejected mutant before spending. [ASR turn-taking runs](asr_turn_taking_runs.md) has a complete example.
- FP2 packs accept only their own reviewed negative controls. Pass the output of `python3 scripts/make_fp2_hostile_command.py <problem_id>` (and optional `--mutant`) as `--hostile-cmd`. It swaps the candidate's editable files for a known soundness bypass and requires the frozen benchmark to reject it. Workers bind the mirror digest for no other hostile command.
- A receipt above `LIMITED` needs these rejections signed by the Witness. An unsigned pass, or an old signature over a generic failure, does not count above `LIMITED`.

## 3. Content-Addressed Pack Locks

1. Pin the canonical fields that define what a score means (`problem_id`, `repo_url`, `direction`, `allowed_paths`, `frozen_paths`, `baseline_metric`, `verifier`, or full task manifests) in `problems/<pack_id>/lock.json`.
2. Provide a fail-closed `verify_*_lock(...)` helper that rejects duplicate JSON keys, missing fields, malformed JSON, and digest drift.
3. Add a unit test asserting that the checked-in `lock.json` matches the adapter code and that mutating any pinned field causes verification to fail.

## 4. Verification Before PR

1. Remove any stray `__pycache__` directories under `src/`, `tests/`, and `scripts/`.
2. Run `python3 -B scripts/gate.py all` and confirm all 7 gates (`lint`, `types`, `quint`, `test`, `arch`, `docs`, `locks`) exit `0`.
3. Include the gate receipt path and exact command output in your PR description.
