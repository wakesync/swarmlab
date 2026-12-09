# FlashProve CPU verifier hot path

Problem pack `flashprove-cpu-verifier`, built by `swarmlab.adapters.flashprove.build_flashprove_cpu_verifier_problem`.

## Slice

Target repository: <https://github.com/wakesync/flashprove>.

Goal: reduce the median single-thread wall time of stored-proof verification in the CPU verifier (`verify_wall_s`, direction `minimize`) without changing what the verifier accepts.

The frozen verifier command is `python3 -B scripts/verify_cpu_hotpath.py`. It must:

1. Verify every stored proof and require the expected verdict.
2. Require byte-identical verifier output on the differential cases.
3. Require all 10 altered proofs to be rejected.
4. Print exactly one JSON line, for example `{"verify_wall_s": 2.145, "altered_rejected": 10, "differential_identical": 9}`.

Any failed check exits nonzero, which the Witness records as `fail`.

Status: `scripts/verify_cpu_hotpath.py` is the contract for the wrapper, not a file that exists in FlashProve today. Until a FlashProve commit ships it, a Witness replay of this problem against the real repository ends in `fail` or `error`, never a score. The replay path is exercised offline in `tests/test_flashprove_adapter.py` against a small synthetic repository with the same layout.

## Boundaries

- Editable (`allowed_paths`): `verifier/**`, `prover/**`.
- Frozen (`frozen_paths`): `tests/**`, `research/**`, `scripts/**`, `run_suite.py`, `run_suite_test.py`, `examples/**`, `scales/**`, `problems/**`, plus the nested fixture trees `verifier/tests/**`, `prover/tests/**`, and `prover/examples/**`. The nested entries exist because the broad `verifier/**` and `prover/**` globs would otherwise reach known answers and stored configurations.

The patch guard rejects any patch that touches a frozen path or the verifier command target as `rejected_hostile`, before anything runs.

## Baseline

The default `baseline_metric` is `2.145` s: the `verify_wall_candidate_j1` median (n=12) from result `cpu-verifier-inline-limbs` (PR #27) in FlashProve `research/results.yaml`. That result is `measured, unreplicated`, so the adapter imports it with `ImportedEvidence.CLAIMED_ONLY`. A result marked `replicated` with a file source imports as `ImportedEvidence.MEASURED_REPLAY`, the highest label an import can carry. Imported numbers are reference points only. They never become `VERIFIED_ORACLE` receipts; only a Witness replay can produce a receipt.

## Lock

`lock.json` pins a canonical SHA-256 over `problem_id`, `repo_url`, `direction`, `allowed_paths`, `frozen_paths`, `baseline_metric`, and the full `verifier` spec. Title, description, tags, and `base_sha` are not pinned, so prose edits and base bumps keep the lock. Any change to the verifier or the boundaries breaks it.

Check the lock:

```python
from pathlib import Path
from swarmlab.adapters.flashprove import build_flashprove_cpu_verifier_problem, verify_problem_lock

problem = build_flashprove_cpu_verifier_problem(base_sha="<40-char FlashProve commit>")
verify_problem_lock(problem, Path("problems/flashprove/lock.json"))
```

`verify_problem_lock` raises `FlashProveAdapterError` on a malformed lock, a different `problem_id`, or a differing `spec_sha256`. To change the spec on purpose, regenerate the file with `render_problem_lock(problem)` in the same pull request and say why.
