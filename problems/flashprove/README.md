# FlashProve CPU verifier hot path

Problem pack `flashprove-cpu-verifier`, built by `swarmlab.adapters.flashprove.build_flashprove_cpu_verifier_problem`.

## Slice

Target repository: <https://github.com/wakesync/flashprove>.

Goal: reduce the median single-thread wall time of stored-proof verification in the CPU verifier (`verify_wall_s`, direction `minimize`) without changing what the verifier accepts.

FlashProve ships [`scripts/verify_cpu_hotpath.py`](https://github.com/wakesync/flashprove/blob/55c9c0dd892d41b34d6a92bac29ca11c002a817b/scripts/verify_cpu_hotpath.py). The pack runs `python3 -B scripts/verify_cpu_hotpath.py` through a [locked stdout check](../../src/swarmlab/adapters/_flashprove_verifier.py) embedded in the verifier command. The Witness timeout is 1200 seconds, 300 seconds above the upstream default job budget (`DEFAULT_TOTAL_TIMEOUT_S = 900`), so a slow run ends with the upstream diagnostic failure instead of racing the Witness kill. Fleet callers must forward `verifier.timeout_seconds`: the worker daemon's `/v1/verify` `timeout_s` and `FirecrackerVM.exec` both default to 120 seconds, which would cut every FlashProve run short. The guest needs no SwarmLab installation.

The upstream script builds `cp_verify` with the pinned `verifier/build.sh`, verifies 4 stored proofs, compares timing-free normalized output against 9 frozen differential references, and requires all 10 altered proofs to be rejected. It times `-j 1` verification of `examples/accepted-proof` by default, with one warmup and five timed runs. Upstream also supports held-out proofs with trusted references.

Success requires exit zero and one flat numeric JSON line. The pack validates the full schema at `55c9c0dd` before forwarding anything to the Witness:

- `verify_wall_s` is the finite, strictly positive median in seconds, between `verify_wall_min_s` and `verify_wall_max_s`. `verify_cpu_s` and `build_wall_s` are diagnostic times.
- Integer counts must be `stored_proofs_verified=4`, `differential_identical=9`, and `altered_rejected=10`. There is no `altered_total` field.
- `bench_reps` must be an integer from 1 to 100. The pack requires `pinned=1` even though upstream offers an unpinned opt-out. `heldout_used` is 1 for a positive `heldout_pool_size` and 0 otherwise.

Malformed, duplicate, missing, extra, or non-finite fields and failed checks produce no score. Upstream failures exit nonzero with a diagnostic on stderr and empty stdout. CPU affinity does not establish isolation or E4 evidence. The outer Witness must enforce isolation, resource limits, and teardown. [Offline tests](../../tests/test_flashprove_adapter.py) exercise the contract against a synthetic repository, not a hardware baseline.

## Boundaries

- Editable (`allowed_paths`): `verifier/**`, `prover/**`.
- Frozen (`frozen_paths`): `tests/**`, `research/**`, `scripts/**`, `run_suite.py`, `run_suite_test.py`, `examples/**`, `scales/**`, `problems/**`, the pinned build recipe `verifier/build.sh`, plus the nested fixture trees `verifier/tests/**`, `prover/tests/**`, and `prover/examples/**`. The nested entries exist because the broad `verifier/**` and `prover/**` globs would otherwise reach known answers and stored configurations.

The patch guard rejects any patch that touches a frozen path or the verifier command target as `rejected_hostile`, before anything runs.

## Baseline

The default `baseline_metric` is `2.145` s: the `verify_wall_candidate_j1` median (n=12) from result `cpu-verifier-inline-limbs` (PR #27) in FlashProve `research/results.yaml`. That result is `measured, unreplicated`, so the adapter imports it with `ImportedEvidence.CLAIMED_ONLY`. A result marked `replicated` with a file source imports as `ImportedEvidence.MEASURED_REPLAY`, the highest label an import can carry. Imported numbers are reference points only. They never become `VERIFIED_ORACLE` receipts; only a Witness replay can produce a receipt.

## Lock

`lock.json` pins a canonical SHA-256 over `problem_id`, `repo_url`, `direction`, `allowed_paths`, `frozen_paths`, `baseline_metric`, and the full `verifier` spec. Title, description, tags, and `base_sha` are not pinned, so prose edits and base bumps keep the lock. Any change to the verifier or the boundaries breaks it.

Check all pack locks with `uv run --locked python3 -B scripts/spec_lock.py`. To verify just this pack:

```python
from pathlib import Path
from swarmlab.adapters.flashprove import build_flashprove_cpu_verifier_problem, verify_problem_lock

problem = build_flashprove_cpu_verifier_problem(base_sha="55c9c0dd892d41b34d6a92bac29ca11c002a817b")
verify_problem_lock(problem, Path("problems/flashprove/lock.json"))
```

`verify_problem_lock` raises `FlashProveAdapterError` on a malformed lock, a different `problem_id`, or a differing `spec_sha256`. To change the spec on purpose, regenerate the file with `render_problem_lock(problem)` in the same pull request and say why.

## Narrow CPU export

Use Git 2.30+ for `rev-parse --end-of-options`. The SHA-256 test also needs
`git init --object-format=sha256` (introduced in Git 2.29) and skips if that
feature is unavailable.

Run the mirror under the same UID that owns the trusted source clone. The
export ignores global and system Git configuration, including `safe.directory`
exceptions. If Git reports dubious ownership, the export stops without retrying.
Use a trusted clone owned by the mirror account rather than overriding Git's
ownership check.

Use `build_narrow_mirror(repo, destination, base_sha=problem.base_sha)` from
`swarmlab.adapters.flashprove_mirror` with a trusted local Git repository and
an absent destination in a private, exclusive parent. Supply the full lowercase
commit ID (40 hex digits for SHA-1 or 64 for SHA-256). The export and audit
require `0755` directories, including the root. Staging time includes publication
and temporary directory cleanup. The mirror contains committed blobs only,
including `blocks/` headers and the pinned differential references required by
`55c9c0dd`. This is a plain tree, not a Git remote or a replacement for a
worker that requires Git history. All links in selected trees are rejected.

Keep the returned `MirrorManifest` and its `to_json()` receipt outside the
export. Call `verify_narrow_mirror(destination, manifest, base_sha=problem.base_sha)`
on an idle, unmodified copy before patching. Supply the same `budget=MirrorBudget(...)`
to both calls (defaults: 128 MiB, 5,000 files, 10 seconds, no `lean/`). The digest
covers relative names, modes and file hashes, not elapsed time. Trust the receipt
separately: the audit cannot authenticate a replaced receipt or measure network
transfer. Local staging time is not a six-node benchmark.

`normalize_metrics(stdout, {"instructions": 123, "ops": 45})` accepts optional
counter keys separately from successful verifier stdout. Only `verify_wall_s`
is primary; `proxy_*` fields are diagnostics, never Witness E4 receipts.
