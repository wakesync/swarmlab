# fp2-verifier-indexer-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verifier_batch_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json`.

Use `build_fp2_problem("fp2-verifier-indexer-cpu", base_sha=...)` with a reviewed commit containing the harness. The initial pin predates the harness. Regenerate with `render_problem_lock` for contract changes; base bumps alone do not change v1 locks.

CLAIMED_ONLY (not a frontier baseline): upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware once scripts/bench_fp2_verifier.py lands.
