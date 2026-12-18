# fp2-verifier-indexer-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verifier_batch_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json`.

The reviewed pin predates the harness. Base, mirror profile, tree or contract changes require review and regeneration of the FP2 v2 lock and replay pins.

CLAIMED_ONLY (not a frontier baseline): upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware once scripts/bench_fp2_verifier.py lands.
