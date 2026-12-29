# fp2-verifier-indexer-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verifier_batch_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json`.

The pinned commit (`12e02cc2c09834385fe202cb0fd27a4ec8ac4adf`) fixes how `scripts/bench_fp2_verifier.py` stages mutations for differential fuzzing. It keeps the `.thin` suffix and copies any sibling `.seal` and `.thin.late` files.

The benchmark times freshly proved tick circuits and compares the candidate with a base verifier built from `scripts/fp2_base_verifier_src.tar.xz`.

Output schema (`fp2_schema: 1`, flat numeric single-line JSON, strict exact key set):
- Common keys: `fp2_schema` (`1`), `bench_reps` (`>= 1`), `pinned` (`1`), `j1_cpus` (`1`), `j8_cpus` (`>= 1`), `alike_ok` (`0|1`), `corpus_cases` (`>= 1`), `honest_verified` (`>= 1`), `differential_identical` (`>= 1`), `altered_rejected` (`>= 9`), `peak_rss_kib` (`>= 1`, measured verify runs only), `build_wall_s`, `verify_wall_s`, `verify_wall_min_s`, `verify_wall_max_s`.
- Profile keys: `verifier_batch_wall_s`, `compile_circuit_wall_s`.
- Invariants: integer fields are JSON `int` (not `bool`), timing fields are finite positive JSON `float`, `verify_wall_min_s <= verify_wall_s <= verify_wall_max_s`, and `verify_wall_s == verifier_batch_wall_s`.

CLAIMED_ONLY (not a frontier baseline): upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware.
