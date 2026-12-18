# fp2-verifier-indexer-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verifier_batch_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json`.

The reviewed pin (`57fd869ca0baf25d27178803d92d42e98c15c803`) predates `scripts/bench_fp2_verifier.py` (flashprove#328). CPU packs must be re-pinned to a post-#328 base commit with reviewed lock regeneration before live execution.

Single-case corpus deferral relative to flashprove#318: the frozen benchmark stages one offline stored case (`examples/stored`, `corpus_cases: 1`); multi-key and multi-shape corpus expansion is deferred.

Output schema (`fp2_schema: 1`, flat numeric single-line JSON, strict exact key set):
- Common keys: `fp2_schema` (`1`), `bench_reps` (`>= 1`), `pinned` (`1`), `j1_cpus` (`1`), `j8_cpus` (`>= 1`), `alike_ok` (`0|1`), `corpus_cases` (`>= 1`), `honest_verified` (`>= 1`), `differential_identical` (`>= 1`), `altered_rejected` (`>= 9`), `peak_rss_kib` (`>= 1`, measured verify runs only), `build_wall_s`, `verify_wall_s`, `verify_wall_min_s`, `verify_wall_max_s`.
- Profile keys: `verifier_batch_wall_s`, `compile_circuit_wall_s`.
- Invariants: integer fields are JSON `int` (not `bool`), timing fields are finite positive JSON `float`, `verify_wall_min_s <= verify_wall_s <= verify_wall_max_s`, and `verify_wall_s == verifier_batch_wall_s`.

CLAIMED_ONLY (not a frontier baseline): upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware once scripts/bench_fp2_verifier.py lands.
