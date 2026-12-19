# fp2-proved-fast-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verify_j1_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile proved-fast --reps 5 --warmup 1 --json`.

The reviewed pin (`57fd869ca0baf25d27178803d92d42e98c15c803`) predates `scripts/bench_fp2_verifier.py` (flashprove#328). CPU packs must be re-pinned to a post-#328 base commit with reviewed lock regeneration before live execution.

Single-case corpus deferral relative to flashprove#318: the frozen benchmark stages one offline stored case (`examples/stored`, `corpus_cases: 1`); multi-key and multi-shape corpus expansion is deferred.

Output schema (`fp2_schema: 1`, flat numeric single-line JSON, strict exact key set):
- Common keys: `fp2_schema` (`1`), `bench_reps` (`>= 1`), `pinned` (`1`), `j1_cpus` (`1`), `j8_cpus` (`>= 1`), `alike_ok` (`0|1`), `corpus_cases` (`>= 1`), `honest_verified` (`>= 1`), `differential_identical` (`>= 1`), `altered_rejected` (`>= 9`), `peak_rss_kib` (`>= 1`, measured verify runs only), `build_wall_s`, `verify_wall_s`, `verify_wall_min_s`, `verify_wall_max_s`.
- Profile keys: `same_simd_ok` (`1`), `verify_j1_wall_s`, `verify_j8_wall_s`, `fv_verify_j1_wall_s`, `fv_verify_j8_wall_s`.
- Invariants: integer fields are JSON `int` (not `bool`), timing fields are finite positive JSON `float`, `verify_wall_min_s <= verify_wall_s <= verify_wall_max_s`, `verify_wall_s == verify_j1_wall_s == fv_verify_j1_wall_s`, and `fv_verify_j8_wall_s == verify_j8_wall_s`.

CLAIMED_ONLY (not a frontier baseline): proved/README.md (Xeon 6975P-C, single-core v3/v4 median of 3): fastest 1K: 0.2-0.4s, fastest 256K: 2.2-2.7s, long-bf16 total: 1.7-2.8s; local Witness baseline must be measured on target hardware.
