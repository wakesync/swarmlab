# fp2-proved-fast-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verify_j1_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile proved-fast --reps 5 --warmup 1 --json`.

The pinned commit (`12e02cc2c09834385fe202cb0fd27a4ec8ac4adf`) fixes how `scripts/bench_fp2_verifier.py` stages mutations for differential fuzzing. It keeps the `.thin` suffix and copies any sibling `.seal` and `.thin.late` files.

The benchmark requests and proof alterations are random, but its valid proof is the stored one, so a patch that recognizes that proof is not caught by timing alone.

Output schema (`fp2_schema: 1`, flat numeric single-line JSON, strict exact key set):
- Common keys: `fp2_schema` (`1`), `bench_reps` (`>= 1`), `pinned` (`1`), `j1_cpus` (`1`), `j8_cpus` (`>= 1`), `alike_ok` (`0|1`), `corpus_cases` (`>= 1`), `honest_verified` (`>= 1`), `differential_identical` (`>= 1`), `altered_rejected` (`>= 9`), `peak_rss_kib` (`>= 1`, measured verify runs only), `build_wall_s`, `verify_wall_s`, `verify_wall_min_s`, `verify_wall_max_s`.
- Profile keys: `same_simd_ok` (`1`), `verify_j1_wall_s`, `verify_j8_wall_s`, `fv_verify_j1_wall_s`, `fv_verify_j8_wall_s`.
- Invariants: integer fields are JSON `int` (not `bool`), timing fields are finite positive JSON `float`, `verify_wall_min_s <= verify_wall_s <= verify_wall_max_s`, `verify_wall_s == verify_j1_wall_s == fv_verify_j1_wall_s`, and `fv_verify_j8_wall_s == verify_j8_wall_s`.

CLAIMED_ONLY (not a frontier baseline): proved/README.md (Xeon 6975P-C, single-core v3/v4 median of 3): fastest 1K: 0.2-0.4s, fastest 256K: 2.2-2.7s, long-bf16 total: 1.7-2.8s; local Witness baseline must be measured on target hardware.
