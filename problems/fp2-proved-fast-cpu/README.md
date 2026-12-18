# fp2-proved-fast-cpu

FlashProve 2 v0.20.0, `cpu_firecracker` / `fp2-cpu-mirror`.
Minimize `verify_j1_wall_s` via `python3 -B scripts/bench_fp2_verifier.py --profile proved-fast --reps 5 --warmup 1 --json`.

Use `build_fp2_problem("fp2-proved-fast-cpu", base_sha=...)` with a reviewed commit containing the harness. The initial pin predates the harness. Regenerate with `render_problem_lock` for contract changes; base bumps alone do not change v1 locks.

CLAIMED_ONLY (not a frontier baseline): proved/README.md (Xeon 6975P-C, single-core v3/v4 median of 3): fastest 1K: 0.2-0.4s, fastest 256K: 2.2-2.7s, long-bf16 total: 1.7-2.8s; local Witness baseline must be measured on target hardware.
