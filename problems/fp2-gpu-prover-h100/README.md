# fp2-gpu-prover-h100

FlashProve 2 v0.20.0, `gpu_h100` / `fp2-cpu-mirror`.
Maximize `prover_tok_per_s_per_h100` via `python3 -B scripts/bench_fp2_gpu_prover.py`.

Use `build_fp2_problem("fp2-gpu-prover-h100", base_sha=...)` with a reviewed commit containing the harness. The initial pin predates the harness. Regenerate with `render_problem_lock` for contract changes; base bumps alone do not change v1 locks.

CLAIMED_ONLY (not a frontier baseline): README.md (8x H100 Maverick full batches): fastest 1K: 3680 tok/s/H100, fastest 8K: 1630, hidden 1K: 2900, bf16 1K: 852, fastest 128K: 430.
