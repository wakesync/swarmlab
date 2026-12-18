# fp2-gpu-prover-h100

FlashProve 2 v0.20.0, `gpu_h100` / `fp2-cpu-mirror`.
Maximize `prover_tok_per_s_per_h100` via `python3 -B scripts/bench_fp2_gpu_prover.py`.

The reviewed pin predates the harness. Base, mirror profile, tree or contract changes require review and regeneration of the FP2 v2 lock and replay pins.

CLAIMED_ONLY (not a frontier baseline): README.md (8x H100 Maverick full batches): fastest 1K: 3680 tok/s/H100, fastest 8K: 1630, hidden 1K: 2900, bf16 1K: 852, fastest 128K: 430.

Replay rejects all results until a dedicated harness is certified.
