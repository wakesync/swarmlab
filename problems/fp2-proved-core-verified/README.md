# fp2-proved-core-verified

FlashProve 2 v0.20.0, `formal_lean_host` / `fp2-formal-mirror`.
Minimize `fv_plain_wall_s` via `python3 -B scripts/bench_fp2_formal_core.py`.

The reviewed pin predates the harness. Base, mirror profile, tree or contract changes require review and regeneration of the FP2 v2 lock and replay pins.

CLAIMED_ONLY (not a frontier baseline): proved/README.md (plain build single-core median): fastest 1K plain: 0.9s, fastest 256K plain: 7.3s, long-bf16 total plain: 5.7-9.2s.

Replay rejects all results until a dedicated harness is certified.
