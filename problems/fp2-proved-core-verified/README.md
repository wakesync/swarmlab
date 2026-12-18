# fp2-proved-core-verified

FlashProve 2 v0.20.0, `formal_lean_host` / `fp2-formal-mirror`.
Minimize `fv_plain_wall_s` via `python3 -B scripts/bench_fp2_formal_core.py`.

Use `build_fp2_problem("fp2-proved-core-verified", base_sha=...)` with a reviewed commit containing the harness. The initial pin predates the harness. Regenerate with `render_problem_lock` for contract changes; base bumps alone do not change v1 locks.

CLAIMED_ONLY (not a frontier baseline): proved/README.md (plain build single-core median): fastest 1K plain: 0.9s, fastest 256K plain: 7.3s, long-bf16 total plain: 5.7-9.2s.
