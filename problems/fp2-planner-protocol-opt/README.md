# fp2-planner-protocol-opt

FlashProve 2 v0.20.0, `formal_lean_host` / `fp2-formal-mirror`.
Minimize `proof_bytes` via `python3 -B scripts/bench_fp2_planner.py`.

Use `build_fp2_problem("fp2-planner-protocol-opt", base_sha=...)` with a reviewed commit containing the harness. The initial pin predates the harness. Regenerate with `render_problem_lock` for contract changes; base bumps alone do not change v1 locks.

CLAIMED_ONLY (not a frontier baseline): RESULTS.md (format IV listed keys): fastest 1K: 23.2 MB (121.0 Lean bits), hidden 1K: 23.6 MB (120.5 bits), bf16 1K: 23.9 MB (120.2 bits), fastest 256K: 101 MB.
