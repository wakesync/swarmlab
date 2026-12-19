# fp2-planner-protocol-opt

FlashProve 2 v0.20.0, `formal_lean_host` / `fp2-formal-mirror`.
Minimize `proof_bytes` via `python3 -B scripts/bench_fp2_planner.py`.

The reviewed pin predates the harness. Base, mirror profile, tree or contract changes require review and regeneration of the FP2 v2 lock and replay pins.

CLAIMED_ONLY (not a frontier baseline): RESULTS.md (format IV listed keys): fastest 1K: 23.2 MB (121.0 Lean bits), hidden 1K: 23.6 MB (120.5 bits), bf16 1K: 23.9 MB (120.2 bits), fastest 256K: 101 MB.

The audit, unique, forced and bounds oracles and their transitive planner imports are frozen, including folds, program, tensors, check, rationals, rooms, onefold and progress. The adapter lists the complete frozen closure at the reviewed pin. Search code such as `plan/distance.py` remains editable. Replay rejects all results until a dedicated planner harness is certified.
