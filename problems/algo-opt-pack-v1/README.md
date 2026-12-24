# Algorithmic Optimization Pack v1 (`algo-opt-pack-v1`)

Standalone Loop 2 Gym and RSI benchmark pack containing 32 deterministic pure-Python algorithmic and systems optimization tasks: 16 `train` tasks and 16 sealed `held_out` tasks (`never_train=true`).

## Splits and Held-Out Firewall

- `load_tasks()` (and `list_tasks()`) returns the 16 `train` tasks by default.
- Requesting `split="held_out"` or `split=None`, or loading, materializing, or verifying (`verify_candidate`) a held-out task, fails closed unless `allow_held_out=True` is explicitly passed for evaluation.
- Canonical task IDs are pack-scoped: `algo-opt-pack-v1:<task_id>`.
- Each task exposes a stable, split-disjoint `problem_family` (`algo-opt-pack-v1:<split>:<task_id>`) compatible with `swarmlab.rlvr.distill.validate_splits()`.
- Never train on held-out tasks, results, or trajectories. Keep the repository checkout read-only inside Witness.

## Task Contract

Give the agent only the output of `materialize_task(task_id, empty_dir)`.
Optimize `solve` in `target.py`, preserving its signature, exact ordered `list[int]` output, and immutable inputs.
Run `python -B -m unittest` inside the materialized directory for public checks.

The Witness worker (`bench.py`) uses only Python 3.12+ stdlib and permits a restricted subset of builtins plus imports from `collections`, `bisect`, `heapq`, `itertools`, `math`, `statistics`, `array`, and `functools`.
Attribute mutation, private/dunder names, and candidate sources over 64 KiB are rejected at compile time; prefer lists, dicts, tuples, and arrays over mutable custom classes.

## Verification and Timing

Pass full `target.py` source or a single `target.py` unified diff to `verify_candidate` against a fresh, Witness-owned materialization of the assigned task ID.
Run verification only inside a disposable network-disabled, resource-limited guest without secrets.

- `verdict="pass"` confirms public tests, hidden edge-case tests, and exact output parity across every timed ABBA leg.
- Each seeded ABBA block checks all four outputs and records nanoseconds including module setup and response IPC, excluding interpreter startup, compilation, input generation, and comparison.
- Fresh 63-bit timing seeds are drawn per run via `secrets.randbits(63)` and returned in `Result.seeds`; pass `replay_seeds` (or `--seeds` on `bench.py`) to replay a prior run deterministically.
- `speedup` is `median((A1 + A2) / (B1 + B2))` (higher is better). Baseline legs below 100 microseconds invalidate timing.
- `improved=True` requires median speedup >= 1.15x, lower quartile > 1.05x, and a changed `solve` AST.
