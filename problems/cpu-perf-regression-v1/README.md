# CPU regression repair v1

Use the source checkout on Linux. bench.py uses only Python 3.12 stdlib. Importing swarmlab.adapters requires pydantic.
`list_tasks()` returns training tasks only. Reserve `list_tasks('held_out')` for evaluation;
explicitly pass `allow_held_out=True` for evaluation only. Never train on those tasks, results or trajectories. Keep the checkout read-only in Witness.

Give the agent only the output of `materialize_task(task_id, empty_dir)`.
Optimize `solve` in `target.py`, preserving its signature, exact ordered integer output
and immutable tuple inputs. Run `python -B -m unittest` there. The worker permits a subset
of builtins and imports from collections, bisect, heapq, itertools, math, statistics and array.
Do not mutate modules, inspect internals or use external state.

Pass source or a single target.py unified diff to `verify_candidate` against a fresh,
Witness-owned materialization of the assigned ID, not the agent's working directory.
Run only inside a disposable network-disabled, resource-limited guest without secrets.
The parent owns the clock, checks and report. Fresh subprocesses receive only source and inputs.
Process separation and syntax checks are not an OS sandbox.

`verdict='pass'` means correctness, not reward. Each seeded ABBA block checks all four
outputs and records nanoseconds including module setup and response IPC, excluding interpreter startup, compilation,
input generation and comparison. Speedup is median (A1+A2)/(B1+B2), higher is better.
Baseline legs below 100 microseconds invalidate timing. Nine blocks by default. Require `improved` (median at least 1.15x,
lower quartile above 1.05x and changed solve syntax) before rewarding. Manifest headroom is an estimate, not a gate.
