# CPU regression repair v1

Use the source checkout on Linux. The adapter and pack require only Python 3.12 stdlib.
`list_tasks()` returns training tasks only. Reserve `list_tasks('held_out')` for evaluation;
never train on those tasks, results or trajectories. Keep the checkout read-only in Witness.

Give the agent only the output of `materialize_task(task_id, empty_dir)`.
Optimize `solve` in `target.py`, preserving its signature, exact ordered integer output
and immutable tuple inputs. Run `python -B -m unittest` there. The worker permits a subset
of builtins and imports from collections, bisect, heapq, itertools, math, statistics and array.
Do not mutate modules, inspect internals or use external state.

Pass source or a single target.py unified diff to `verify_candidate` against a fresh,
Witness-owned materialization of the assigned ID, not the agent's working directory.
Run only inside a disposable network-disabled, resource-limited guest without secrets.
The subprocess and syntax checks are not a sandbox. Candidate and oracle share a process;
this checks functional shortcuts, not isolation against arbitrary hostile Python.

`verdict='pass'` means correctness, not reward. Each seeded ABBA block checks all four
outputs and records nanoseconds including fresh module initialization, excluding compilation,
input generation and comparison. Speedup is median (A1+A2)/(B1+B2), higher is better.
Baseline legs below 100 microseconds invalidate timing. Require `improved` (at least 1.10x
and changed code) before rewarding. Manifest headroom is an estimate, not a gate.
