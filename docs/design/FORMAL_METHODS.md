# Lifecycle checks with Quint

These are executable design models, not tests of a running daemon. A failing trace
exhibits a reachable state in the model. A passing `quint run` is bounded sampling,
not an exhaustive proof or a guarantee of fair scheduling.

With Node.js installed, install Quint 0.33.1 and run the checks from the repository root:

```sh
npm install -g @informalsystems/quint@0.33.1
python3 -B scripts/check_quint.py
```

The [runner](../../scripts/check_quint.py) searches `PATH` and `~/.npm-global/bin`.
It requires both fixed runs to pass, every coverage witness to occur, and each
negative control to exit 1 naming only its intended invariant. The Rust backend
may need to download its evaluator on first use. CI installs the pinned CLI.

The full gate command (`python3 -B scripts/gate.py all`) runs the
[simulation test](../../tests/test_quint_specs.py) in the uncached `quint` gate
and deselects only that test from the general pytest command. Standalone pytest
still runs it. Missing Quint or a version mismatch fails the check.

## RLVR: PR #35, first review (20ea52c)

[The server model](../../specs/quint/rlvr_session_lifecycle.qnt) uses daemon IDs
1 and 2, one slot each, independent grading only. `step` reserves the work and
peer slots together; `buggyStep` reserves work first. Reset may run uninterrupted
or interleave with shutdown between reservation, remote create and publication.

- **B1, `inv_no_slot_deadlock`:** With two successful work-only resets, neither
  episode has a free peer. At least one active episode must own or be able to
  acquire a distinct witness without aborting another episode.
- **B2, `inv_no_stranded_session_on_shutdown`:** A late publication misses the
  stop snapshot. Under the registry lock, reset must reject with 503 once
  stopping, before incrementing pending or acquiring capacity. An accepted HTTP
  handler entering after the snapshot must leave pending and inflight at zero.
  The fixed handoff checks `stopping`, cleans up instead of
  publishing, and shutdown waits for pending creates. No live or pending envs
  or allocated slots may remain at `stopped`.
- **B4, `inv_no_lock_order_inversion`:** Close during scoring must not retain
  the registry lock while waiting on the env lock. The trace shows the blocking
  overlap, not a claim that a remote call can never finish.
- `inv_capacity_bounds` compares per-node counters to work and witness owners
  and checks the range 0 to 1.

The slot counterexample requires two published owners while serving. The
shutdown control requires a live session, not just pending work; the fixed run
also checks `inv_shutdown_drained`. Pair reservation allows only one episode
here. This samples lock overlap, not a wait cycle, score errors, reaping, or
post-create exception cleanup. Buggy mode combines defects.

| Action | PR #35 `env_server.py` at `20ea52c` (before fixes) |
| --- | --- |
| reset | 292-306, `NodePool.acquire` |
| create | 321-327, `create_session` |
| handoff | 373-378, registry publication |
| failed setup | 314-315, 323-330, abstract cleanup |
| score | 435-446, 488-494, witness acquisition |
| finishScore | 496-499, 545-604, verification and release |
| close | 617-628, `_close` lock acquisition |
| drain | 629-642, remote deletion and release |
| stopping / stopped | 236-249, `stop` snapshot and close loop |

At `4849151`, lines 303-309 and 339-345 guard admission and publication.
Lines 241-257 do not explicitly wait for all pending handlers. The model's
fully drained `stopped` is a design requirement, not a claim about that code.

## JobTicket v2

[The ticket model](../../specs/quint/jobticket_lifecycle.qnt) has two
`(issuer_id, nonce)` keys, one writer and one slot. It separates the durable
journal, volatile reservations and tagged VMs. The normal path is `issued ->
held -> committed -> running -> closing -> finalized -> settled`. Only a
pre-launch hold can become `released`. Crash recovery fences attempts, removes
orphans, rebuilds slots and sends ambiguous outcomes to `pending_review` rather
than launching again. A known running VM can resume under its original deadline.

- `inv_commit_before_launch`, `inv_at_most_one_launch` and
  `inv_no_release_after_commit` check execution history across retries, launch
  failures and restarts. `buggyStep` calls launch before durable commitment.
- `inv_deadlines` checks admission at hold and commit in `[1, 6)` and the
  nonrenewable seven-tick budget from hold. The supervisor runs even offline.
  Admission expiry alone does not stop committed work.
- `inv_capacity_accounting` requires online reservations to match held,
  committed, running and closing records, including teardown.
- `inv_single_settlement` counts settlements and hold returns independently
  of delivery attempts. `doubleSettleStep` pays a duplicate receipt again.

Dispatch queues `(key, attemptEpoch, execId)` before VM materialization.
Restart increments the epoch before admission (no further crashes at four).
Each nonce permits one launch call. `pending_review` is terminal: operator
re-approval and relaunch are outside this model. Thus phase alone excludes
old attempts. `complete` requires `committed`, so phase also blocks same-epoch
late completions in `closing` or `finalized`. The epoch and execution ID
comparisons record the intended contract, not independently verified fences.
The negative control bypasses phase too. Three of four draws prefer a subset of
the successors. Some holds wait for admission expiry and crash just before it;
offline holds favor ticks toward expiry. Some committed tickets wait for their
runtime deadline without a VM. Other draws in this subset favor commit, launch
and VM creation, then ticks, acknowledgement of running and a crash just before
the VM deadline. The fourth draw and any draw with an empty subset use the full
set. The replay probe always compares the full set.
`rejectStaleLaunch` consumes delayed invalid attempts. `unfencedStep` admits
one after another key takes the slot, violating `inv_launch_authority`.
Receipt messages carry `(key, execId)` independently of the delivery epoch.
`wrongReceiptStep` accepts a conflicting ID, violating `inv_receipt_identity`.
Sampling requires both rejections, duplicate delivery across restart, a crash
during closing and an actual VM deadline kill. Offline kills can conservatively
lead to review rather than finalization.

Storage durability and witness continuity without host rollback are trusted.
Multi-party issuer accounting, unused-grant expiry reconciliation and concurrent
same-nonce 409 behavior are deferred to implementation. Settlement is atomic;
these runs do not establish issuer conservation or ACK behavior.

## Replay

These Bash commands reproduce the fixed checks and seven **expected failures**.
Both abbreviated replays pair each target with a capacity invariant so Quint
names the violation: `inv_capacity_bounds` for RLVR and `inv_capacity_accounting`
for tickets. The gate checks all eight ticket invariants per ticket control.
Remove `--verbosity=1` to inspect the state sequences.

```bash
r=specs/quint/rlvr_session_lifecycle.qnt
t=specs/quint/jobticket_lifecycle.qnt
opts=(--backend=rust --n-threads=1 --max-samples=2000 --max-steps=40 --verbosity=1)
quint typecheck "$r"
quint typecheck "$t"
quint run "$r" "${opts[@]}" --seed=35 --invariants inv_no_slot_deadlock \
  inv_no_stranded_session_on_shutdown inv_no_lock_order_inversion inv_shutdown_drained inv_capacity_bounds \
  --witnesses scored closeDuringScore stopDuringCreate stopped
quint run "$t" "${opts[@]}" --seed=35 --invariants inv_commit_before_launch \
  inv_at_most_one_launch inv_no_release_after_commit inv_single_settlement \
  inv_capacity_accounting inv_deadlines inv_launch_authority inv_receipt_identity \
  --witnesses afterExpiry recovered redelivered timedOut crashedWithVM staleLaunchRejected \
  staleReceiptRejected redeliveredAfterRestart crashedDuringClosing

quint run "$r" "${opts[@]}" --seed=8 --step=buggyStep --invariants inv_no_slot_deadlock inv_capacity_bounds
quint run "$r" "${opts[@]}" --seed=1043 --step=buggyStep --invariants inv_no_stranded_session_on_shutdown inv_capacity_bounds
quint run "$r" "${opts[@]}" --seed=555 --step=buggyStep --invariants inv_no_lock_order_inversion inv_capacity_bounds
quint run "$t" "${opts[@]}" --seed=35 --step=buggyStep --invariants inv_commit_before_launch inv_capacity_accounting
quint run "$t" "${opts[@]}" --seed=35 --step=doubleSettleStep --invariants inv_single_settlement inv_capacity_accounting
quint run "$t" "${opts[@]}" --seed=35 --step=unfencedStep --invariants inv_launch_authority inv_capacity_accounting
quint run "$t" "${opts[@]}" --seed=35 --step=wrongReceiptStep --invariants inv_receipt_identity inv_capacity_accounting
```
