# Lifecycle checks with Quint

These are executable design models, not tests of a running daemon. A failing trace
exhibits a reachable state in the model. A passing `quint run` is bounded sampling,
not an exhaustive proof or a guarantee of fair scheduling.

From the repository root, with Node.js and Quint 0.33.1 (`npm install -g @informalsystems/quint@0.33.1`):

```sh
python3 -B scripts/check_quint.py
```

The [runner](../../scripts/check_quint.py) searches `PATH` and `~/.npm-global/bin`.
It requires both fixed runs to pass, every coverage witness to occur, and each
negative control to exit 1 naming only its intended invariant. The Rust backend
may need to download its evaluator on first use. Only the [pytest integration
check](../../tests/test_quint_specs.py) skips when Quint is absent.

## RLVR: PR #35, first review (20ea52c)

[The server model](../../specs/quint/rlvr_session_lifecycle.qnt) uses daemon IDs
1 and 2, one slot each, independent grading only. `step` reserves the work and
peer slots together; `buggyStep` reserves work first. Reset may run uninterrupted
or interleave with shutdown between reservation, remote create and publication.

- **B1, `inv_no_slot_deadlock`:** With two successful work-only resets, neither
  episode has a free peer. At least one active episode must own or be able to
  acquire a distinct witness without aborting another episode.
- **B2, `inv_no_stranded_session_on_shutdown`:** A late publication misses the
  stop snapshot. The fixed handoff checks `stopping`, cleans up instead of
  publishing, and shutdown waits for pending creates. No live or pending envs
  or allocated slots may remain at `stopped`.
- **B4, `inv_no_lock_order_inversion`:** Close during scoring must not retain
  the registry lock while waiting on the env lock. The trace shows the blocking
  overlap, not a claim that a remote call can never finish.
- `inv_capacity_bounds` compares per-node counters to work and witness owners
  and checks the range 0 to 1.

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

## Replay

These Bash commands reproduce the fixed checks and five **expected failures**.
Keep the capacity check alongside each negative target so Quint names the
violation. Remove `--verbosity=1` to inspect the state sequences.

```bash
r=specs/quint/rlvr_session_lifecycle.qnt
t=specs/quint/jobticket_lifecycle.qnt
opts=(--backend=rust --n-threads=1 --max-samples=2000 --max-steps=40 --verbosity=1)
quint typecheck "$r"
quint typecheck "$t"
quint run "$r" "${opts[@]}" --seed=35 --invariants inv_no_slot_deadlock \
  inv_no_stranded_session_on_shutdown inv_no_lock_order_inversion inv_capacity_bounds \
  --witnesses scored closeDuringScore stopDuringCreate stopped
quint run "$t" "${opts[@]}" --seed=35 --invariants inv_commit_before_launch \
  inv_at_most_one_launch inv_no_release_after_commit inv_single_settlement \
  inv_capacity_accounting inv_deadlines --witnesses afterExpiry recovered redelivered timedOut crashedWithVM

quint run "$r" "${opts[@]}" --seed=8 --step=buggyStep --invariants inv_no_slot_deadlock inv_capacity_bounds
quint run "$r" "${opts[@]}" --seed=1043 --step=buggyStep --invariants inv_no_stranded_session_on_shutdown inv_capacity_bounds
quint run "$r" "${opts[@]}" --seed=555 --step=buggyStep --invariants inv_no_lock_order_inversion inv_capacity_bounds
quint run "$t" "${opts[@]}" --seed=35 --step=buggyStep --invariants inv_commit_before_launch inv_capacity_accounting
quint run "$t" "${opts[@]}" --seed=35 --step=doubleSettleStep --invariants inv_single_settlement inv_capacity_accounting
```
