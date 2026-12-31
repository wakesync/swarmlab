# Shared Witness admission

For the default portfolio subprocess dispatcher, add these top-level manifest fields:

```json
{
  "witness_admission_dir": "/var/lib/swarmlab/witness-admission",
  "witness_admission_limit": 1,
  "witness_admission_timeout_s": 7200
}
```

The directory alone enables the two defaults shown. Equivalent portfolio CLI overrides are `--witness-admission-dir`, `--witness-admission-limit` and `--witness-admission-timeout-s`. Keep each hill's dedicated `--worker`, `--witness-host`, `--witness-concurrency 1` and evidence settings. Do not interpret the number of pins as a timing qualification. Keep K at one until measured controls justify changing it.

Use a private, writable local Linux filesystem, one coordinator, one directory and one limit across **all** clients of the same host. Drain clients before changing these settings or removing files. The default dispatcher appends a fairness group equal to the hill ID. Standalone fleet runners are unchanged unless given the same directory; they can also pass `--witness-admission-group`. Portfolio and standalone startup check directory creation and locking. A persistent `limit` symlink pins K; after draining all clients use a fresh directory for a new K. Custom dispatchers and command templates cannot enable admission. `scripts/run_rlvr_pilot.py` bypasses the gate: isolate its verify hosts or run it separately.

## Semantics

- A dedicated lane reservation selects an eligible identity. Each individual verification POST then competes for one kernel lock keyed by normalized worker-reported hostname. The client never holds multiple slots for a quorum. The queue orders hills by least recent grant, then tickets by arrival. A short, nonblocking queue mutex serializes selection, not execution. Waiters have separate presence locks so the next contender can discard dead tickets. Waiters refresh ticket timestamps under the mutex. After ten seconds without refresh, other waiters may pass a frozen ticket, never a locked slot. Persistent slot files are not permits; open file descriptions own the locks.
- The wait budget W is per call (default two hours), not a verifier runtime limit. After a primary returns, subsequent POSTs get 4W (eight hours each), without changing queue order. Without a board the shared deadline remains eight hours from the first reservation request.
- With admission and a board, the configured lease B (default four hours) is the base, not the total. At startup the fleet adds the largest task allowance A: W for an optional screen, W for the first primary, 4W for each remaining primary or hostile command across the configured quorum, plus each command's timeout and 120 seconds overhead per POST. Three primaries with a screen and no hostile commands add 20 hours of waiting plus runtime. New admissions stop at 0.75B + A from board open. Agent time, reservation delays and runtime count toward this absolute ceiling; extraordinary overruns can still exhaust it. Running POSTs are not interrupted. The unique slot expires at B + A, leaving 0.25B for completion. Normal close releases it early; after process death another runner may have to wait the full enlarged TTL. There is no renewal or takeover of expired tokens.
- Continuous failed probes or a hung health check fault after at most 60 seconds (subject to remaining wait); healthy busy probes reset this clock. With admission enabled, transport errors on a POST, including connection refusal, fail the episode rather than switching hosts. The worker error does not reliably prove the first POST never executed. Only explicit 429 is retried. Do not count on transparent multi-host failover.
- On timeout all unpublished results are discarded, not resumed. The timeout event lists `discarded_primary_runs` in order (null for an unavailable ID); use the rollout ID to correlate screen, hostile and primary timings. No partial quorum is credited.
- Queue timeouts release reservations without publishing partial evidence. Before the first agent dispatch of a fleet process they are backpressure and change neither stalls nor the breaker; monitor `backpressure_count` per hill. After it, which is the usual case, the portfolio counts them as infrastructure errors, so a hill with a lasting full queue pauses (see [Timeouts after dispatch](LEDGER_TRANSACTIONS.md#timeouts-after-dispatch)). Other admission failures, including sustained probe failures or daemon identity changes, are infrastructure errors and count toward the breaker. Graceful stop drains accepted verification; forced cancellation abandons unpublished work.
- Private `witness.admission` metric events report `stage`, `queue_wait_ms`, `verify_wall_ms`, `vm_wall_ms`, `retries_429`, `outcome` and the worker run ID when available. The fleet summary aggregates queue and RPC durations separately. Busy responses and backoff count as waiting, not execution.
- Kernel locks vanish on process death, but remote VMs may survive. Fresh health probes hold back submissions at observed capacity and explicit HTTP 429s back off within the same deadline. Health is not atomic with POST. The cap is strict for cooperating live coordinator clients, not a distributed guarantee for orphaned or external work. Only worker-side pin admission is authoritative for physical capacity. No worker, quorum or attestation policy changes are required.

## Stopping early

A promotion always needs the full quorum. These rules only end work that cannot lead to one.

- **Lost quorum (off by default).** `--witness-futility-stop` turns it on. After each replicate from the second on, the agent rereads the frontier and niche references and fills the missing replicates with the best finite value. If that still fails the promotion rule and the niche rule, the remaining replicates are skipped. The samples already taken are published as an under-quorum batch, which can never promote. The stop is stored with the batch, so the patch counts as judged and resubmitting it does not buy another draw. A quorum that ended for any other reason has no stop record and can be retried. The first stop makes the ledger unreadable to older code, so upgrade every process that uses the ledger first (see [Ledger transactions](LEDGER_TRANSACTIONS.md#quorum-stops)). The bakeoff planner always keeps this off, because its solve count needs full quorums. With a quorum of three this can only fire when a reference moves during the run: the first replicate has to win to start the quorum, and one win plus one loss is still open. Larger quorums stop on their own losses.
- **Screen at the promotion bar (off by default).** `--witness-screen-noise-allowance-ratio A` makes the screen show the promotion floor less `A` times the reference, never looser than the reference itself. It replaces `--witness-screen-margin-ratio`. A niche with an incumbent uses the same rule against that incumbent. An empty niche has no floor and keeps the plain comparison. This can miss real wins, so choose `A` from measured screen noise.
- **Audits.** `--witness-screen-audit-fraction F` sends that share of the patches rejected only by the allowance to a full verify. What the plain screen rejects is never audited. The draw is an HMAC of the patch, base, verifier, screen command, allowance, promotion policy and `--witness-screen-audit-seed`, under a random key kept in the ledger, so a resubmission gets the same answer and an agent cannot compute it. Spacing, blank lines, context, hunk positions and index lines do not change the draw. Any other edit does, including a comment, a rename or reordered hunks. An agent that keeps making such edits can still get new draws, but each one needs a new screen, and an audited patch is judged by the normal rules with the full quorum.

`witness.saved` is emitted once per skipped replicate, with reason `quorum_lost` or `screen_below_promotion_bar`. A screen saving counts only the first verify, the one certain to have run. With the allowance set, `witness.screen` also reports `audit`, `audit_cohort` and `default_escalated`, and an audited `oracle.verdict` has `screen_audit`. Every `witness.screen` carries `patch_sha256`, because rejected patches are not in the ledger.

Replay recorded history under both rules, read-only:

```bash
uv run python -B scripts/replay_witness_rules.py RUN_DIR... --allowance 0.005
```
