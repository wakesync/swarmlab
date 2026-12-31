# Ledger transactions

Several local processes may share one ledger. `<ledger>/ledger.sqlite3` is the
authority for problems, attempts, receipts, batch order and niche archives once a
fleet runner has started on that ledger.

## Guarantee

One finished verification is one SQLite transaction: attempt, ordered receipts,
relay position, promotion decision and niche update commit together or not at all.
The niche archive only indexes the evidence. If the stored archive is invalid, or the
updated one cannot be encoded, the niche update is skipped and reported as
`niche.error`, and the rest of the publication still commits atomically.

- Promotion is decided inside the transaction from the stored receipts and the
  caller's current policy. The stored decision is an audit label and is never read
  back as an input.
- Cancellation is checked before every `COMMIT` try. After `COMMIT` the result stands.
- A publication ID makes owner retries idempotent. A new ID records a deliberate
  repeat measurement.
- The RLVR server keeps a finished verification and its publication ID on the
  environment until the commit is confirmed. A repeated `/env/score` publishes that
  same evidence and does not run the Witness again.
- Stored bytes are checked against their content hash and canonical form on read.

## Durability

Local disk only. The database uses the rollback journal (`journal_mode=DELETE`)
with `synchronous=EXTRA`. The durability point is `COMMIT` returning. WAL is not
used because supported interpreters still link SQLite releases with the upstream
[WAL-reset bug](https://www.sqlite.org/wal.html), which needs several connections
writing at once.

A SIGKILL or power loss before `COMMIT` loses that episode's finished verification.
The evidence is only in memory until then. Nothing partial is visible.

Trajectories and transcripts are optional files written after `COMMIT` and labelled
from the committed decision. Losing them never changes the result.

## Waiting and failure

| Case | Result |
| --- | --- |
| Busy database | Bounded, cancellable retry: 15 s for reads, 60 s at startup, 300 s for a publication |
| Disk full or I/O error | Rolled back, evidence kept in memory and retried within the 300 s budget |
| Busy budget exhausted | `infra_error_reason: snapshot_lock_timeout`. Never a candidate failure. Before the first agent dispatch of the process it is backpressure: no stall, no breaker strike. After it, see [Timeouts after dispatch](#timeouts-after-dispatch) |
| Other budget exhausted | `infra_error_reason: ledger_unavailable`. Counts toward the infrastructure breaker, not as a stall unless the breaker is off |

RLVR `/env/score` returns HTTP 503 with the same reason when the budget is exhausted,
and can be retried until the environment is closed. After a stop or close request, a
blocked publication is given 5 more seconds and is then abandoned as unconfirmed.

### Timeouts after dispatch

A restart after the first agent dispatch can pay for the same work again. So a database
lock timeout or a full Witness queue is then an infrastructure error for the portfolio:

- A fleet run that ends on such a timeout exits 1.
- If the run exits 0, for example because it recovered or reached its cap, a reported
  reason gets the suffix `_in_paid_run` and still counts as an error. This includes a
  timeout from before the first dispatch of the same run. A run with a submission or
  promotion reports no reason.
- The suffix `_with_failure` means that nothing was dispatched, but something other than a
  lock timeout broke as well. It also counts as an error.

Errors count toward `infra_error_pause_threshold` (default 5). With the value 0 this
breaker is off, and each error counts as a stall toward `stall_pause_threshold` instead. A
paused hill stays paused until someone resumes it.

The portfolio status shows `backpressure_count`, `backpressure_streak` and
`backpressure_reason` per hill. A busy status write is skipped with a warning.
The shared status file keeps the best known metric. Each runner also writes its own
snapshot under `<status>.runs/`.

## Migration

**Stop every older runner on the ledger first.** An older runner cannot be made to
refuse, because that would need a change to its files.

The first new runner imports the old files in one transaction. They are only read,
never changed or deleted. A crash leaves no schema, so the files stay the authority
and the next start imports again. Concurrent starters wait for one import. The files
are read before the write lock is taken. They are checked again before every `COMMIT`
try, and if one changed the import is rolled back. A runner that imports also compares
the files with the manifest right after `COMMIT`, and refuses to start on a mismatch.

The import stores a manifest in the database: the relative path and SHA-256 of every
imported file under `problems/`, `attempts/`, `receipts/` and `relay/`. At startup a
runner compares it with the files in both directions and refuses to start if any file
was added, edited or deleted. So keep the old files in place after the import. The
check does not detect writes made while a runner is already running, or changes to the
old niche archive file.

## Quorum stops

With `--witness-futility-stop`, a quorum that can no longer win is stopped and a stop
record is stored in the same transaction as its batch. The record names the attempt,
receipts, base, policy, evidence floor, baseline and references, and carries a hash of
its content. Replay checks the hash and batch of every stop on the ledger, even one that no
longer matters to it. Before a stop judges a patch, replay also recomputes the loss from the
receipts. A mismatch is reported as corruption. The hash detects damage and records moved between
batches. It is not a signature: someone who can write the database can forge a record.

Only a stop record makes an under-quorum batch final, and only under the same rules.
If two attempts with the same patch are verified at once, the first judged batch wins. The
later one is stored as a duplicate and can neither promote nor enter the niche archive.
There is one exception. A run that ended in `llm_error` or `worker_error` may publish a full
quorum but may not enter the archive. Its patch is judged for the frontier only, so a later
clean run can still enter a niche with a quorum of its own. A missing or unknown run status
counts as judged for both. A stop is final for both,
whatever the status of its run.
Every other partial batch was interrupted, so its patch can be measured again.

The first stop also raises the ledger schema from 1 to 2. Older code refuses schema 2
instead of measuring a stopped patch again.

| Ledger | Older code | This code |
| --- | --- | --- |
| Schema 1, partial batches from older code | Retryable | Retryable |
| Schema 1, written by this code without a stop | Works as before | Works |
| Schema 2, after the first stop | Refuses every read and write | Stopped patches stay judged |

In a mixed fleet, the first stop makes every older process on that ledger fail, including
verifications it has in flight. So keep the flag off until all of them run this code.
Turning the flag off later stops new records but does not lower the schema.

## Reading and rollback

`LedgerStore` and the CLI read either layout. For tools that parse the files:

```bash
swarmlab export-ledger --ledger <dir> --out <new-dir>
```

Niche archives are exported at their path relative to the ledger. The export fails
before writing anything if a path is absolute, contains `..`, or collides with another
archive or a ledger path. An archive configured outside the ledger has an absolute path.
Pass `--skip-unsafe-niches` to leave such archives out. The output lists them under
`skipped_niches`.

To roll back, stop all runners, export to a new directory and point the older
version at it. The original files are the snapshot from before the import, so using
them directly drops everything published since.

The file layout has no place for stop records, so the export refuses a ledger that has
any. `--drop-stops` accepts the loss and lists the affected attempts under
`dropped_stops`. Older code can then measure those patches again, and one of them could
promote on the new draw. Without a stop record a rollback loses nothing.

The portfolio state file needs the same care. An older supervisor rejects a state
file with the three `backpressure_*` hill fields. Back the file up before upgrading,
or remove those fields from each hill while the supervisor is stopped.
