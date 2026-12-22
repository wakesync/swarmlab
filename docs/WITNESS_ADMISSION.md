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

Use a private, writable local Linux filesystem, one coordinator, one directory and one limit across **all** clients of the same host. Drain clients before changing these settings or removing files. The default dispatcher appends a fairness group equal to the hill ID. Standalone fleet runners are unchanged unless given the same directory; they can also pass `--witness-admission-group`. Portfolio startup checks directory creation and locking. A persistent `limit` symlink pins K; after draining all clients use a fresh directory for a new K. Custom dispatchers and command templates cannot enable admission. `scripts/run_rlvr_pilot.py` bypasses the gate: isolate its verify hosts or run it separately.

## Semantics

- A dedicated lane reservation selects an eligible identity. Each individual verification POST then competes for one kernel lock keyed by normalized worker-reported hostname. The client never holds multiple slots for a quorum. The queue orders hills by least recent grant, then tickets by arrival. A short, nonblocking queue mutex serializes selection, not execution. Waiters have separate presence locks so the next contender can discard dead tickets. Waiters refresh ticket timestamps under the mutex. After ten seconds without refresh, other waiters may pass a frozen ticket, never a locked slot. Persistent slot files are not permits; open file descriptions own the locks.
- The wait budget is per call, not a verifier runtime limit. After a primary replicate returns, subsequent calls get up to four times the configured wait without changing queue order. A shared monotonic deadline stops new admissions at 75% of the configured board lease (three hours by default, including model and verification time). Without a board the deadline is eight hours from the first reservation request. Size verifier runtimes separately; admission does not interrupt a running POST.
- Queue timeouts release reservations without publishing partial evidence, changing stalls or advancing the breaker. Monitor `backpressure_count` per hill. Other admission failures, including sustained probe failures or daemon identity changes, are infrastructure errors and count toward the breaker. Graceful stop drains accepted verification; forced cancellation abandons unpublished work.
- Private `witness.admission` metric events report `stage`, `queue_wait_ms`, `verify_wall_ms`, `vm_wall_ms`, `retries_429`, `outcome` and the worker run ID when available. The fleet summary aggregates queue and RPC durations separately. Busy responses and backoff count as waiting, not execution.
- Kernel locks vanish on process death, but remote VMs may survive. Fresh health probes hold back submissions at observed capacity and explicit HTTP 429s back off within the same deadline. Health is not atomic with POST. The cap is strict for cooperating live coordinator clients, not a distributed guarantee for orphaned or external work. Only worker-side pin admission is authoritative for physical capacity. No worker, quorum or attestation policy changes are required.
