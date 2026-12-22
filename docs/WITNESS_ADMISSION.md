# Shared Witness admission

For the default portfolio subprocess dispatcher, add these top-level manifest fields:

```json
{
  "witness_admission_dir": "/var/lib/swarmlab/witness-admission",
  "witness_admission_limit": 1,
  "witness_admission_timeout_s": 1800
}
```

The directory alone enables the two defaults shown. Equivalent portfolio CLI overrides are `--witness-admission-dir`, `--witness-admission-limit` and `--witness-admission-timeout-s`. Keep each hill's dedicated `--worker`, `--witness-host`, `--witness-concurrency 1` and evidence settings. Do not interpret the number of pins as a timing qualification. Keep K at one until measured controls justify changing it.

Use a private, writable local Linux filesystem, one coordinator, one directory and one limit across **all** clients of the same host. Drain clients before changing these settings or removing files. The default dispatcher appends a fairness group equal to the hill ID. Standalone fleet runners are unchanged unless given the same directory; they can also pass `--witness-admission-group`. Custom dispatchers must propagate these options themselves.

## Semantics

- A dedicated lane reservation selects an eligible identity. Each individual verification POST then competes for one kernel lock keyed by normalized worker-reported hostname. The client never holds multiple slots for a quorum. The queue orders hills by least recent grant, then tickets by arrival. A short, nonblocking queue mutex serializes selection, not execution. Waiters have separate presence locks so the next contender can discard dead tickets. Persistent slot files are not permits; open file descriptions own the locks.
- The wait budget is per call, not a verifier runtime limit. Include the expected service time of work ahead when sizing it. A wait timeout unwinds before candidate publication, preserves relay stalls and reaches the portfolio's infrastructure circuit breaker via the final JSON summary. It does not count as a verifier timeout.
- Private `witness.admission` metric events report `stage`, `queue_wait_ms`, `verify_wall_ms`, `vm_wall_ms`, `retries_429`, `outcome` and the worker run ID when available. The fleet summary aggregates queue and RPC durations separately. Busy responses and backoff count as waiting, not execution.
- Kernel locks vanish on process death, but remote VMs may survive. Fresh health probes hold back submissions at observed capacity and explicit HTTP 429s back off within the same deadline. Health is not atomic with POST. The cap is strict for cooperating live coordinator clients, not a distributed guarantee for orphaned or external work. Only worker-side pin admission is authoritative for physical capacity. No worker, quorum or attestation policy changes are required.
