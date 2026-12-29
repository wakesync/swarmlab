# Formal coverage

These are sampled safety checks, not proofs of liveness or of the deployed Python services. `shadow-stack gate quint itf` runs all models and the replay suite. Both gate paths enforce covered-file SHA-256 digests. The model headers identify drift inputs, not verified implementations. CI runs `scripts/gate.py all`: the Quint gate checks invariants and deliberate faults, and the test gate includes ITF replay.

| State machine | Status | Boundary |
| --- | --- | --- |
| Relay lineage | Sampled R1-R6, bidirectional ITF (`tests/test_relay_itf.py`) | Trusted seed, abstract base/patch digest, prose isolation, strict promotion, cumulative ancestry and reset without ledger writes. Git and Witness execution are outside the model. Under-quorum batches never promote. One that was interrupted leaves its patch retryable, and one with a recorded stop refuses the same patch again. The model tracks the latest partial batch only, and leaves out niches, policy changes and schema versions. That stopping never changes a decision is checked against an exhaustive oracle in `tests/test_witness_decision.py`, not in Quint. |
| `rlvr_session_lifecycle` / `core/rlvr_session` | Quint + Core + ITF | Two one-slot nodes, atomic work and witness reservation, handoff vs stop, score vs close, drain. The fixed relation has at most one work owner. The test exhausts reachable reducer states against an independent Python transcription of the fixed guards, updates and five invariants. It also checks all 41 states of 100 seeded traces, requires all four witnesses and rejects a corrupted slot count. `rlvr/env_server` runs one reducer per logical reservation under the registry lock, with a separate server stop barrier. Retries continue scoring until success or teardown. NodePool still owns physical capacity, same-node and deferred witness modes; RPCs and scheduling are not modeled. |
| `dm_thin_storage` / `core/thin_storage` | Quint + Core + ITF | One template generation, two child IDs and two guests. Exhaustive bidirectional comparison with an independent Python relation plus 100 seeded traces. Checks binding, refs, pressure, mapped teardown, quarantine and restart. Use tmpfs jails: host reboot loses mapper identity, so persistent orphan nodes pin snapshots until offline operator cleanup. Base mapping is abstracted; either watermark means high. VM close queues IDs without taking the pool lock. Until the single maintenance thread journals teardown, the active snapshot still pins its ID and parent; restart retires orphans. Queueing is a model stutter. Scheduling, command deadlines and cached health freshness are shell concerns, not proved. Shutdown tears down sessions first, then shares a bounded drain budget between joining maintenance and a final sweep. Active storage operations retain the journal guard. Fake commands test the shell, not kernel behavior, crash durability or Firecracker boot. |
| `v2_network_grants` / `core/network_grants` | Quint + Core + ITF | Two independent TAP slots, two shared single-use tokens, global 60-second ticks through 120 seconds. Exhaustive bidirectional successor comparison, five guarded regression controls and 100 seeded traces cover generation fencing, installation, duplicate rejection, consumption and restart quarantine. Netdev pins MAC and guest source, not IPv4 destination; inet redirects Steward before generic TLS and drops forwarding. Host tests use fake command execution, nft syntax checks and real Cedar. Journal durability, clock integrity, kernel packet paths and Cedar are not formal proofs. Requires one journal owner, trusted time and stopped guests before teardown. |
| `inference_gateway_lifecycle` / `core/inference_gateway` | Quint + Core + ITF | The runtime calls `permit`, `fence`, `reserve`, `charge`, `settle`, `claim` and `finish`. `Server` and `Lifecycle` run only in ITF tests. Bounded one-slot schedules with one handler and a rival check listener permits, authenticated reservation, reset fencing, token settlement, backend generations and retained replay. Stop closes the listener; accepted handlers can finish and charge. Lost upstream replies and retries can dispatch and charge twice; lost downstream delivery after cache publication can replay free. Usage can exceed the reservation. No provider billing, durable replay or drain guarantee. CLI, shared service guard, sockets, TLS, threads, clocks and concrete eviction are outside the model. |
| `gateway_lease_lifecycle` / `core/gateway_lease` | Quint + Core + ITF | One exclusive slot, two generations, two pins and two keys per generation. Graceful fleet stop closes pool admission only; accepted episodes retain their turns. Escalation or final drain sends the modeled slot stop; final unpin drains. All five invariants checked over Python reachability; exact event, acceptance and post-state comparison with the evaluated Quint relation, 100 seeded traces and five dropped-guard faults. Host retains claims through reset and checks lease identity across pools. Charges count distinct successful client keys, not upstream billing, ambiguous reservations, or durable replay. Fleet shutdown wiring, cancellation cleanup, pool-wide limits, reset I/O and cross-pool exclusion tested, not modeled. |
| `fleet_runner_lifecycle` / `core/fleet_runner` | Quint + Core + ITF | One episode, normal vs bounded stop drain, force cancellation with usage retained, strict jail override across repeated stops and independent signal reader ownership. Runner stop requires settled work; the surrounding signal context may close afterward or during interrupted startup. Exhaustive reducer comparison against independent guards plus 300 seeded Quint traces. Runtime delegates decisions; synchronous reservation can abort before verification. An accepted episode can also end by itself without a publication and without force. The arrival order of the Witness lane is tested in `tests/test_witness_lane.py`, not modeled. Publication is one commit: a batch is visible whole or not at all, evidence is held until the commit settles, an uncertain commit is resolved by its publication ID, and cancellation wins only before commit. Negative controls cover lost, split, duplicated and published-after-cancel batches. A process kill is tested in Python, not modeled. Admission before the episode is accepted, including deferral, retry and the mapping from episode number to problem and model, is tested in `tests/test_fleet_deferral.py`, not modeled. No timing, thread scheduling, OS close success, RPC termination or storage durability proof. |
| `live_gate_lifecycle` / `core/live_gate` | Quint + Core + ITF | Runtime delegates preflight mode and failure decisions, inspection stages, output decisions and delivered-byte dispatch to Core. Strict witness fallback is a shared stateless predicate. The primary verifier step is modeled only; callers are regression-tested. Required read failures block clearance; passing inspection is not a verifier PASS. Exhaustive comparison of the bounded relation (including one refused event per state), seeded ITF replay and fault counterexamples. Fleet drain, reader ownership, jail stop precedence and atomic publication are in `fleet_runner_lifecycle`. Caller ordering, real signals, lock ordering, concurrent ledger writers, conflicting launch options, failed spawn and late completion are regression-tested, not proved. `test_sync_stop_during_verify` covers runner cancellation wiring; the signal test supplies its own ledger cancellation check. No proof of Git or scanner correctness, cache freshness, OS delivery, deadlock freedom, SQLite durability, RPC termination or end-to-end composition. |
| `harness_grounding_lifecycle` / `core/harness_grounding` | Quint + Core + ITF | Two independent lanes. UI lane: two elements, three snapshots and two steps. A ref never moves to another element, an action hits the element it was grounded on, a recorded step names the snapshot it was grounded on, its source matches its kind, and export keeps step order and redacts. Record lane: one training record with at most one fault from build through store or export, nine ordered admission checks, audit and grouping. Each lane is compared exhaustively with an independent Python relation, and 300 seeded traces replay both together. The harness calls the same core functions; `tests/test_harness_grounding_runtime.py` breaks each one and requires a runtime scenario to fail. Assumed, not proved: the scrubber's patterns find a secret, SHA-256 does not collide, and element identity from the driver is right. Tested in Python only: reward arithmetic, regular expressions, JSON parsing, file writes, ledger durability, held-out text matching, audit file contents and advantage normalization. Known gaps: without a ledger a foreign receipt is not noticed. An improving reward must lie between `1` and `1 + min(1, marginal_delta / 1e-9)`, within a `1e-9` tolerance. Its exact size inside that range cannot be checked, because the reference metric is not stored; from a delta of `1e-9` up, the range is the full `[1, 2]`. A swap between the duplicate, baseline and other non-improving PASS rewards cannot be checked either. `CuaTrajectoryStep` holds observation text without a snapshot number, so at runtime the caller must pair the two. An export that redacts keeps the source ID, and the pilot loader refuses that row. `step_idx` values are not required to increase. No path from UI steps to training records exists, so none is modeled. The Claim 1B evaluation in `rlvr_pilot` is outside the model. |
| `multi_host_witness_quorum` / `core/multi_host_witness_quorum` | Quint + Core + ITF | One replay, serialized permits on three hosts under two operators. Capacity, probe and envelope identity, distinct votes, two-vote convergence and retry only on explicit busy refusal. Ambiguous POST defers; approval and rejection fence retries. Assumes trusted registry ownership (one independent operator per host if unspecified). Does not model cross-endpoint scheduling, OS locks, signatures, late bundle dissent or durable publication. MCP checks local attempt binding separately in Python. |
| `worker_witness_pool` / `core/witness_pool` | Quint + Core + ITF | Two distinct physical pins, single-vCPU admission, reservation, activation, clean close or timeout, failed boot and dirty quarantine until empty sweep. Exhaustive reducer parity against independently transcribed transitions plus 100 seeded traces. Assumes serialized transitions, accurate topology and cgroup evidence. Does not model Linux, daemon restart, HTTP or distributed health freshness. |
| `ticket_issuer_outbox_lifecycle` / `core/ticket_issuer_outbox` | Quint + Core + ITF | One nonce, two signers, three worker epochs and one child. A separate three-row journal lane covers checkpoint, lost replies, restore and fork handling. Exhaust each lane against an independent Python transcription and compare every event with evaluated Quint on 24 seeded paths. Eight more traces replay commit and receipt loss through disk journals and the HTTP issuer. The reference store combines closing and finalization; the disk replay does not spawn a child. Check single publication, launch and settlement, dispatch evidence, recovery, truthful zero reports and stored acknowledgements. SQLite CAS, signatures, transport, clocks, parent-death signaling and process teardown are assumptions or runtime tests, not proofs. |
| `cluster_coordinator_lifecycle` / `core/cluster_coordinator` | Quint + Core + ITF, replayed through SQLite | One physical slot, two runs, run-scoped and unscoped owners, up to three leases, three slot tokens and three posts, ticks 0 to 5. Five invariants: one active lease per run and slot with exclusive leases blocking peers; no write from a revoked token, a dead lease or a mismatched receipt; no repeat by one author inside the duplicate window; chain length and spend change only on accepted events; restart fences only what its owner held. **Modeled and replayed through SQLite:** lease acquisition, release and expiry, shard placement, spend against budget, slot token binding and revocation, restart and reopen fencing, receipt-backed coordinator board admission, duplicate suppression, and hash chain length and order. **Not in the Quint state machine:** the full attempt, winner and frontier-promotion lifecycle, `fleet_dvr`, `experiments`, and heartbeat storage. The model reduces a receipt to one matching and one mismatched synthetic failure identity; it has no verdict values, frontier kind or problem identity. `FleetBoard` builds that evidence from the real attempt and receipt. Its matching is verified by Core and runtime tests over every verdict, both note kinds and foreign attempts or problems, not by Quint. `CoordinatorStateStore` and `BoardStore` load the rows an event can touch, call the reducer inside the write transaction and persist the difference; `FleetBoard` writes through them. Tests compare every enabled event with the evaluated Quint relation along 40 sampled traces, check all schedules of up to four steps, and drive 100 seeded traces through both stores with a row comparison after every step, once with board writes sent straight to `BoardStore` and once through the `FleetBoard` finding, failure and frontier methods. Seventeen faults each break one invariant. For fourteen, dropping the same guard in Core makes the stores follow the counterexample, except where the unique index or the spend `CHECK` also stops it. This is sampling, not a proof: the full state space is not exhausted. The model has one node, cohort and agent per run, so several cohorts sharing a slot, agent takeover and wider slot ranges are tested in Python only. Two scoped runs may hold the same physical slot by design. The board and coordinator read separate clocks, assumed to agree and not run backwards. Trusted coordinator notes and milestones posted without a slot token skip the token and duplicate checks. SQLite isolation, signatures, digest values, read scoping and body text are outside the model. |
| `jobticket_lifecycle` / `core/jobticket` | Quint + Core + ITF | Two ticket keys, one writer and execution slot. Check commit before launch, capacity, restart fencing, receipt identity, settlement and deadlines. Durable storage and witness continuity are assumptions. Bidirectional concrete successor comparison against an independent relation exhausts the finite control quotient (not unbounded delivery counts or output history). Replay checks 100 seeded 41-state traces and rejects four guarded Quint counterexamples at their first bad edge. No runtime journal delegation. |
| `task_ownership` / `core/task_ownership` | Quint + Core + ITF | CLI YAML task board, two contributors and one dependency. Create, exclusive claim, direct or owner completion, administrative release and terminal completion. Assumes cooperative atomic per-key operations. Process exit, locking and filename binding are tested, not modeled. No lease or crash durability proof. |
| `harness_turns` / `core/harness_turns` | Quint + Core + ITF | ResearchLoop repair and benchmark arena schedule: two participants, two slots, one graft. Includes shared adapters, unsolved-only selection, proposal timeout quarantine, verification retry, a fixed round parent and a moving local best. Inputs are settled outcomes and ordinal scores; no deadline, thread termination, or shared ledger guarantee. Both harness models compare bounded relations in both directions and replay seeded traces. |
| `durable_recovery` / `core/durable_recovery` | Quint + Core + ITF | Offline round journal and private checkpoint bundles, used by `swarmlab resume` and `verify --bundle`. No live fleet runner uses this journal, so live runs are not covered. Two agents, up to two rounds and one pause: reserved, staged and terminal turns, atomic barrier, crash, reopen, export, cold restore, damaged and cut bundles. Every edge is compared in both directions at two small bounds: 804 states without bundles (cap 1, one round, one pause) and 3,318 with them (cap 0, one round, no pause, so no paid or paused bundle), a larger bound without bundles (29,958 states) only against an independent Python relation, plus 100 seeded traces. The journal takes every admission decision and its only state fold from the core. Seeded walks drive the real journal and real bundles along the same relation. The rewind and fork check, bundle parsing and the replay comparison are modeled and tested, not delegated. `cluster/workspace_replay` has no state machine and is tested only. The budget holds within one restored history: restoring an older export forgets later spending. Hashes do not authenticate the producer, and the summary digest does not show a lost reservation of zero, so such a cut is accepted. Lost journal rows are not modeled: export refuses a gap in the event numbers, which is tested. SQLite, fsync, file locks, gzip, hashing, patch application and workspace content are outside the model. |
| `adapter_subreaper_lifecycle` / `core/adapter_subreaper` | Quint + Core + ITF | One POSIX command, three status-pipe handles and two descendants. Parent timeout or cancellation can stop bootstrap or race an ongoing drain without rewriting the supervisor's observed exit. Exhaustive bidirectional comparison of 1,139 reachable states and enabled edges with Quint, 500 seeded traces and ten Quint faults. Production calls `should_signal_group` and `report_record` in the supervisor and `resolve_supervisor_status` in the adapter. The joint `transition` and `check_invariants` run only in tests. Actual descriptor operations, cancellation pipe lifetime, stream draining and parent exception handling are imperative and tested separately. Status classes abstract exact child codes. Only settlement after an empty tree and closed handles counts as drained. Python tests cover real pipes, signals and Linux adoption. Assumes reliable close and wait evidence; no proof of kernel behavior, eventual teardown, crash recovery or non-Linux adoption. |
| `srps_harness_rsi_lifecycle` / `core/srps_harness_rsi` | Quint + Core + ITF | Two independent lanes. One ticket and receipt, then a single-fault publication audit: signer separation, file digest or baseline mismatch, leakage, support and completeness. Two candidate artifacts, four immutable ledger entries, two looks per promotion. Checks train-only proposer input, verdict release after scoring, stale evidence, gate refusal, history and rollback to the latest eligible reference. Each lane exhausts successors against an independent Python transcription; 300 seeded Rust traces replay both. The composition is a protocol, not a deployed pipeline: tickets do not build bundles, the two publication formats have different requirements, the harness archive does not write the promotion ledger, and rollback is advice. The model assumes independent scores, truthful split labels, verified reference annotations, serialized writers and external pins. File hashes and reported bakeoff statistics must match exactly. SRPS baseline measurements use the declared noise floor; named lock recomputations do not prove execution. No proof of statistical validity, privacy scanning, key custody, storage durability or liveness. |

## Ticket issuer and outbox runtime boundary

Production Python calls `exclusive_identity`, `grant_step`, `continuity`, `judge`,
`quarantines`, `moves_to_conflict`, `in_window`, `key_accepts`, `writable`,
`may_append`, `adoptable`, `resume`, `may_dispatch`, `missing_child_fate`,
`anchor_step`, `reply_step`, `decision_step`, `supervise`, `may_create`,
`may_spawn`, `needs_teardown` and `child_fate` directly.

SQLite predicates, constraints and transactional updates mirror `publishable`,
`reclaimable`, `query_due`, `may_hold`, `advance`, `decision_fits` and `restart_fate`.
Ordered queue selection and rotation mirror `plan_batch` and `requeue`. These are
model counterparts, not calls from production. The reference `Store.takeover`
fences and checks continuity but has no supervisor inventory. It refuses committed,
running or closing admissions and leaves admission closed. The protected worker
reconciles those executions separately against supervisor inventory and dispatch markers.

## Next models in priority order

Every row below is **Imperative / Unmodeled**. These are obligations to test, not guarantees. Paths are relative to `src/swarmlab`; adjacent modules share a row where they participate in one protocol.

| Priority | Module or proposed boundary | Invariant and adverse schedule |
| --- | --- | --- |
| 3 | `sandbox/firecracker`, `openswarm`, worker integration with dm-thin | Bind each CoW snapshot to one guest. Never delete a mounted or referenced device. Reconcile partial creation, failed teardown and restart without recycling a live ID. |
| 4 | `cluster/gateway_cli`, `cluster/service_guard` | Verify startup, bind and bearer policy, shared service connection limits and signal-driven shutdown. These remain regression-tested, not modeled. |

## Remaining runtime boundaries

Status for every row: **Imperative / Unmodeled**. The four abstractions above do not exercise these implementations.

| Modules | Next check |
| --- | --- |
| `sandbox/local`, `docker`, `protocol`, `witness`, `patch_guard`, `anti_vacuity` | Timeout and cancellation must reap descendants. Bind independent verification to the exact patch and reject vacuous success. |
| `harness/arena`, `loop`, `freehand`, `live_agent` (shell) | Test late callback effects, notebook and share I/O, live retry, refinement, precheck and separate stale-port turns. `live_agent` and `freehand` do not use `harness_turns`; their turn limits are separate conditions. No production caller constructs FreehandLoopRunner. Fleet publication and relay promotion models do not cover SQLite tail refresh or arbitrary client resubmission: replay with the same publication ID is idempotent; a new ID can record another batch. |
| `rlvr/env_server`, `spot_gpu_bridge` | Refine the two-node model to real locks, RPC errors and cancellation. Preserve token identity and sample/reward pairing on partial batch failure. |

Schema and signature helpers (`cluster/config`, `ed25519`) are inputs to these protocols, not separate lifecycle models.

`cluster/fleet_dvr` and `cluster/experiments` are not covered by the coordinator model and are not in its drift header. `fleet_dvr` is a stateless projection of events that were already accepted; it admits nothing and does not deduplicate telemetry events. `experiments` is an offline harness that uses `FleetBoard` as a client, so its agent findings pass the modeled checks (its dead-end notes call `post_coordinator_note` directly, skipping token, evidence and duplicate checks), while its scoring and parent selection are plain Python tested in `tests/test_swarm_experiments.py`. `ClusterStateStore` in `cluster/coordinator` keeps the latest heartbeat per node and is also unmodeled.

The signal-handler lint inspects the registered body and direct local or module helper calls. It does not follow arbitrary call chains or dynamic dispatch. Pipe cleanup is a conservative syntactic check, including the adapter's nested finalizers and the fleet dispatcher's single-claim reader pattern.

## Thin storage operating boundary

Use one `DmThinPool(ThinPoolConfig(pool, journal), initialize=True)` only for a freshly
provisioned empty thin pool with a stable unique DM UUID. Keep one canonical journal
in a private durable directory. Never reset or roll it back, replace the pool underneath
it, create aliases or use another writer. Fence prior launchers before reopening with
`initialize=False`: all previous snapshots are orphans. Unknown mappings stop attach.
Ambiguous create acknowledgments and missing delete acknowledgments can pin IDs and
references indefinitely; inspect offline against pool metadata before manual recovery.

Import a trusted immutable empty ext4 template containing `/repo` with
`import_base` and close the provisioning handle. Use a whole-MiB size (32..4096)
matching `work_mib` for empty sessions only. The worker accepts only existing ready base IDs:
`--thin-pool NAME --thin-journal /private/durable/journal --thin-base ID`.
All three flags are required together. Startup takes the launcher namespace lock,
sweeps VM orphans, then opens the journal with `initialize=False` for exclusive
recovery. Never point two journals at one pool. The worker does not provision
pools or verify the contents of a previously imported template.

Interactive sessions boot cold with `stage_work_disk_thin(pool, base)`; they bypass
VM snapshot capture/restore even when requested. **Use a dedicated pool:** every
ready base except the configured empty ID is disposable on restart, once recovered
children unpin it. The worker caches eight repo bases keyed by validated source,
resolved commit and `work_mib` (32..4096 MiB). A cold miss reserves staging and
image space, checks out once and packs `/repo` with `mke2fs -d` without mounting.
Concurrent requests share the import. Hits need neither checkout nor guest transfer.
Idle bases are evicted least recently used; all busy returns 429. Health reports
`thin_pool_bases` including the empty template. Budget pool space for full images
plus child writes. Optional overlays use guest `/tmp` (8 MiB compressed limit).
Verification is unchanged. The operator must
provide a private daemon-controlled jail path with block-device access,
a unique unprivileged UID and an appropriate device
policy. VM close queues retirement in memory without taking the pool lock.
The dedicated `thin-maintenance` thread sweeps queued and retired devices.
Shutdown starts idle teardown before waiting for HTTP or reaper joins. Busy
sessions close as handlers release them or during the final drain. One deadline
bounds the `close()` caller's wait. `main()` waits for the finisher via `wait_closed()`
so interpreter shutdown cannot interrupt cleanup. In-flight HTTP, ticket polls and
storage commands retain their pins and ownership until they return. After sessions
and maintenance drain, the journal guard closes synchronously, then the ticket
enforcer, then namespace locks and the UID lease. An indefinitely wedged external
poll or command retains ownership until cleared or the process receives `SIGKILL`.
Default copy stays on.
No automatic worker selection or snapshot manifest substitution.

### Thin storage host boundary

`firecracker.py` owns the VMM-dead-before-unmap handoff outside the reducer:
both clean and uncertain shutdown enqueue retirement; the durable snapshot pins its ID until cleanup.
A later sweep relies on non-forced mapper removal refusing open devices. Use a
private jail tree on a chroot base mounted without `nodev`, and allowlist the
work disk major/minor for read/write in the VMM cgroup device policy.
Build `scripts/thin_device_policy.c` as `/usr/local/libexec/swarmlab-thin-policy`
(root-owned in a trusted directory, mode 0755). The worker checks VMM membership
and requires cgroup-v2 device BPF attachment before boot. This restricts block
access to the child major/minor, denies block mknod and preserves inherited
restrictions. The host must support this attachment and permit access in ancestors.

`work_disk_allocated_mib()` measures regular-file blocks only. Thin work disks
consume zero ramdisk reservation; checkout staging, artifacts and VM memory remain
budgeted. Health reports data and metadata blocks as `used/total`, pressure,
active and retired counts. Pressure refuses new interactive admissions; this
is not a reservation against future writes. Monitor both watermarks externally.
Kernel behavior, helper installation, guest transport and node density are outside
the reducer proof.

### Dedicated witness routing boundary

`--witness-host a,b` and `--witness-host a --witness-host b` reserve both
self-reported hostnames, never builders. `--witness-concurrency` is a per-host
ceiling (default one); each daemon's advertised slots, quarantine and active
reservations still constrain admission. Async dispatch provisions the ceiling
times the number of unique hosts. The queue bound includes running replays.
Use one pinned daemon per physical host. Selection and failover before reservation
are runtime scheduling, not new lifecycle or pin transitions. The three affected
drift headers track runtime changes; the existing Core and ITF relations remain
unchanged. `test_witness_lane.py` and `test_live_agent_and_rlvr.py` exercise
routing, including concurrent HTTP replay and lazy RLVR allocation.
