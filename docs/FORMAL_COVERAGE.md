# Formal coverage

These are sampled safety checks, not proofs of liveness or of the deployed Python services. `shadow-stack gate quint itf` runs both models and the replay suite. Both gate paths enforce covered-file SHA-256 digests. The model headers identify drift inputs, not verified implementations. CI runs `scripts/gate.py all`: the Quint gate checks invariants and deliberate faults, and the test gate includes ITF replay.

| State machine | Status | Boundary |
| --- | --- | --- |
| `rlvr_session_lifecycle` / `core/rlvr_session` | Quint + Core + ITF | Two one-slot nodes, atomic work and witness reservation, handoff vs stop, score vs close, drain. The fixed relation has at most one work owner. The test exhausts reachable reducer states against an independent Python transcription of the fixed guards, updates and five invariants. It also checks all 41 states of 100 seeded traces, requires all four witnesses and rejects a corrupted slot count. It does not drive `rlvr/env_server`. |
| `jobticket_lifecycle` | Quint only | Two ticket keys, one writer and execution slot. Check commit before launch, capacity, restart fencing, receipt identity, settlement and deadlines. Durable storage and witness continuity are assumptions. No Python parity yet. |

## Next models in priority order

Every row below is **Imperative / Unmodeled**. These are obligations to test, not guarantees. Paths are relative to `src/swarmlab`; adjacent modules share a row where they participate in one protocol.

| Priority | Module or proposed boundary | Invariant and adverse schedule |
| --- | --- | --- |
| 1 | `cluster/fleet_runner`, `live_gate` | Async witness completion cannot publish twice or outlive drain. First signal stops admission, second forces shutdown without re-entering a lock. Test jail policy precedence over conflicting launch options, failed spawn and late completion. |
| 2 | `cluster/worker_daemon` | Admission must reserve capacity before launch. Model cpuset witness pool isolation, concurrent close, timeout, failed boot and exactly-once slot return. |
| 3 | `sandbox/firecracker`, `openswarm`, proposed dm-thin storage | Bind each CoW snapshot to one guest. Never delete a mounted or referenced device. Reconcile partial creation, failed teardown and restart without recycling a live ID. |
| 4 | `cluster/coordinator`, `board`, `fleet_board`, `fleet_dvr`, `experiments` | Unique live lease per slot across reconnect and expiry. Stale signed writes cannot take ownership. Duplicate telemetry must not create duplicate findings. |
| 4 | `cluster/evidence_outbox`, `resume`, `recovery_bundle`, `workspace_replay` | Retry after lost ACK must preserve the acknowledged prefix. Only sealed rounds advance replay; reject partial or mismatched restore. |
| 4 | `cluster/gateway_lease`, `inference_gateway`, `turn_router`, `gateway_cli`, `service_guard` | Pin attempts until completion, fence old generations and avoid double charging replayed turns. Bound connections and drain on stop. |
| 5 | Proposed v2 nftables/TAP and Steward grant ledger | Quarantine released TAP identities for 60 seconds, including across restart. Fail closed on rule installation failure. Serialize grant consumption, expiry and revocation against duplicate requests. |

## Remaining runtime boundaries

Status for every row: **Imperative / Unmodeled**. The two abstractions above do not exercise these implementations.

| Modules | Next check |
| --- | --- |
| `cluster/ticket_issuer`, `ticket_issuer_http`, `ticket_verify`, `redemption`, `worker_ticket`, `supervisor` | Concurrent same-nonce requests, durable admission CAS, crash between journal and launch, stale receipts, unused grant expiry and child cleanup. |
| `sandbox/local`, `docker`, `protocol`, `witness`, `patch_guard`, `anti_vacuity` | Timeout and cancellation must reap descendants. Bind independent verification to the exact patch and reject vacuous success. |
| `harness/arena`, `board`, `loop`, `freehand`, `live_agent` | Bound turns and repair, serialize task ownership, prevent stale promotion and duplicate submissions after retry. |
| `harness/model_adapter`, `_subreaper` | Close both pipe ends even on spawn failure, preserve exit status, drain descendants under competing signals. |
| `harness/grounding`, `trajectories`, `scrub`, `rlvr_pilot` | Preserve observation/action order and reward identity through redaction, export and dataset splits. |
| `rlvr/env_server`, `spot_gpu_bridge` | Refine the two-node model to real locks, RPC errors and cancellation. Preserve token identity and sample/reward pairing on partial batch failure. |

Schema and signature helpers (`cluster/config`, `ed25519`) are inputs to these protocols, not separate lifecycle models.

The signal-handler lint inspects the registered body and direct local or module helper calls. It does not follow arbitrary call chains or dynamic dispatch. Pipe cleanup is a conservative syntactic check, including the adapter's descriptor transfer and the fleet dispatcher's single-claim reader pattern.
