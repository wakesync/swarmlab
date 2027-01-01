# Bare-metal receipts, 2026-12-31

Results from six bare-metal hosts and one rented GPU machine. Null results and partial passes are listed with the wins. Hosts appear as `node-01` to `node-06`.

## Scorecard

| Run | Commit | Result | Verdict |
| --- | --- | --- | --- |
| [Six-node scale run](6node-360vm-scale.md) | `178fbfa0` | 300 of 300 guests held for 300 s, then 360 of 360 held for 60 s. 4,080 light turns, 0 failures | Pass for resident guests |
| Hibernation stage of the scale run | `178fbfa0` | 0 captures, 0 thaws | **Not run.** The guest helper is missing |
| [FP2 climb, waves 1 to 6](fp2-witness-6wave-climb.md) | `178fbfa0`, `2654dcdf` | 2.102728 s to 0.939757 s, 2.2375x against an unpaired baseline of Dec 29 | 7 of 7 pairs confirmed |
| [FP2 wave 6b](fp2-witness-6wave-climb.md#wave-6b-noise) | `2654dcdf` | 0.930823 s against 0.938774 s, ranges overlap | **Noise, no new record** |
| [Gate 1 on SM120 GPUs](gate1-vast-sm120.md) | vLLM 0.35.0 | 41 of 41 requests served after two overrides, 40 `wo_a` projections emulated | **Partial pass.** The pinned profile failed |
| [V3-E-01 v2, 24 turns](v3e01-24t-v2-autonomous-fleet.md) | `2654dcdf` | Solo 2 verified passes, swarm 0 | **No benefit from the swarm** |

Dates are UTC. V3-E-01 v2 started on Dec 31 and ended on 2027-01-01 at 01:00.

## Check the receipts

```bash
uv run python scripts/verify_public_receipts.py
```

This scans every file here for private data. It also checks that the 17 envelopes agree with themselves, with the pinned patch digests and with the stated verdict of each pair.

**It does not check signatures.** Each envelope has two Ed25519 signatures. The signed bytes contain the host name, the worker instance and the run name. Those are private, so the copies here leave them out, and a reader cannot verify the signatures.

The publisher can, with a private file that holds the missing names:

```bash
uv run python scripts/verify_public_receipts.py --identity-file PRIVATE_FILE
```

| Publisher check before this commit | Result |
| --- | --- |
| Receipt and envelope signatures | 34 of 34 valid |
| Copies with an altered receipt signature | 17 of 17 refused |
| Copies with an altered envelope signature | 17 of 17 refused |
| Copies with an altered metric | 17 of 17 refused |
| Copies with one altered output byte | 17 of 17 refused |

A signature that readers can check needs a separate public receipt from the Witness. The worker does not issue one yet.

## Limits of all runs

- The same operator ran the hosts, the Witness and these checks. Nobody else has repeated them.
- The Witness keys were created when the workers started. They were not published in advance.
- Only the FP2 climb has signed envelopes here. The other three receipts are unsigned reports.
- The FP2 patches are identified by digest but are not published here, so a reader cannot rerun them from this folder.

## Still open

- Hibernation, and therefore 600 to 1,000 logical sessions.
- An RLVR learning curve.
- Alignment with upstream OpenSwarm.
