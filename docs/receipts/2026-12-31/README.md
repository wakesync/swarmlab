# Bare-metal receipts, 2026-12-31

Results from six bare-metal hosts, one rented GPU machine and one cloud GPU. Null results and partial passes are listed with the wins. Hosts appear as `node-01` to `node-06`.

## Scorecard

| Run | Commit | Result | Verdict |
| --- | --- | --- | --- |
| [Six-node scale run](6node-360vm-scale.md) | `178fbfa0` | 300 of 300 guests held for 300 s, then 360 of 360 held for 60 s. 4,080 light turns, 0 failures | Pass for resident guests |
| Hibernation stage of the scale run | `178fbfa0` | 0 captures, 0 thaws | **Not run.** The deployed images had no guest helper |
| [T1-04 hibernation on one node](t104-live-hibernation-density.md) | `2654dcdf` | 128 logical sessions on 24 resident slots, 128 thaws, at least 232 captures, 0 errors. Median wake under load 15.5 s | Pass on node-06 only |
| [FP2 climb, waves 1 to 6](fp2-witness-6wave-climb.md) | `178fbfa0`, `2654dcdf` | 2.102728 s to 0.939757 s, 2.2375x against an unpaired baseline of Dec 29. The paired steps multiply to 2.0168x | 7 of 7 pairs confirmed. Evidence tier **`LIMITED`**: no Surface C replays, keys not pinned in advance |
| [FP2 wave 6b](fp2-witness-6wave-climb.md#wave-6b-noise) | `2654dcdf` | 0.930823 s against 0.938774 s, ranges overlap | **Noise, no new record** |
| [Gate 1 on SM120 GPUs](gate1-vast-sm120.md) | vLLM 0.35.0 | 41 of 41 requests served after two overrides, 40 `wo_a` projections emulated | **Partial pass.** The pinned profile failed |
| [V3-E-01 pilot, 8 turns](v3e01-24t-v2-autonomous-fleet.md#pilot-8-turns) | `178fbfa0` | Solo 0 verified passes, swarm 1 | One `LIMITED` pass, not promoted. No conclusion |
| [V3-E-01 v1, 24 turns](v3e01-24t-v2-autonomous-fleet.md#v1-24-turns) | `178fbfa0` | Solo 4 verified passes, swarm 0 | **No benefit from the swarm.** All passes `LIMITED`, not promoted |
| [V3-E-01 v2, 24 turns](v3e01-24t-v2-autonomous-fleet.md) | `2654dcdf` | Solo 2 verified passes, swarm 0 | **No benefit from the swarm** |
| [V1-E-06 LoRA and RL pilot](v1e06-live-gpu-lora-rlvr-pilot.md) | Qwen2.5-Coder-1.5B | Held-out loss 0.3310 to 0.2818 on 4 prompts, 95% interval includes zero. Cost $0.0386 | **Training path ran.** No proven model gain |
| [V1-E-06 Loop 2](v1e06-loop2-rlvr.md) | Qwen2.5-Coder-1.5B | Held-out passes 2 of 8 for the base model, 3 of 8 in both supervised arms, 3 of 8 after RL. Cost $0.0239 | **Not a valid test of verification.** 143 of the 144 "unverified" trajectories had passed replay. No gain from RL. The grader rejected correct `**` answers. RL samples regraded from 12 and 19 of 48 to 18 and 22 of 48, not a verified learning curve. Needs a real control and a rerun with several seeds |

Times are UTC. V3-E-01 v2 started on Dec 31 and ended on 2027-01-01 at 01:00. The T1-04 run and both V1-E-06 runs took place on 2027-01-01 between 01:20 and 02:25, still Dec 31 in New York.

## Check the receipts

```bash
uv run python scripts/verify_public_receipts.py legacy
```

This scans every file here for private data. It also checks that the 17 envelopes agree with themselves, with the pinned patch digests and with the stated verdict of each pair. It recomputes both speedups of the FP2 climb and checks that the report states them and the `LIMITED` tier.

**It does not check signatures.** Each envelope has two Ed25519 signatures. The signed bytes contain the host name, the worker instance and the run name. Those are private, so the copies here leave them out, and a reader cannot verify the signatures.

The publisher can, with a private file that holds the missing names:

```bash
uv run python scripts/verify_public_receipts.py legacy --identity-file PRIVATE_FILE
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
- Only the FP2 climb has signed envelopes here. The other six receipts are unsigned reports.
- The FP2 envelopes are `LIMITED` evidence. They have no Surface C hostile replay attestations.
- The FP2 patches are identified by digest but are not published here, so a reader cannot rerun them from this folder.

## Still open

- Hibernation on more than one node, and 600 to 1,000 logical sessions.
- Surface C hostile replays for the FP2 record, with Witness keys pinned before the run.
- A Loop 2 rerun with a real unverified control, the fixed grader, several seeds and more held-out tasks, then one on real patches with a Witness reward.
- V3-E-01 v3, the next solo against swarm run. It was in progress when this was written.
- Alignment with upstream OpenSwarm.
