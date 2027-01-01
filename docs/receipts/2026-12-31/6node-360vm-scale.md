# Six-node scale run, 2026-12-31

Six hosts ran worker commit `178fbfa0ae75ef300ad83e58e36027c718317817`. This is an unsigned report.

| Stage | Result |
| --- | --- |
| A: 50 guests per node | **Pass.** 300 of 300 held for 300 s, 3,000 of 3,000 turns |
| Step to the configured cap of 60 per node | 360 of 360 held for 60 s, 1,080 of 1,080 turns |
| B: hibernation | **Not run.** 0 captures, 0 thaws, 0 sleeping sessions |
| 600 to 1,000 logical sessions | **Not achieved.** The highest measured count is 360, all resident |

## Setup

- Firecracker guests with 1 vCPU, 1,024 MiB RAM and a 1,536 MiB work disk. Cold boot, no snapshot.
- 4 concurrent calls per node. All nodes waited at a barrier before the hold.
- Load generator settings for stage A: 50 per node, 300 s hold, one round of turns every 30 s. For the cap step: 60 per node, 60 s hold, one round every 20 s. The generator is an operator script and is not in this repository.
- A turn read the user ID and boot ID, then wrote and read one file. **This is not a compute load test.**

## Timing

| Guests | Boot p50 / p95 / p99 (ms) | Turn p50 / p95 / p99 (ms) | Delete p50 / p95 / p99 (ms) | Distinct boot IDs | Failures |
| ---: | --- | --- | --- | ---: | ---: |
| 300 | 787.6 / 991.4 / 1477.3 | 17.3 / 24.8 / 29.9 | 566.4 / 590.7 / 606.1 | 300 | 0 |
| 360 | 796.4 / 963.0 / 1229.0 | 17.1 / 25.0 / 30.6 | 567.5 / 600.3 / 611.9 | 360 | 0 |

A 12-guest smoke run came first. Its first boots took about 24 to 26 s on each node, so the boot times above are for warm hosts.

## Host memory per guest

Host counters at the end of the hold, compared with the settled state after teardown.

| Node | RAM at 50 guests (MiB) | RAM at 60 guests (MiB) |
| --- | ---: | ---: |
| node-01 | 88.3 | 87.2 |
| node-02 | 88.5 | 88.2 |
| node-03 | 88.8 | 88.4 |
| node-04 | 87.5 | 88.4 |
| node-05 | 84.8 | 84.2 |
| node-06 | 112.0 | 113.2 |

These are idle guests. Busy guests need more.

## Why hibernation did not run

This describes the state during this run. A later run [tested hibernation on node-06](t104-live-hibernation-density.md) with a new guest image.

The host side is in the repository. The guest side was in none of the deployed images:

- The host needs a privileged helper in the guest that can pause work, set the clock and reseed the random number generator. Connections to its port closed without a reply on all six nodes.
- A hibernation hint was refused on every node with the reason `non_quiesceable`.
- The runtime needs the pinned digest of a reviewed helper. There was no helper to pin, and no digest was made up.
- The worker refuses checkpoints together with a thin pool, which node-01 to node-05 use.

## Cleanup

- After stage A, all six nodes matched their own starting state within 15 s.
- After the cap step, five nodes were clean within 15 s. **node-05 was not.** It still had 15 device mappings and logged that its cleanup deadline had passed. It cleared without help about 13 s after the run ended.
- The final check found no guests, jails or open sessions on any node. No worker restarted.

## Limits

- 60 guests per node is the configured cap, not a measured hardware limit.
- node-05 had a different FlashProve root filesystem image from the other five. node-06 had no thin pool.
- One run of each stage, with light turns.
