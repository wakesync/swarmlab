# T1-04: live Firecracker hibernation on one node

**128 logical sessions ran on a worker capped at 24 resident guests, a ratio of 5.33.** All 128 were put to sleep, woken and checked. This is an unsigned report from one host, and waking was slow under load.

The run took place on node-06 on 2027-01-01 from 01:31 to 01:51 UTC, which was the evening of Dec 31 in New York. Worker commit: `2654dcdfef690528fd9fd649e516cb24732ae091`.

## Results

| Stage | Guest shape | Result |
| --- | --- | --- |
| 1: repeated sleep and wake | 1 vCPU, 512 MiB RAM, 128 MiB work disk | 6 of 6 cycles passed on one session |
| 2: density | 1 vCPU, 256 MiB RAM, 64 MiB work disk | 128 of 128 sessions woke with their state intact |

A capture writes the full guest memory and work disk to host tmpfs and ends the Firecracker process. A thaw restores them in a new jail.

After each thaw, the test checked that:

- a file on the work disk and a file in guest memory were unchanged
- the boot ID was the same, so the guest was restored and not booted again
- the guest clock was close to the host clock
- 32 bytes from `/dev/urandom` differed from every earlier sample
- commands still ran as user 1000

## Stage 1: six cycles

While the session slept, the host had no Firecracker process, jailer process or guest cgroup.

| Cycle | Capture (ms) | Thaw and command (ms) | Command in guest (ms) | Clock skew (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11,637.81 | 3,403.80 | 38.52 | -11 |
| 2 | 11,558.85 | 3,406.59 | 37.15 | -10 |
| 3 | 11,604.23 | 3,399.81 | 36.95 | -10 |
| 4 | 11,591.82 | 3,398.21 | 37.10 | -10 |
| 5 | 11,634.17 | 3,420.61 | 37.82 | -10 |
| 6 | 11,577.24 | 3,402.39 | 37.77 | -11 |

The median was 11,598.03 ms for a capture and 3,403.10 ms for a thaw with its command. Capture times leave out the grace period before a capture starts. That period grew from about 1 s to 30 s because the test woke the session soon after each sleep, which triggers a guard against thrashing.

## Stage 2: density

| Measure | Value |
| --- | ---: |
| Resident cap | 24 |
| Peak logical sessions | 128 |
| Peak resident sessions | 23 |
| Peak Firecracker processes | 24 |
| Peak sleeping sessions | 107 |
| Real thaws | 128 |
| Real captures | At least 232 |
| Distinct random samples | 256 of 256 |
| Largest clock skew | 40 ms |
| Errors, quarantined sessions, worker restarts | 0, 0, 0 |
| Total time | 817.44 s |

The capture count is a minimum: 128 before the second turn, plus the 104 sessions asleep at the end.

"Errors" does not include temporary refusals, such as for lack of a free slot. The client retried 5,110 create calls and 268 wake calls until they succeeded.

### Latency

| Operation | Count | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Create from warm snapshot, accepted call only | 127 | 122.31 | 168.22 | 181.62 | 203.54 |
| First turn, guest resident | 128 | 17.92 | 26.34 | 38.44 | 39.09 |
| Second turn, command in guest only | 128 | 42.75 | 54.33 | 61.33 | 61.68 |
| **Second turn, as the client saw it** | 128 | **15,462.96** | 15,816.34 | 15,825.87 | 15,828.21 |

- **A wake took about 15.5 s at the median.** Four clients woke sessions at once, and two IO workers first had to capture other guests to free slots.
- The create row leaves out the first session (about 1.3 s) and all waiting for a slot. With waiting, the slowest create took 58.8 s.

### Host memory

| Measure | Value |
| --- | ---: |
| Peak checkpoint storage | 41,643.68 MiB |
| Peak tmpfs use | 62,866 of 163,840 MiB (38.37%) |
| Lowest available host RAM | 189,780 MiB |

Tmpfs use stayed below the 70% watermark, and the worker never left its normal pressure mode. Behavior under memory pressure was therefore not tested.

## Pinned files

The worker checks these against its manifest before it enables checkpoints.

| File | SHA-256 |
| --- | --- |
| Guest kernel 6.1.102 | `cf42303c29e8c4a02798f357ba056c5567baf074aaed4eec78c997fb9df08cf9` |
| Guest root filesystem with the helper | `53fb9427653e8d77cab0c5e7b8dd81edf75a36fcaacb1f717662066d06198656` |
| Firecracker v1.18.0 | `b33f46cd6d88834cf6a4f8d184f08f219809c636236bffd286d233a60602a2ba` |
| Privileged guest helper | `f5fbf3947f6cd0e5e00e506ba37f47dfdaeb0657a4e699f65bf165895c239f5b` |

Two more guest files were recorded for reference:

| File | SHA-256 |
| --- | --- |
| Guest command agent | `728d004fbd3ead8571fb59d8795d6c2efb08f89a5454f965750ae48c80039865` |
| Guest init | `7a5990d72943cbce515b608817ccd2b1abba0f7c514cc1c9b23b4bf20840f233` |

The helper pauses work, sets the clock and reseeds the random number generator. It has no function for running commands. The first live capture was refused because two host directories had the wrong permissions. The permissions were corrected and the check was left as it was.

## Cleanup

Afterwards node-06 had no guests, jails, open sessions or checkpoints. It went back to its earlier worker setup with the original root filesystem, **so checkpoint hibernation is not switched on there now**.

## Limits

- One host and one run of each stage. Nothing here shows hibernation across several nodes.
- node-01 to node-05 use thin pools, and the worker refuses checkpoints on those.
- 128 is the highest logical count tested. 600 to 1,000 logical sessions remain unproven.
- The turns were light: small files, a clock read and random bytes. Builds and large memory changes were not tested.
- Captures are full copies, so they take longer as guests grow.
- The guest helper, the root filesystem and the test scripts are not in this repository. A reader cannot rerun this, and no independent review of the helper is published.
