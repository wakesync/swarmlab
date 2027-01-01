# FP2 verifier climb, 2026-12-31

The time to verify a FlashProve proof fell from **2.102728 s to 0.939757 s**, a factor of 2.2375. The next candidate, wave 6b, was noise.

The start of that range is a baseline of Dec 29 on an older worker build. It was not rerun next to the final patch. The seven paired steps alone multiply to 2.0168x, starting from patch `60f7f2e0`.

**Evidence tier: `LIMITED`.** This applies to all 17 envelopes, wave 6b included. See [Evidence tier](#evidence-tier).

## Method

- Problem `fp2-verifier-indexer-cpu`, FlashProve base `12e02cc2c09834385fe202cb0fd27a4ec8ac4adf`.
- Every run was on node-03 in a jailed Firecracker guest with 1 vCPU, 8,192 MiB RAM, no network and a read-only root filesystem.
- Each wave ran the previous patch as a control, then the candidate. The score is the median of 5 timed repetitions after 1 warmup. Lower is better.
- A win needs the slowest repetition of the candidate to beat the fastest repetition of its control.

```bash
python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json
```

This command belongs to the FlashProve repository at the base commit above.

## Paired results

| Wave | Control | Control score [min, max] (s) | Candidate | Candidate score [min, max] (s) | Change | Verdict |
| --- | --- | --- | --- | --- | ---: | --- |
| 1 | `60f7f2e0` | 1.893065 [1.887987, 1.900687] | `daefee3c` | 1.747388 [1.744156, 1.769657] | -7.70% | Confirmed |
| 2 | `daefee3c` | 1.749325 [1.746936, 1.761401] | `09fb09f6` | 1.715810 [1.714186, 1.720191] | -1.92% | Confirmed |
| 3 | `09fb09f6` | 1.716605 [1.713999, 1.717489] | `b255c293` | 1.612372 [1.610330, 1.612969] | -6.07% | Confirmed |
| 3b | `b255c293` | 1.611178 [1.609388, 1.614992] | `2b6e55cd` | 1.443339 [1.440976, 1.447967] | -10.42% | Confirmed |
| 4 | `2b6e55cd` | 1.443777 [1.442648, 1.449510] | `4af26721` | 1.248511 [1.247531, 1.292151] | -13.52% | Confirmed |
| 5 | `4af26721` | 1.253122 [1.252231, 1.253966] | `39026cea` | 1.122626 [1.121624, 1.123457] | -10.41% | Confirmed |
| 6 | `39026cea` | 1.118560 [1.116985, 1.128499] | `3b99d116` | 0.939757 [0.938517, 0.940432] | -15.99% | Confirmed |
| 6b | `3b99d116` | 0.938774 [0.937874, 0.939978] | `a9740a9c` | 0.930823 [0.928414, 0.942467] | -0.85% | **Noise** |

The unpatched baseline scored 2.102728 s [2.100951, 2.103204]. The step from there to `60f7f2e0` (1.893065 s, -9.97%) was not paired.

Waves 1 to 4 used worker `178fbfa0ae75ef300ad83e58e36027c718317817`. Waves 5 to 6b used `2654dcdfef690528fd9fd649e516cb24732ae091`. The baseline used a worker build that starts with `0f23fa86`.

## Wave 6b: noise

The median of `a9740a9c` was 0.85% lower than its control. Its slowest repetition (0.942467 s) was slower than the fastest control repetition (0.937874 s), so the rule was not met. `3b99d116` stays the record.

An earlier candidate, `cacefe89`, changed only memory allocation and was also neutral: 1.896969 s against 1.900528 s for a control on the same day. It is not in the envelope folder.

## Correctness checks

Every run verified 3 honest proofs, matched the original verifier on 3 cases and rejected 372 to 374 altered proofs. The contract requires at least 300. The count varies because one probe depends on fresh random keys.

These checks do not prove that the patches are correct for every input.

## Evidence tier

These runs are `LIMITED` (level 2 on a scale of 0 to 4), not `VERIFIED_ORACLE`:

- **No Surface C evidence.** The Witness did not replay hostile controls next to these runs, so no envelope carries a signed hostile attestation. The altered proofs above are a check inside the benchmark and do not replace that.
- **No key pinned in advance.** The public keys below were not independently pinned or published before the runs.
- **No signature that a reader can check.** The envelopes are signed, but these copies lack names that the signatures cover.

A higher tier needs new runs with Surface C replays. Editing these receipts cannot raise it.

## Envelopes

[`fp2-envelopes/`](fp2-envelopes/) holds 17 Witness envelopes: the baseline and both runs of all eight pairs. They contain the original benchmark output, digests and signatures. The host name, worker instance and run name were removed. Those names are part of the signed bytes, so **a reader cannot verify the signatures from these copies**. The [index](README.md#check-the-receipts) explains what the script checks.

| Key | Runs | Ed25519 public key |
| --- | --- | --- |
| `node-03-a` | Baseline | `56cce8d145758c7fe8b5f328333895ce8daa9debb06fd474b932d661b9cb5614` |
| `node-03-b` | Waves 1 to 4 | `a0dad4269821938a02c6d3b37a72648d051b7abd598899f7600106e4e0b2dbfb` |
| `node-03-c` | Waves 5 to 6b | `6e3b2c7e30d055453994f5aa1218388e6b33e145e0c18aff29b9237882a7fb34` |

The key changed with each worker restart.

## Limits

- One machine, and one pair per wave. The control always ran first, so an order effect is possible.
- The score covers this benchmark on one CPU core. It says nothing about proving time or other hardware.
- The final patch was not repeated on a second node.
