# V1-E-06 Loop 2: supervised and RL training on a small model

**This run cannot tell whether verification helps.** Arm C was meant to be the unverified control, but 143 of its 144 trajectories had passed the same replay check as arm D. Both arms trained on almost entirely passing patches, so their equal score of 3 of 8 held-out tasks is not evidence for or against verified data.

Reinforcement learning (RL) on top of D also stayed at 3 of 8. A grader bug scored some correct answers as wrong, so the RL rewards are not a valid learning curve. This is an unsigned report.

The run took place on 2027-01-01 at about 02:20 UTC, which was the evening of Dec 31 in New York. It followed the [small pilot](v1e06-live-gpu-lora-rlvr-pilot.md).

## Arm C is not an unverified control

*Correction, 2027-01-01. Earlier versions of this report called C "unverified" without giving its replay results.*

We matched every training row to its saved replay receipt by attempt ID. All 288 patch digests agree.

| | Arm C | Arm D |
| --- | ---: | ---: |
| Rows | 144 | 144 |
| Flag in the training data | `witness_verified=false` | `witness_verified=true` |
| Replay passed | **143** | 144 |
| Replay failed | **1** | 0 |
| Distinct answers | 78 | 76 |

- **The flag did not mean that a patch had failed or had never been checked.** The attempts in each problem family were shuffled at random, and the first part became the pool for C. No row was picked or dropped for its own replay result, but the size of that part was calculated from the family's replay pass rate. Every row in the pool was then marked `false`, whatever its result. The pool for D was the passing rows among the rest. A matching step then took 9 rows per family from each pool and equalized the token totals. The model that wrote the patches passed most of the time, so C came out almost all passing.
- **The arms overlap.** They share 23 distinct answers, which cover 85 rows of C and 87 rows of D. No single attempt is in both arms.
- **The replay evidence is weak for both arms.** All 288 receipts come from a `bwrap` sandbox, not a microVM, with evidence level 0 and `security_acceptance=false`. In this report, "passed replay" means only that.

A valid test needs a control that really differs from D, for example an unfiltered sample from a model that fails often enough.

## The grader bug

The grader only accepted a fixed list of Python operators, and exponentiation (`**`) was missing. For the task "absolute difference of the squares", `abs(x**2 - y**2)` is correct but scored 0.

A later audit regraded all 96 saved RL samples with `**` allowed for small constant exponents. Nine correct answers had been scored 0, all on that one task.

| RL samples passed | Sweep 1 | Sweep 2 | Change |
| --- | ---: | ---: | ---: |
| As scored during the run | 12 of 48 | 19 of 48 | +7 |
| Regraded | 18 of 48 | 22 of 48 | +4 |

- **Neither row is a verified learning curve.** Part of the reported rise came from the policy using `**` less often: 6 of 8 samples on that task in sweep 1, 3 of 8 in sweep 2.
- The remaining +4 comes from one seed and six repeated training prompts.
- Regrading cannot repair arm G, because the wrong rewards trained it. It needs a rerun with a fixed grader and several seeds.
- The held-out scores below do not change after regrading.

## Arms

| Arm | Training |
| --- | --- |
| A | None, the base model |
| C | Supervised training on 144 trajectories flagged as unverified, of which 143 had passed replay |
| D | Supervised training on 144 trajectories flagged as verified, all of which had passed replay |
| G | D, then 12 RL steps |

- Model `Qwen/Qwen2.5-Coder-1.5B-Instruct`, revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`, in BF16 on one NVIDIA L4.
- LoRA on `q_proj` and `v_proj`, rank 8, alpha 16. C and D started from the same adapter weights and made one pass with AdamW at 2e-4, seed 31.
- C and D used the same 16 prompts with 9 answers each, in the same order. Each pair of answers was cut to the shorter length, so some patches may be incomplete. Each arm had 55,790 tokens, 17,711 of them supervised.
- The run checked the verified flags and the patch digests of D. It did not replay the patches or check Witness signatures. External OpenFrontier data was excluded.

## Held-out results

Eight new tasks, each asking for one Python expression. Loss is the mean negative log-likelihood (NLL) of the reference answer. A pass means that the greedy answer matched the reference on 147 input pairs.

| Arm | NLL | Perplexity | Passed |
| --- | ---: | ---: | ---: |
| A | 1.855105 | 6.39237 | 2 of 8 |
| C | 1.758738 | 5.80511 | 3 of 8 |
| D | 1.853557 | 6.38248 | 3 of 8 |
| G | 1.868670 | 6.47967 | 3 of 8 |

- D against C: no change in passes, and a loss that is worse by 0.094819. Neither number measures the effect of verification, because [C is not a valid control](#arm-c-is-not-an-unverified-control).
- G against D: no change in passes (one task gained, one lost), and a loss that is worse by 0.015113.

## RL steps

Six training tasks, visited twice, with 8 samples per step and two policy updates per step at 3e-5, seed 42. The reward was 1 for a pass and 0 otherwise. It came from this small grader, not from the Witness or a microVM.

| Task | Sweep 1, as scored | Sweep 1, regraded | Sweep 2, as scored | Sweep 2, regraded |
| --- | ---: | ---: | ---: | ---: |
| x rounded up to a multiple of y | 1 of 8 | 1 of 8 | 2 of 8 | 2 of 8 |
| Smaller absolute value | 2 of 8 | 2 of 8 | 6 of 8 | 6 of 8 |
| Floor of the average | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| Nonnegative remainder | 8 of 8 | 8 of 8 | 6 of 8 | 6 of 8 |
| Absolute difference of the squares | 1 of 8 | **7 of 8** | 5 of 8 | **8 of 8** |
| Ceiling of the average | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |

## Cost and cleanup

The provider metered $0.0239 for this job, of which $0.0214 was for the GPU. No container was left running.

## Digests

| Item | SHA-256 |
| --- | --- |
| Arm C trajectories | `92e10809beab19defb1dbd62c015d25ea9f95c3099bb01ecad33175fdfe2fcb0` |
| Arm D trajectories | `5327de9f6e6d34048ba6226f54ed4260edacf5e574a7cfda04dd0816de482f61` |
| Combined dataset | `ee85d5aa8d55c96328db5a691d0264b02a73185e987e5de336686fad5927f037` |
| Adapter C | `955a28c921084fc92917daa2d380d5517a050ddba48c1fe6ecad137a337832f6` |
| Adapter D | `f0211b79b226e7ad4d352cf1fbf588ebc85bec6a7a121a43b9cd130702e4e405` |
| Adapter G | `9e0e11d327809f1f5c3f4a336c80737b83b9efe5ef65da7c1b23149e3ddea368` |
| Raw metrics, as scored | `a7ccb836acc272a41ecb8ffd7ab6507ac552d1017baf6cdf15dad1c61012997c` |

The data, replay receipts, adapters, samples and training script are not published here, so a reader cannot rerun this or repeat the replay count from this folder.

## Limits

- There was no valid unverified control, so the run cannot isolate the effect of verification. More seeds on the same data would not fix this.
- One training run per arm and eight held-out tasks, so one task is worth 12.5 percentage points.
- The supervised data was repository patches, but the test was one-line arithmetic. The RL and held-out tasks are also related to each other.
- This says nothing about repository-level coding, and it does not show that verified data trains better models, or that it does not.
