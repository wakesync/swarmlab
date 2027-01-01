# V1-E-06: small LoRA and RL pilot on one GPU

**The training path ran end to end on a real GPU. This is not evidence that the model got better at coding.** Loss on four held-out prompts fell from 0.3310 to 0.2818 (-14.9%), but the 95% interval includes zero. This is an unsigned report.

The run took place on 2027-01-01 at about 01:22 UTC, which was the evening of Dec 31 in New York.

## Setup

- One NVIDIA L4 on Modal, with PyTorch 2.6.0, Transformers 4.51.3 and PEFT 0.15.2.
- Model `Qwen/Qwen2.5-Coder-1.5B-Instruct`, revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`, in BF16.
- LoRA on `q_proj` and `v_proj`, rank 8, alpha 16, no dropout. AdamW, batch size 1, gradient clipping at 1, seed 31.
- Supervised training (SFT): 12 examples, 2 epochs, 24 steps, learning rate 2e-4.
- Reinforcement learning (RL): 6 more updates, learning rate 5e-5.

## Data

The source file had 144 SwarmLab trajectories marked as verified by the Witness, covering only 16 distinct prompts. The run kept the first answer for each prompt: 12 for training and the last 4 held out before training.

The run checked each verified flag, compared each patch with its recorded digest and scanned each row for secrets. It did not check Witness signatures.

**The held-out prompts are not an official held-out set of repositories.** They come from the same ticket pack and share templates with the training prompts.

## Held-out results

Loss is the mean negative log-likelihood (NLL) of the reference answer, in nats per token, averaged over the four prompts.

| Stage | NLL | Perplexity | Change from base [95% t interval] | Patch format | Exact match |
| --- | ---: | ---: | --- | ---: | ---: |
| Base | 0.330974 | 1.39232 | | 4 of 4 | 0 of 4 |
| SFT epoch 1 | 0.302957 | 1.35386 | -0.028017 [-0.074808, 0.018774] | 4 of 4 | 0 of 4 |
| SFT epoch 2 | 0.280712 | 1.32407 | -0.050262 [-0.130476, 0.029952] | 4 of 4 | 0 of 4 |
| After RL | 0.281798 | 1.32551 | -0.049175 [-0.127118, 0.028767] | 4 of 4 | 0 of 4 |

- **Every interval includes zero.** The four prompts are neither random nor independent, so the intervals only describe this sample.
- The whole drop came during SFT. Loss rose slightly during the RL updates.
- The format check was already 4 of 4 before training, so it shows no gain.
- No generated patch was run or tested. There is no pass rate.

Mean training loss was 0.2344 in epoch 1 and 0.1853 in epoch 2.

## RL updates

Each update took one training ticket and sampled 16 answers to a two-way question: which file should be edited, the real one or `other.py`? The reward was 1 for the real file. Advantages were normalized within the group of 16 (REINFORCE), with a small KL penalty. This is not full GRPO.

| Update | Mean reward | Loss | Gradient norm | KL |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6250 | -0.3631 | 2.8027 | 0.0000 |
| 2 | 0.5000 | 0.1875 | 3.7732 | 0.0000 |
| 3 | 0.5625 | -0.4341 | 2.9445 | 0.0016 |
| 4 | 0.3750 | 0.1210 | 3.7167 | 0.0000 |
| 5 | 0.8125 | -0.3902 | 3.0850 | 0.0146 |
| 6 | 0.5000 | 0.1251 | 4.0704 | 0.0076 |

**The reward shows no clear upward trend.** Random guessing scores 0.5 on average, and each update used a different prompt. The reward is also only a proxy: it checks a filename, not a patch. The Witness was not in this loop.

## Cost and cleanup

The provider showed $0.0386 for this job, of which $0.0312 was for the GPU. Billing data can lag. No container of this job was left running.

## Digests

| Item | SHA-256 |
| --- | --- |
| Source trajectories | `5327de9f6e6d34048ba6226f54ed4260edacf5e574a7cfda04dd0816de482f61` |
| Training and held-out split | `cda9399fc694fdd0620d30fc94b90077e36c903204bc4d8f9bc5e3837cefdeb4` |
| Adapter after SFT | `c8a47fd301ff2a7b31b5878cee52b6e844f48e41c71ae82170adf6e21395fff2` |
| Adapter after RL | `16447ddcdf6e5ead394ddc683b1cd80f73d053f2ca757f6faa69067963e959c6` |

The data, adapters and training script are not published here, so a reader cannot rerun this from this folder.

## Limits

- One seed, 12 training examples and 4 held-out prompts.
- No comparison with training on unverified trajectories, which is the main question of Loop 2. A [first small run](v1e06-loop2-rlvr.md) did not answer it: 143 of the 144 trajectories in its "unverified" arm had passed replay, so it needs a rerun with a real unverified control.
- No RL episode with live patches, tests and a Witness reward.
