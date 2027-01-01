# Gate 1 on SM120 GPUs, 2026-12-31

**Partial pass, not cleared for Gate 2.** The pinned profile failed to start. With two attention overrides, the server answered all 41 benchmark requests. This is an unsigned report.

## Setup

- One rented machine with 4 x NVIDIA RTX PRO 6000 Blackwell Max-Q (97,887 MiB each, compute capability 12.0), driver 595.91.07, AMD EPYC 9255.
- vLLM 0.35.0, image `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`.
- Model `mrfakename/DeepSeek-V4.1-Flash-1017-abliterated`, revision `4433164758a8045b1b915b7644cce97b9a0e274c`, 48 shards, 510,296,708,312 bytes. Sizes were checked, and SHA-256 where the host provides it.
- Tensor parallel over 4 GPUs, with Engram tables in host memory.

## Start attempts

| Attempt | Attention settings | Result |
| --- | --- | --- |
| 1 | Pinned profile, `indexer_kv_dtype=mxfp4` | **Failed.** This setting needs SM100 data center GPUs |
| 2 | `indexer_kv_dtype=fp8` | **Failed.** The sparse indexer also needs SM100 |
| 3 | `indexer_kv_dtype=fp8`, `indexer_sparse_logits=false` | Started. First healthy reply after 329.65 s |

The pinned profile was not edited. Both overrides applied to this run only.

## Kernels

| Layers | Count | Kernel |
| --- | ---: | --- |
| Mixture of experts | 40 | Native, `FlashInferExperts` |
| Linear | 210 | Native, `FlashInferCutlassMxfp8LinearKernel` |
| Linear, attention `wo_a` | 40 | **Emulated**, `EmulationMxfp8LinearKernel` |

vLLM warned that the emulated kernel runs its activations unquantized. This was therefore not a fully native run.

## Benchmark

One batch per level, the same prompt for all requests, prefix cache on, 128 output tokens per stream. Times to first token (TTFT) include an SSH tunnel.

| Concurrency | TTFT p50 (s) | TTFT p95 (s) | Total tokens/s | Tokens/s per stream, p50 | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4198 | 0.4198 | 85.43 | 118.85 | 0 |
| 8 | 0.5788 | 0.6233 | 468.95 | 81.45 | 0 |
| 32 | 0.7836 | 0.7912 | 1238.48 | 51.14 | 0 |

- At concurrency 1, both percentiles are the same single request.
- The identical prompt and the prefix cache favor these numbers. They do not predict mixed traffic.
- One direct completion returned 16 token IDs that matched their labels, each with a finite log probability.

The server listened on loopback only. A request without a key got HTTP 401, and its port was not reachable from outside.

## Cost and teardown

The provider reported $4.922 for the machine. After teardown, its API listed no active machines.

## Not tested

- A reinforcement learning episode, or replay through the gateway.
- Access from the bare-metal cluster.
- Restoring the saved compile cache.
