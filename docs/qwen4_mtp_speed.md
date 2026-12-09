# Qwen4 MTP on a hybrid GPU and CPU

## What the implementations do

- DeepSeek-V3 trains prediction modules for successive tokens. Each consumes the preceding representation and the embedding of the intervening token, then applies one decoder block and the shared output head. These modules can be used as speculative drafters at inference. The report measured 85–90% acceptance for its second-token prediction on its own evaluations. That result describes DeepSeek's trained head and workload. [DeepSeek-V3 technical report, §2.2 and §5.4.3](https://arxiv.org/html/2412.19437v2)
- Qwen's Qwen3-Next model card configures vLLM for two MTP proposals and SGLang for a three-step NEXTN chain with one candidate per step. Qwen4-35B-A3B has one block 40, so a longer chain feeds the previous draft token and draft hidden row back through the same block. The target still advances only through the accepted prefix. [Qwen3-Next model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) · [Qwen4 block 40](qwen4_mtp_spec.md)
- vLLM's Qwen3-Next MTP model uses the shared embedding and LM head with a decoder layer selected by speculative step. SGLang's Qwen3-Next MTP model constructs a one-layer decoder and passes the target hidden rows to it. Its EAGLE/NEXTN worker runs draft steps recursively and sends the resulting candidates to the target worker in a verification batch. The target needs the proposed token IDs before that forward can run. [vLLM MTP model](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next_mtp.py) · [SGLang MTP model](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_next_mtp.py) · [SGLang EAGLE worker](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_worker_v2.py)
- The local llama.cpp checkout `808675694` keeps target and draft contexts, pairs the accepted target hidden row with the next token embedding, and calls the draft context repeatedly. Its EAGLE3 driver can keep target features on the device. The local Strata checkout `3c18849d1` includes GPU-resident expert dispatch and a restricted-resident routing path in its MTP code. Its Qwen4 benchmark uses a native block-40 pack and reports a separate GPU memory cost for the draft head. [llama.cpp speculative driver](https://github.com/ggml-org/llama.cpp/blob/808675694/common/speculative.cpp) · [Strata Qwen4 notes](https://github.com/Niko1221/Strata/blob/3c18849d1/docs/QWEN4_35B.md)

## What 2× takes on the RX 580

A round with \(K\) drafts emits one target token plus the accepted prefix \(A\). Its emitted-token rate is \((1+E[A])/(V_{K+1}+K D+R)\), where \(V_{K+1}\) is one target forward over the current token and the \(K\) drafts, \(D\) is draft latency, and \(R\) is the remaining round cost, including rollback and replay. Use the measured acceptance survival curve \(E[A]=\sum_{i=1}^{K} P(A\ge i)\). The illustrative constant conditional acceptance rate \(p\) reduces this to \(\sum_{i=1}^{K}p^i\).

| Drafts | Current verifier | Current speedup ceiling at 49 ms per draft | Speedup at 2 ms per draft, 73 ms verifier, \(p=0.60\) |
| --- | ---: | ---: | ---: |
| 1 | 132 ms | 0.81× | 1.56× |
| 2 | Pending measurement | Pending measurement | 1.86× |
| 3 | 219 ms | 0.80× | 2.01× |
| 4 | Pending measurement | Pending measurement | 2.08× |

The ceilings assume every draft is accepted and zero rollback cost. The right column also assumes zero remaining round cost and uses 73 ms for plain decode. With a 2 ms draft, an 85 ms verifier and 3 ms of remaining round cost, four drafts need an expected accepted prefix of **1.63** for 2×, roughly 67% constant conditional acceptance. A single draft cannot reach 2× if a round costs more than plain decode, even with perfect acceptance.

## Implementation and measurement

1. Give the draft a bounded block-40 expert bank. Compute the router, select and renormalize its resident experts, run the shared and routed projections, and pick the next token on the GPU in one submission. Compare top-1, top-2 and wider routes and shortlist sizes against accepted tokens per round. On a cold start, use a stable prior for the resident bank. Collect full-router heat on the GPU, including nonresident choices, so the next run can use W17-H's persisted heat ranking.
2. The verifier already builds the union of routed experts and submits the resident buckets ahead of CPU misses. Its Verify branch then reconstructs each token's CPU misses in router-slot order and executes one decode job per token. Use the existing expert-major bucket executor for the union in Verify as well. It reuses weights across rows and can partition independent expert buckets across the CPU workers while the resident GPU submission runs. Keep the target routes and weights unchanged. Distinct CPU experts still cost memory traffic, so measure the unique misses and actual verifier scaling. Sharing the union alone cannot make disjoint routes free.
3. Sweep recursive depths 1–4 and report acceptance by draft position, round wall time including rollback, and emitted tok/s against plain device argmax. Report draft, verifier and rollback costs separately, with 1K and 8K contexts on code, prose and chat. Use teacher-forced target PPL, KL and top-1 to detect verifier regressions. Pick a default only if end-to-end speed reaches 2× with the actual expert budget.

## RX 580 battery

Compile shaders with `mise run shaders`. Under the shared GPU lock, smoke-test the single-submission GPU draft and recursive hidden-row reuse at 1K:

```sh
TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 \
TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=1024 \
TERNSHIFT_TEST_QWEN4_SPEC_VARIANT=mtp-k4 \
odin test src/model -o:speed -microarch:native \
  -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_NAMES=test_qwen4_spec_decode_matrix
```

Unset the context and variant selectors for the full sweep. Run once more with `TERNSHIFT_TEST_QWEN4_SPEC_VARIANT=plain` for plain decode with its full slab budget. Use `TERNSHIFT_TEST_QWEN4_SPEC_PROFILE=performance` for the Performance sweep. Keep the page-cache state and the starting heat profile consistent when comparing runs. The matrix prints the frozen target slab count, reserved VRAM, block-40 expert-bank bytes, matched-budget speedup, per-position acceptance and emitted throughput.

Run `test_qwen4_vk_prefill_verify_profiles_full` with `TERNSHIFT_TEST_QWEN4_BATCH_FULL=1` and the same compiler options to collect verifier M=1–5 costs and teacher-forced PPL, KL and top-1 in both profiles. The draft target is below 8 ms, with roughly 2 ms needed for the illustrative speed model. Use the unreserved plain result for the 2× decision.
