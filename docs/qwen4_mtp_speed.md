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

Compile shaders with `mise run shaders`. Under the shared GPU lock, run the final context sizes in order, 8K then 1K. Each variant produces 128 output tokens in one timed pass per prompt after prefill:

```sh
overlay=$(python3 tools/guard_vk_fences.py build/vk-guard)
TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 \
TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=8192 \
TERNSHIFT_TEST_QWEN4_SPEC_PROFILE=performance \
odin test src/model -o:speed -microarch:native "-overlay:$overlay" \
  -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_NAMES=test_qwen4_spec_decode_matrix
```

Set the context selector to `1024` for the 1K pass. The `plain` variant runs plain decode with its full slab budget. Keep the page-cache state and the starting heat profile consistent when comparing runs. The matrix prints the frozen target slab count, reserved VRAM, block-40 expert-bank bytes, matched-budget speedup, per-position acceptance and emitted throughput.

Run `test_qwen4_vk_prefill_verify_profiles_full` with `TERNSHIFT_TEST_QWEN4_BATCH_FULL=1` and the same compiler options to collect verifier M=1–5 costs and teacher-forced PPL, KL and top-1 in both profiles. The draft target is below 8 ms, with roughly 2 ms needed for the illustrative speed model. Use the unreserved plain result for the 2× decision.

### December 9, 2026 results

RX 580, Performance, `986eead` plus the benchmark edits, `-o:speed -microarch:native`, one pass per variant on code, prose and chat. The QSA shader rebuild overlapped 8K startup, so the shader version loaded for that pass is unconfirmed. Times below are weighted by draft rounds, excluding plain fallback. The nominal M counts the current token plus the K drafts. Final rounds can use fewer slots. Plain decode with the matched slab budget took 56.6 ms/token at 8K and 55.3 ms/token at 1K. The separate short-prefix verifier probe measured M=1–5 at 59.5 / 100.0 / 122.8 / 145.5 / 176.2 ms in Performance, and 58.7 / 99.7 / 124.4 / 144.1 / 169.3 ms in Balanced.

| Context | K | GPU draft wall ms/token | Draft ms/round | Verify ms/round | Commit ms/round | Accepted/proposed by position |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8K | 1 | 1.64 | 1.64 | 118.1 | 0.4 | 143/239 |
| 8K | 2 | 1.53 | 3.05 | 140.4 | 15.6 | 112/217, 54/216 |
| 8K | 3 | 1.52 | 4.55 | 168.2 | 29.8 | 102/201, 54/200, 25/199 |
| 8K | 4 | 1.49 | 5.91 | 189.7 | 42.2 | 102/194, 53/194, 25/192, 9/189 |
| 1K | 1 | 1.58 | 1.58 | 106.3 | 0.5 | 116/268 |
| 1K | 2 | 1.51 | 3.02 | 131.7 | 15.3 | 115/211, 56/210 |
| 1K | 3 | 1.49 | 4.44 | 153.2 | 31.3 | 110/180, 60/178, 32/177 |
| 1K | 4 | 1.49 | 5.93 | 180.0 | 46.9 | 107/188, 55/187, 25/187, 7/185 |

GPU MTP used one fence per proposal and zero CPU expert time. Draft wall time includes host preparation and readback. The logs do not split those costs from GPU execution or count verifier and rollback fences. Best gated throughput was 16.86 / 17.69 tok/s at 8K / 1K, with 17/42 drafts accepted at each size and the gate taking plain decode on most steps.

Verify is the largest excess over the 2× model. At K=4 it took 180–190 ms against the modeled 85 ms. Partial acceptance replay added 42–47 ms against 3 ms modeled. The mean accepted prefix was 0.97–1.03 against the 1.63 assumed under the old 73 ms baseline. Against the supplied 23.24 tok/s plain reference, the observed acceptance allows only 42–44 ms for the entire K=4 round.

Start with the verifier expert dispatch. Reuse the prefill path's chunk-batched resident expert kernels to replace Verify's per-bucket gathers, GEMVs and scatters. Measure per-layer dispatches and unique CPU misses to see how much remains on the critical path. If this brings K=1 verification down to the measured M=1 latency of about 60 ms, the observed acceptance projects to about 26 / 23 tok/s at 8K / 1K, or 1.11× / 0.99× the plain reference. At K=4, a 60 ms verifier plus a 3 ms commit that retains the accepted prefix without replay would project to 29–30 tok/s at current acceptance. The 2× target at that round cost needs about 2.2 accepted drafts per round.
