# Qwen4-35B-A3B MTP block specification

## Scope and source

Inspected the GGUF v3 header in `Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf` (911 tensor records, 70 metadata entries) and llama.cpp's Qwen4 graph plus `common/speculative.cpp`. GGUF tensor dimensions below are in header order. Byte sizes use GGML block geometry for the recorded dtype (Q5_K: 256 values / 176 bytes; F32: 4 bytes/value; BF16: 2 bytes/value). The second shard was not needed for these tensors: every `blk.40.*` tensor is recorded in this header.

The header has `qwen4.nextn_predict_layers = 1`. There are no tensors named with a bare `mtp.*` or `nextn.*` prefix; MTP weights use `blk.40.nextn.*`. This shard contains no other MTP/NextN metadata keys.

## Every `blk.40.*` tensor

| Tensor | Shape | Dtype | Bytes |
|---|---:|---|---:|
| `blk.40.attn_k.weight` | `[2048,512]` | Q5_K | 720,896 |
| `blk.40.attn_k_norm.weight` | `[256]` | F32 | 1,024 |
| `blk.40.attn_output.weight` | `[4096,2048]` | Q5_K | 5,767,168 |
| `blk.40.attn_q.weight` | `[2048,8192]` | Q5_K | 11,534,336 |
| `blk.40.attn_q_norm.weight` | `[256]` | F32 | 1,024 |
| `blk.40.attn_v.weight` | `[2048,512]` | Q5_K | 720,896 |
| `blk.40.ffn_down_exps.weight` | `[512,2048,256]` | Q5_K | 184,549,376 |
| `blk.40.ffn_down_shexp.weight` | `[512,2048]` | Q5_K | 720,896 |
| `blk.40.ffn_gate_exps.weight` | `[2048,512,256]` | Q5_K | 184,549,376 |
| `blk.40.ffn_gate_inp.weight` | `[2048,256]` | F32 | 2,097,152 |
| `blk.40.ffn_gate_inp_shexp.weight` | `[2048]` | F32 | 8,192 |
| `blk.40.ffn_gate_shexp.weight` | `[2048,512]` | Q5_K | 720,896 |
| `blk.40.ffn_up_exps.weight` | `[2048,512,256]` | Q5_K | 184,549,376 |
| `blk.40.ffn_up_shexp.weight` | `[2048,512]` | Q5_K | 720,896 |
| `blk.40.hc_attn_down_inject.weight` | `[8192,260]` | Q5_K | 1,464,320 |
| `blk.40.hc_attn_norm.weight` | `[8192]` | F32 | 32,768 |
| `blk.40.hc_attn_up.weight` | `[256,8192]` | Q5_K | 1,441,792 |
| `blk.40.hc_ffn_down_inject.weight` | `[8192,260]` | Q5_K | 1,464,320 |
| `blk.40.hc_ffn_norm.weight` | `[8192]` | F32 | 32,768 |
| `blk.40.hc_ffn_up.weight` | `[256,8192]` | Q5_K | 1,441,792 |
| `blk.40.indexer.k_norm.weight` | `[128]` | F32 | 512 |
| `blk.40.indexer.k_proj.weight` | `[2048,128]` | BF16 | 524,288 |
| `blk.40.indexer.q_norm.weight` | `[128]` | F32 | 512 |
| `blk.40.indexer.q_proj.weight` | `[2048,512]` | BF16 | 2,097,152 |
| `blk.40.nextn.eh_proj.weight` | `[4096,2048]` | Q5_K | 5,767,168 |
| `blk.40.nextn.enorm.weight` | `[2048]` | F32 | 8,192 |
| `blk.40.nextn.hc_head_down.weight` | `[8192,256]` | Q5_K | 1,441,792 |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` | F32 | 32,768 |
| `blk.40.nextn.hc_head_up.weight` | `[256,8192]` | Q5_K | 1,441,792 |
| `blk.40.nextn.hnorm.weight` | `[8192]` | F32 | 32,768 |

There are **30 tensors**, totaling **593,886,208 bytes** (566.4 MiB, 0.5531 GiB) stored for block 40. This is the block's fully resident weight footprint, including all 256 experts. KV/indexer caches, activations, allocator overhead, and any backend-specific copies are excluded.

## MTP graph and recurrence

Let `d=2048` be model width, `c=4` the HC stream count, `h_t ∈ R^(8192)` the trunk's flattened four-stream output at position `t` (after trunk block 39), and `e_(t+1) ∈ R^2048` the embedding of the current next input token. The model graph applies learned RMSNorms, reshapes the hidden state into four streams, repeats the normalized token embedding for each stream, concatenates per stream, then applies the learned projection:

```text
H = reshape(RMSNorm(h_t; nextn.hnorm), [2048, 4])
E = repeat(RMSNorm(e_(t+1); nextn.enorm), 4 streams)
R0 = reshape(eh_proj(concat(E, H; channel axis)), [2048, 4])
```

The projection has 4096 input channels per stream pair and 2048 output channels; it is a dense learned fusion (`blk.40.nextn.eh_proj.weight`), not a direct sum. No `hc_count=1`/single hidden stream path applies: the GGUF has HC count 4 and width 8192.

Block 40 then performs the Qwen4 HC attention mixer and HC FFN mixer on `R0`:

1. `hc_attn_norm`, `hc_attn_down_inject`, and `hc_attn_up` form the HC attention input. The attention sublayer is full causal attention plus the QSA/indexer path, with this block's own KV and indexer cache. The QSA projections are `indexer.q_proj` / `indexer.k_proj`; full attention projections are `attn_q`, `attn_k`, `attn_v`, and `attn_output`. The Q/K norm tensors are per-head RMSNorm weights.
2. The attention output is HC-injected into the four-stream residual.
3. `hc_ffn_norm`, `hc_ffn_down_inject`, and `hc_ffn_up` form the HC FFN input. The FFN is MoE, not dense: 256 routed experts, top 8, plus one shared expert. The gate/up/down expert tensors are the three `ffn_*_exps` tensors; the `ffn_gate_inp` router selects routes, and the `ffn_*_shexp` tensors implement the shared SwiGLU expert and its sigmoid gate. Selected router weights are renormalized; the shared expert is added to the routed result.
4. The resulting four-stream residual is flattened to 8192 and exported as `h_nextn`; this pre-head-mixer state seeds the next draft step. For logits, `nextn.hc_head_norm/down/up` mix the four streams to width 2048, then the shared model `output.weight` LM head produces vocabulary logits. No block-40-specific LM head or separate output norm tensor is present.

The graph implementation is in llama.cpp `src/models/qwen4.cpp` (`graph_mtp`); tensor loading is in the same file's `load_arch_tensors`. The generic `common/speculative.cpp` MTP driver pairs each token with the previous position's `h_nextn`, samples a draft token, and feeds that token with the resulting `h_nextn` into the next decode. This model has exactly one trained MTP layer (`nextn_predict_layers=1`), so K=1, 2, or 3 drafts are **1, 2, or 3 autoregressive calls to the same block-40 head**, with its draft KV/cache growing across those calls. It is not three separately trained MTP heads. Draft length is bounded by the configured speculative limit and early stopping criteria.

## Verification and losslessness

Given draft distributions `q_i` and tokens `y_i`, the target main model evaluates the proposed sequence in a batched verification pass and supplies target distributions `p_i` at each position. For probabilistic rejection sampling, accept draft token `y_i` with probability `min(1, p_i(y_i)/q_i(y_i))`. At the first rejection, sample from the normalized residual distribution `max(0, p_i - q_i)` and stop using the remaining draft suffix. If all K drafts are accepted, sample the bonus token from the target distribution after the accepted prefix. This correction yields the same output distribution as sampling directly from the target (assuming the stored q/p distributions and sampler transformations correspond).

For greedy decoding, accept a draft token exactly when it equals `argmax(p_i)`; on the first mismatch, emit `argmax(p_i)` and discard later draft tokens. If all K match, emit the target model's next argmax bonus token. Greedy matching is exact relative to the target's greedy sequence.

## Weight traffic estimate

For a one-token decode, count only weights that participate: all non-expert block tensors, shared-expert weights, and the selected 8/256 routed-expert slices. Applying that same rule to blocks 0–39 yields **2,619,511,296 bytes (2,498.16 MiB, 2.44 GiB)** of active trunk block weights per token. Block 40 yields **57,539,584 bytes (54.87 MiB)** per MTP draft token. The ratio is **2.20%** of one trunk token's active block-weight bytes. If measuring all weights resident rather than active expert slices, block 40 is 566.4 MiB versus 19.88 GiB for the 40 trunk blocks (2.78%).

These are weight-byte estimates, not measured bandwidth or latency. A batched target verification of K draft positions reads the same trunk weight matrices over K token rows, so its matrix-weight traffic is approximately one trunk model's active weights while arithmetic scales with K; actual device traffic depends on batching, cache residency, quantized kernels, and routing. The comparison excludes global token embeddings/output weights and all runtime cache/activation memory on both sides.

## Opt-in decode and GPU validation

`ternshift run --mtp` enables the adaptive MTP drafter for greedy Qwen4 on Vulkan. It needs a supported MTP block and an output head shared with the GPU trunk. Q6_K output heads default to a 24,576-token prompt-aware indexed shortlist (frequent base IDs + pinned prompt tokens + recent ring; override with `TERNSHIFT_QWEN4_MTP_SHORTLIST=0` for the full vocabulary), while other output dtypes score the full vocabulary in their stored format; verification always runs the exact full trunk and full LM head. The CLI reserves space for the draft block and caches before sizing the expert slabs. `--mtp=off` selects plain greedy decode. The flag defaults to off.

The drafter selects the model's full top-k across all experts (8 of 256 on Qwen4-35B-A3B). The GPU runs resident selections and the CPU runs misses with their original routing weights. The default GPU bank holds up to 64 experts. For an approximate resident-only comparison, use `bench --mtp-active 2` with the same bank size.

Run the decode matrix on the integrated build under the GPU lock. Record the build flags, execution profile, GPU state and both GGUF shards' page residency (`fincore`) before each run. The test uses the Balanced queue budget and aborts on a two-second fence timeout. Stop on zero active clocks, a ring timeout, an SMU error, or `failed ret is 65535` in the kernel log.

```sh
mise run shaders
mise exec -- odin test src/model -o:speed -microarch:native \
  -keep-executable -out:build/qwen4-spec-matrix \
  -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_FAIL_ON_BAD_MEMORY=true \
  -define:ODIN_TEST_RANDOM_SEED=18 \
  -define:ODIN_TEST_NAMES=model.test_qwen4_spec_decode_matrix
TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=1024 build/qwen4-spec-matrix
TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=8192 build/qwen4-spec-matrix
```

For each code, prose and chat prompt, compare the 64-token wall-clock rate of n-gram K=4, gated MTP K=1–3, and ungated MTP K=1 with plain device greedy. Each case runs one untimed plain decode from the prompt before measuring. Online promotions remain enabled by default. Set `TERNSHIFT_TEST_QWEN4_SPEC_FREEZE_L1=1` to freeze placement after that warmup.

For matched residency, run each variant in a separate process with the same `TERNSHIFT_TEST_QWEN4_SPEC_CASE=code|prose|chat`, context, and `TERNSHIFT_TEST_QWEN4_SPEC_PROFILE=performance`. Set `TERNSHIFT_TEST_QWEN4_SPEC_VARIANT=plain|mtp-k1|mtp-k2|mtp-k3` to select the timed variant. Both paths reserve the same MTP memory and accept the same optional cap in `TERNSHIFT_TEST_QWEN4_SPEC_SLAB_LIMIT`. The matrix uses the CLI heat profile and reports occupied slabs at load. Set `TERNSHIFT_TEST_QWEN4_SPEC_SEED_HEAT=1` to require populated seed slabs. Legacy mixed prefill/decode profiles are rejected and regenerate after a CLI decode session closes cleanly. Use `TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=512` with `TERNSHIFT_TEST_QWEN4_SPEC_PROMPT_FILE` for a custom short corpus.

Run `model.test_qwen4_vk_prefill_verify_profiles_full` with `TERNSHIFT_TEST_QWEN4_BATCH_FULL=1` to check snapshot and rollback behavior and report teacher-forced perplexity, mean KL from plain decode to batched verify, and top-1 agreement on aligned prose and code tokens in both profiles. These metrics characterize the M=2 verifier. The wall-clock runs separately include drafting, verification and rollback. Evaluate the quality change against the speedup with the candidate's actual expert slab budget before changing the default. Smoke-test `run --mtp --metrics` against `run --mtp=off --metrics` on the same prompt, including ChatML turn termination.

## GSQ-RCO greedy decode

GSQ-RCO records 14 dense projections and three routed projections in Q4_K in block 40. The drafter uploads those bytes directly, along with the BF16 indexer, F32 norms and F32 router and shared gate. When the trunk has the same Q6_K output tensor resident, the drafter borrows its buffer. The CPU reference may quantize temporary activations to Q8_K during dot products.

| Draft allocation at 64 resident experts | Expanded layout | Native layout |
|---|---:|---:|
| Dense Q4_K projection payloads | 35,368,960 B | 28,938,240 B |
| Routed expert bank | 138,412,032 B | 113,246,208 B |
| Router and shared gate payloads | 559,232 B | 2,105,344 B |

The three payloads total 28.66 MiB less in the native layout. This allocation calculation excludes the shared head, caches, scratch and Vulkan driver overhead. The GPU bank still drafts from its resident subset. Compare its acceptance, PPL, KL and top-1 against the baseline under matched residency.

The synthetic shader test exercises F32 routing and both activation and output strides of the batched Q4_K down projection. Set `TERNSHIFT_TEST_QWEN4_MTP_MODEL` to the first GSQ-RCO shard and run `model.qwen4_mtp_vk_f64_exactness` or `model.qwen4_mtp_vk_full_vocab_parity` to check the host-expert drafter on the full model. The decode matrix below exercises the resident GPU bank and reports its bytes alongside the driver VRAM delta.

In the combined experiment, a prefill bucket already in a slab uses GEMM from six routed rows when all three projection pipelines support the shape. Smaller eligible buckets use grouped GEMV. Prefill promotions still upload before projection, and the nonresident offload tier keeps its 32-row minimum. Decode and verify keep their grouped selection rules. In a diagnostic run, `TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_VERIFY=1` reports `grouped_rows` and `slab_iq_gemm_rows` for full prefill. Nonzero values show both paths ran, independently of offload. `TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_SHADERS=1` reports grouped `qwen4_moe_batched_*` dispatches during speculative decode. Disable profiling for throughput measurements.

```bash
dir="$HOME/Models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
export TERNSHIFT_TEST_QWEN4_SPEC_MODEL="$dir/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
export TERNSHIFT_TEST_QWEN4_SPEC_NGRAM="$dir/Qwen4-35B-A3B-ngram-Q8_0.gguf"
export TERNSHIFT_NO_DISK_CACHE=1
mise run shaders
mise run build --release
build/ternshift run "$TERNSHIFT_TEST_QWEN4_SPEC_MODEL" --ngram "$TERNSHIFT_TEST_QWEN4_SPEC_NGRAM" \
  --device vk --profile performance --ctx 64 --temp 0 --max-tokens 24 \
  --prompt 'Count from one to twenty in English: one, two,' --mtp

export TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 TERNSHIFT_TEST_QWEN4_SPEC_PROFILE=performance
export TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=128 TERNSHIFT_TEST_QWEN4_SPEC_CASE=code
export TERNSHIFT_TEST_QWEN4_SPEC_SLAB_LIMIT=512 TERNSHIFT_TEST_QWEN4_SPEC_FREEZE_L1=1
export TERNSHIFT_TEST_QWEN4_SPEC_VARIANT=mtp-k2,mtp-k3
odin build src/model -build-mode:test -o:speed -microarch:native -out:build/gsq-matrix \
  -define:ODIN_TEST_THREADS=1 -define:QWEN4_SPEC_BENCH_DECODE=24 \
  -define:ODIN_TEST_NAMES=model.test_qwen4_spec_decode_matrix
build/gsq-matrix
TERNSHIFT_TEST_QWEN4_SPEC_QUALITY=1 TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_VERIFY=1 build/gsq-matrix
```

On a Ryzen 7 5700X and RX 580, the 128-token code fixture gave these uninstrumented results over 24 decode tokens. Both runs froze the same placement after warmup (`44498b13ae4b8569`). `fincore` reported 3,554,511 trunk pages and 2,836 PLE pages resident before both runs. The comparison starts with working MTP and changes only the IQ3_S CPU dot kernel.

| Measurement | Portable IQ3_S dot | AVX2 IQ3_S dot |
|---|---:|---:|
| Prefill, tok/s | 22.71 | 29.38 |
| Plain, tok/s | 11.83 | 13.92 |
| MTP K2, tok/s | 9.16 | 11.79 |
| MTP K3, tok/s | 8.24 | 10.58 |
| K2 verify, ms/round | 248.53 | 192.87 |
| K3 verify, ms/round | 285.21 | 220.97 |

All six decodes produced hash `76c3aa2716d1fdfd`. K2 accepted 13/20 drafts over ten rounds and K3 accepted 14/28 over ten rounds. Resident expert hits were 21.1% plain and 21.5% speculative. Measured card VRAM was 4,276 MiB after K2, with 512 trunk slabs and 64 draft experts. A separate diagnostic measured 206.47 to 157.73 CPU expert ms/K2 round. Across 32 aligned positions, M=4 plain/verifier PPL was 19.4134/19.6296, KL was 0.0298894 nats/token and top-1 agreement was 26/32 with both CPU kernels.

The public CLI uses adaptive K2. In the 12-token counting smoke above, plain/MTP decode was 18.09/18.57 tok/s, prefill was 23.99/23.54 tok/s, and TTFT was 500.4/510.2 ms. MTP accepted 7/8 drafts with eight paused steps. The short run does not establish a CLI speed advantage. `--profile-vk` reports acceptance and verifier time for each round. A Balanced smoke peaked at 6,632 MiB total card use (50 ms sampling, 6,656 MiB ceiling). The legacy UD-Q4_K_S smoke accepted 6/7 drafts.
