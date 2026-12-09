# Qwen4 decode roofline

## Changes

- Added per-shader decode timing and logical operand reads under `--profile-vk`. Added total and maximum compute queue gaps, including intervals between tokens, to `--metrics`.
- Fused attention residual injection with FFN normalization. Fused FFN injection with the next attention normalization when there is no intervening PLE. Final residual readback and PLE boundaries keep standalone injection. The FFN readback copy and GPU routing now share the same dependency on the FFN stream mix.
- Unrolled the F32 GEMV row loops and the GDN state passes. Compiled SPIR-V no longer has the corresponding dynamically indexed private accumulator or state arrays. Arithmetic and reduction order are preserved by design.

## Integrated GPU battery

1. Use a baseline with the instrumentation commit and a candidate with both W18-G commits, on otherwise identical integration trees. Use the RX 580, exact mode, Performance profile, matched expert residency seeds, and `-o:speed -microarch:native -no-bounds-check`. Record the GPU clocks and each GGUF shard's page-cache residency.
2. Run the same 512-token prompt with up to 128 decode forwards, first with `--profile-vk --metrics-json` for shader breakdown and again without timing instrumentation for throughput. The historical battery used zero-based decode for its separate `bench` reference. Current `bench` continues from the fixed text prompt.
3. Compare the greedy token-ID hashes. Run `vk.qwen4_hc_inject_norm_matches_separate_dispatches_bitwise` and the existing GDN decode and F32 router parity tests. The HC fixture compares the residual and both normalized rows bitwise. The existing GDN decode test permits maximum absolute errors of `1e-5` for output and recurrent state, and `1e-6` for convolution state. Check the portable shader variants in the integration battery.
4. Rank each shader by `ms_per_token - read_bytes_per_token / 256e6` from `decode_shaders`. Report before/after ms/token, read bytes/token, effective GB/s, and uninstrumented tok/s. Compare dispatches/token, GPU busy ms/token, compute queue gap ms/token, maximum gap, and GPU idle for CPU experts. A compute gap can overlap work on another queue. Compare gap timing in matched captures, since dispatch timestamps add execution barriers.
5. Stop on a fence over two seconds, a zero sysfs core or memory clock, or a kernel ring timeout, SMU failure, or `failed ret is 65535`. The integrated battery owns the GPU tests and full normal and ASan gates.

The W18-G worktree's `build/w18g/` contains a 512-token prompt and the guarded runner. Run `mise run shaders`, then `python build/w18g/build_guarded.py baseline` in the baseline tree or use `candidate` in the candidate tree. The runner takes the variant name and `run-profile`, `run`, or `bench`. It hashes the greedy IDs and uses a two-second fence deadline. The patch has no per-branch GPU measurements.

## Research

- Local llama.cpp's Vulkan Q4_K and Q5_K GEMV use narrower lane slices, then fold scale and minimum into the accumulated dot. This changes arithmetic order. Its generic Q8_0 path uses aligned vector loads and unrolling. IQ4_XS loads packed words, then does one sub-block's lookup and dot per lane.
- Strata's `engine/src/q4lite/q4_gemv.cu` splits over superblocks to overlap weight loads. Its parity variants preserve the lane folds and reduction order. TensorFold's Vulkan `kernels_pack.zig` and `bench_bench_gemv_qk4.zig` compare row tiles and cache policies using their packed weight layout.
- The prior W17-M RX 580 microbenchmark measured about 197 GB/s on the full-vocabulary Q6_K GEMV. Quantized GEMV arithmetic is unchanged pending live per-shader ranking.
- Decode submits GPU experts, runs the CPU misses, then records combine and the next dense block on the host thread. The next layer's routing still depends on that combine. Measure the remaining queue gaps before choosing how to overlap host recording with CPU expert work.

## W19-G short-context results

One warm run per configuration on the RX 580 used the Qwen4-35B UD-Q4_K_S GGUF, exact accuracy, the Performance profile, eight CPU threads, and `-o:speed -microarch:native -no-bounds-check`. Both runs used the same 512-token repeated `x` prompt and timed 128 decode steps after prefill. Page-cache residency before each uninstrumented run was about 21.8 GB for the first shard and 0.30 GB for the second. GPU slab counts were 2,238 and 2,251, with a 99.15% resident hit rate in each profiled run.

Uninstrumented decode went from 23.21 tok/s at `96eddb6` to 29.17 tok/s with parallel router selection. The 129 greedy IDs had the same hash, `d456e016b5b4dfe1`. Profiled GPU busy time fell from 38.52 to 30.46 ms/token and compute queue gaps fell from 7.45 to 6.67 ms/token.

| Shader | Baseline ms/token | Parallel router ms/token | Logical MB/token | Baseline GB/s | Parallel router GB/s | Baseline ms/token above 256 GB/s roofline |
|---|---:|---:|---:|---:|---:|---:|
| `qwen4_moe_route` | 8.539 | 0.553 | 0.041 | 0.005 | 0.074 | 8.539 |
| `qwen4_hc` | 5.034 | 4.993 | 13.912 | 2.763 | 2.786 | 4.980 |
| `gemv_q8_0` | 10.730 | 10.728 | 1865.713 | 173.880 | 173.904 | 3.442 |
| `qwen4_moe_batched_gate_up_swiglu` | 2.984 | 2.962 | 370.663 | 124.198 | 125.128 | 1.537 |
| `qwen4_qsa_batch` | 1.375 | 1.370 | 13.220 | 9.612 | 9.646 | 1.324 |
| `qwen4_gemv_f32` | 1.302 | 1.301 | 84.869 | 65.186 | 65.227 | 0.970 |
| `qwen4_moe_batched_down` | 1.853 | 1.853 | 229.506 | 123.872 | 123.848 | 0.956 |
| `qwen4_gdn_decode` | 1.205 | 1.211 | 72.776 | 60.411 | 60.113 | 0.920 |
| `qwen4_moe_combine` | 0.454 | 0.448 | 2.949 | 6.496 | 6.584 | 0.442 |
| `gemv_q6_k` | 2.036 | 2.037 | 417.186 | 204.935 | 204.760 | 0.406 |
| `qwen4_ple_batch` | 0.259 | 0.257 | 0.827 | 3.200 | 3.221 | 0.255 |
| `gemv_bf16` | 0.516 | 0.516 | 68.338 | 132.556 | 132.343 | 0.249 |
| `lfm3_swiglu` | 0.191 | 0.191 | 0.330 | 1.722 | 1.728 | 0.190 |
| `lfm3_argmax` | 0.090 | 0.090 | 0.993 | 11.023 | 11.007 | 0.086 |
| `qwen4_hc_fused` | 0.022 | 0.022 | 0.090 | 4.013 | 4.104 | 0.022 |

The battery's shader table was empty because capture checked whether the lazy map had allocated storage. Reserving the map restores the breakdown. The uninstrumented regressions cannot come from that map because these runs leave metrics disabled.

Replacing only the unrolled GDN shader from `ee28b7b` with its predecessor measured 1.206 ms/token for GDN and 21.90 tok/s profiled, versus 1.205 ms/token and 21.75 tok/s with the unroll. The original router's serial scan was already present in `0ef1237`.

The separate 1,500-slab text prompt measured 19.26 and 23.35 tok/s on different greedy continuations. The original battery's comparison against `0ef1237` also diverged, at token 16.

A fixed replay of the reference's 129 IDs at 1,500 slabs measured 18.25 tok/s at `7362d26` and 18.17 tok/s after `b3fc361`. Resident hits rose from 42.99% to 43.67%. GPU busy time was 36.47 and 36.58 ms/token, respectively. First-shard page-cache residency before the runs was 12.1 GB and 21.7 GB. This comparison isolates the residency commit and finds a smaller difference than the original 9% result. The remaining historical attribution is open.
# GPU-driven decode scheduling

Qwen4 decode records a token’s layer commands ahead of execution. On a GPU-routed model with batched expert kernels, each layer’s router feeds a device slab lookup. The lookup writes indirect dispatch arguments and a compact CPU-miss list. The queue receives routing and resident-expert work together. A timeline signal at the end of routing lets the CPU start its misses while the resident and shared experts run. After the CPU partial is ready, the next submission combines it and starts the next layer. The final fence covers the token’s results.

The device uses one residency view for the complete token. The CPU records accesses while the final head runs, then uploads any admitted expert for the following token. With promotions enabled, placement can therefore differ from the previous scheduler. Recurrent-layer and expert commands are reused across tokens when submission metrics are disabled. QSA commands still record token-dependent positions.

For a performance comparison, measure the same warm token window with and without shader profiling. Compare uninstrumented tok/s and profiled queue gaps, GPU idle time waiting for CPU experts, GPU/CPU expert assignments, and maximum wait duration. Fence counts show the final output fence. Timeline waits remain at CPU-miss publication boundaries. Logical operand bytes for device-sized indirect dispatches are currently unavailable, so their shader rows give timing without a bandwidth estimate. The synthetic mixed-residency fixture compares residuals and logits within `1e-6`. Use teacher-forced PPL and KL for the real model with online residency enabled.

## Fixed-corpus comparison

The RX 580 comparison used the first 512 tokens of `ppl_corpus.txt`, Qwen4-35B UD-Q4_K_S, and one timed run after warmup. Ternshift used Performance, exact routing, eight threads, and `-o:speed -microarch:native -no-bounds-check`. Strata used its native pack and greedy generation with no draft tokens accepted. Strata includes first-token selection in its 129-token decode figure and needs a context limit of at least 641 for this invocation. Its context was 768 and Ternshift's was 640. Both engines received the same 512 prompt IDs.

| Engine | Decode tok/s | Timed resident hits | Peak VRAM MiB |
|---|---:|---:|---:|
| Ternshift `b5e64f7` with fixed-prompt benchmark | 26.34 | 80.0% | 7,389 |
| Strata v0.2.29 gfx803 | 20.84 | 76.0% | 8,112 |

Before the timed Ternshift process opened the model, the first GGUF shard had 11.54 GB in the page cache. It had 3.66 GB resident before the timed Strata process, which also reads a separate native expert pack. A Ternshift run seeded from its own earlier completion reached 83.0% hits and 26.13 tok/s. Room for the process grew by about 580 MiB in that run. The seed and VRAM effects are confounded. These are results for one continuation of the corpus prompt.

## W19-G3 CPU experts and held-out prompt

The AVX2 Q4_K/Q5_K kernel reached 34.32 GB/s versus 29.64 GB/s for seven CPU misses per layer. Total time across 40 layers fell from 17.95 to 15.50 ms. Each value comes from one timed pass after warmup.

The RX 580 run continued a different 512-token slice of the same corpus for 128 decode forwards. All variants used 1,500 slabs, eight CPU threads, the Performance profile, and a native release build. The candidate combines the AVX2 change with rotation of the first layer eligible for each token's single residency promotion. The copied legacy profile had a different fingerprint, so the baseline and candidate started cold. The trained variant seeds the candidate from the first corpus prompt's saved heat.

| Variant | Decode tok/s | Timed resident hits | Profiled CPU expert ms/token | Profiled compute gap ms/token | Peak VRAM MiB |
|---|---:|---:|---:|---:|---:|
| `b5e64f7` with fixed-prompt benchmark | 25.35 | 70.0% | 10.24 | 12.68 | 6,240 |
| Candidate | 25.43 | 72.1% | 6.32 | 7.44 | 6,245 |
| Candidate with trained heat | 26.50 | 71.0% | 6.85 | 9.34 | 6,212 |

Page-cache residency across GGUF shards was 3.78, 18.30, and 20.21 GB before load, and 19.70, 20.16, and 20.06 GB at capture, respectively. The longest decode submit and fence wait were 2.32 and 3.29 ms. Including prefill, the maxima were 31.10 and 31.15 ms. The active clocks at both ends of each capture were 1,366 MHz GPU and 2,000 MHz memory. The throughput and hit rates come from one timed repetition per variant. Profiling runs separately, after that repetition, and residency can evolve between the two. The trained seed reached 71.0% timed hits against 72.1% for the cold-start candidate. The fixed-corpus hit rates describe these two slices, with lower rates already observed on chat, prose, and code prompts.

## W19-G4 seeded slab capacity

The capacity check used the same 512-token held-out slice, 128 decode forwards, eight threads and a native release build on the RX 580. The same fingerprint-matched v2 heat profile from the first corpus slice filled every available slab before prefill. Each case had one warmup and one timed repetition. The cap only reduces capacity within the existing execution profile's VRAM budget.

| Profile | Slabs | Decode tok/s | Resident hits | Peak VRAM MiB | Profiled GPU wait for CPU ms/token |
|---|---:|---:|---:|---:|---:|
| Performance | 1,500 | 20.78 | 73.23% | 6,270 | 3.96 |
| Performance | 1,941 | 25.41 | 79.84% | 7,076 | 2.53 |
| Balanced | 1,688 | 23.18 | 76.86% | 6,577 | 3.99 |

The 441 additional slabs represented about 800 MiB. Balanced left 1,615 MiB free at peak. First-shard page-cache residency before load was 21.75, 18.29 and 20.80 GB respectively. Across all cases the longest decode submit was 2.40 ms and the longest decode fence wait was 3.74 ms. These runs cover plain decode on one corpus continuation.
