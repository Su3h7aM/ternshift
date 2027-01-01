# Changelog

This file lists the changes that matter to a user of Ternshift. A version is its release date: `26.12.27` is 27 December 2026, and `26.12.27a` is the next release on the same day.

Add each change under **Unreleased**, in one of these groups: Added, Changed, Fixed, Removed, Known issues.

## Unreleased

### Added

- `mise run trace --report FILE transfers` lists each tier move with its purpose, mechanism, label, outcome, count, bytes, GB/s, latency p50/p95/p99/max, queue depth, compute wait time, hits, misses, CPU time and page faults. The Tracy build also has `tier-bench`, which measures SSD-to-RAM and RAM/VRAM moves without a model.
- `mise run fitq-bench` builds the FITQ microbenchmark, with `--tracy` for a build that records zones and kernels for `mise run trace --report`. The tool only loads the GPU and prints no timings.
- Qwen4-35B-A3B FITQ 2.0 on Vulkan accepts `--mtp N` (`src/model/qwen4_mtp_cpu.odin`, `src/model/qwen4_fitq.odin`, `src/model/qwen4_mtp_vk_fitq.odin`, `src/model/qwen4_mtp_vk.odin`, `src/model/qwen4_vk_hybrid_batch.odin`, `src/model/qwen4_vk_spec.odin`): it loads the `mtp.*` tensors, runs the FITQ2 drafter inside the shared MTP state with shared `output.weight` and adaptive SpecGate/confidence depth, and verifies through the shared batch path (`qwen4_vk_hybrid_batch_run_layers`) with GPU argmax and snapshots.
- `mise run debug` finds faults: LLDB with the Odin formatters (a run, a test or a core dump), the Vulkan validation layer with synchronization checks, RADV hang reports and UMR. A debug build gives each compute pipeline the name of its shader.
- `mise run trace --submissions` times only complete GPU command buffers, for the true idle time of the GPU in a run with many small dispatches.
- `mise run trace --sample` also records CPU samples and hardware counters, with no root, and `mise run trace --report FILE samples` prints the hottest threads, functions, source lines and CPU zones, with IPC and miss rates. It replaces `perf`.
- Qwen4-35B-A3B FITQ 2.0 CPU MoE misses (`src/model/qwen4_moe_cpu_fast.odin`) use one `parallel_for` across all missed experts in a layer with fixed stack-local scratch per worker instead of waking the thread pool for each expert and matrix, and the GPU shared expert shares its `gate`/`up` input rotation and A8 quantization (`src/model/qwen4_vk_fitq_graph.odin`).
- Qwen4-35B-A3B in FITQ 2.0 GGUF format runs inside the Vulkan hybrid decode graph (`src/model/qwen4_vk_fitq_graph.odin`, `src/model/qwen4_vk_hybrid.odin`, `src/model/qwen4_vk_hybrid_batch.odin`): HC premix, GDN with V-head permutation copies, QSA, PLE, routed MoE via `fitq_moe_record_layer` with the shared expert on the GPU, and the output head execute on the GPU in 81 submissions per token with overlapped CPU AVX2 misses and dynamic expert promotion.
- Qwen4-35B-A3B in FITQ 2.0 GGUF format runs on Vulkan (`--device vk` and `auto`) with dense FITQ projections in device-local VRAM (`src/model/qwen4_vk_fitq.odin`) and routed experts through the AVX2 CPU path (`src/model/qwen4_moe_cpu_fast.odin`).
- Qwen4-35B-A3B in FITQ 2.0 GGUF format loads and runs on CPU (`src/model/fitq_index.odin`, `src/model/qwen4_fitq.odin`, `src/model/qwen4_weights.odin`, `src/model/qwen4_forward.odin`), with AVX2 split kernels, thread-pool dispatch, shared `sign_in` activation rotation caching, BF16-to-F32 exact tensor widening, norm offsets, and V-head reordering.
- The CPU FITQ 2.0 path has AVX2 kernels for packed matrices and `plain8` (`src/cpu/fitq_avx2.odin`, `src/cpu/fitq_avx2_amd64.odin`). They decode 16x16 tiles and multiply integers for V=4 and V=8 codes, quantize A8 activations with ties-to-even rounding, and apply the Hadamard rotations. The split API prepares one activation, computes a row range, and rotates the output. `fitq_gemv` uses this path on CPUs with AVX2, FMA, SSE4.1, and SSSE3.
- FITQ 2.0 MoE layer shaders and host procedure (`shaders/kernels/fitq_swiglu_a8.bento`, `shaders/kernels/fitq_moe_combine.bento`, `src/vk/fitq_moe.odin`): fused SwiGLU with down-input rotation and block-128 A8 quantization, fused combine with down-output unrotation and optional residual add, packed `u32` sign vectors, grouped same-code gate_up and down batch dispatches, exact packed-i8 dots for `fq2p5`/`fq5`, and a four-barrier layer recorder for one or more tokens. The fused rotate+quantize shader now reads packed signs. `tools/fitq_bench --moe` measures the complete layer against the Q3_K `gemv_expert_*` path.
- All 15 FITQ 2.0 quantization kernels (`fq0p5` through `fq6`) on CPU and Vulkan (`src/quant/fitq.odin`, `src/cpu/fitq.odin`, `src/vk/fitq.odin`, `shaders/lib/fitq_decode.bento`, `shaders/lib/fitq_<code>.bento`, `shaders/kernels/fitq_gemv_<code>.bento`, `scripts/lib/shaders/fitq.sh`): 16x16 input-major tiles, 3-layer Bento shaders (shared decode library, per-code tile library, decode GEMV kernel), block-128 A8 quantization with ties-to-even rounding and a `1e-8` floor, factored-centre epilogue, optional Hadamard rotations, shared `tensor.DType` and CPU dispatch, synthetic Vulkan parity tests, and `tools/fitq_bench`.
- FITQ 2.0 dense procedures on Vulkan (`src/vk/fitq_dense.odin`): the hyper-connection mixer, the GDN and attention projections with the V-head order of the checkpoint, and the output head, wired into the Qwen4 Vulkan decode graph (`src/model/qwen4_vk_fitq.odin`, `src/model/qwen4_vk_fitq_graph.odin`).
- Qwen4 FITQ 2.0 expert VRAM pool uses a global 64 KiB-granule LRU arena with asynchronous promotions on the dedicated transfer queue (`src/model/qwen4_vk_fitq_pool.odin`, `src/model/qwen4_vk_fitq_graph.odin`), replacing rigid per-class slot walls and cutting unseen-prompt miss rates.
- `ternshift convert <fitq2-dir> --out <model.gguf>` converts FITQ 2.0 safetensors checkpoints into streaming GGUF v3 files (`src/gguf/writer.odin`, `src/gguf/fitq_convert.odin`, `src/cli_convert.odin`), preserving packed streams, row scales, Hadamard signs, and canonical manifest metadata with `fitq.tensor_map`. For Qwen4 it also writes the `qwen4exp` metadata and the tokenizer. With `--skip-tables` the output needs `--ngram <file>`, and an n-gram file made for another quantization of the same model is accepted.
- FITQ 2.0 on Vulkan has multi-column kernels (`shaders/kernels/fitq_gemm.bento`, `src/vk/fitq_multi.odin`, `scripts/lib/shaders/fitq.sh`) for prefill with up to 64 token columns for each decoded tile, MTP verify with 2 to 4 columns, and expert buckets of 5 to 8 and 9 to 16 tokens. The prefill kernel gives weights and activations to different halves of the workgroup, and the 5 to 16-token kernels unpack code words one time. `tests/vk/fitq_multi_test.odin` checks all 15 codes, and `tools/fitq_bench` compares them with M single GEMVs and Q3_K.
- The Qwen4 Vulkan expert slab pool accepts routed experts that have different byte sizes in one layer through `Qwen4_Expert_Record` part offsets and sizes. Layers with equal expert records keep exact lengths; mixed layers use 64 KiB size classes and can share slots across layers. Preload, promotion and eviction rank mixed records by value for each byte, and the budget counts class strides.

### Changed

- Qwen4-35B-A3B FITQ 2.0 on Vulkan keeps the GPU busier in decode (`src/model/qwen4_mtp_vk_fitq.odin`, `src/model/qwen4_vk_decode_graph.odin`, `src/model/qwen4_vk_fitq.odin`, `src/vk/fitq_runtime.odin`, `src/vk/fitq_dense.odin`): MTP draft and verify reuse their persistent pipelines, each plain-decode layer submits its route and experts in one batch and waits with a Vulkan event, and model load warms the FITQ pipelines.
- On an RX 580, the FITQ 2.0 multi-column GEMM uses a 16-row workgroup variant for small row counts (`M = 2` to 16, up to 8192 rows). It creates four times more workgroups and cuts a 512x2048 `fq5` verify tile from 0.078 to 0.035 ms at M=5 and from 0.094 to 0.041 ms at M=8 in a microbenchmark. The 64-row kernels stay for larger matrices, where the 16-row variant repeats activation staging. Full-model speed is not yet measured.
- Qwen4 on Vulkan selects the QSA index pools with workgroup-uniform branches in `qsa_select`. Decode, verify and prefill skip idle histogram scans, the sort barriers of the slow path, and the slow-path scan on the fast path. On an RX 580 with 5625 visible pools at `select_count` 128, one workgroup drops from 43.0 to 38.0 us on the fast emit path, 68.2 to 61.8 us on the refined slow path, and 65.8 to 55.0 us on the exact slow path in a synthetic microbenchmark; nine workgroups drop from 51.9 to 45.6, 77.0 to 69.7, and 66.6 to 56.6 us. Static RADV/ACO stats drop from 80 to 64 SGPRs and from 3919 to 3880 instructions, and the common fast path executes 90 barriers and not 139 for each row.
- `serve` on Qwen4 Vulkan keeps a bounded set of periodic prompt states (`src/cli_serve.odin`) and resumes a request that shares a long prefix but changes before its end from the nearest state before the change. Edits, retries and new chats with the same system prompt and tools read only the suffix after that state, not the whole prompt. The KV cache and the QSA indexer pools need no copy: the replay writes every row at or after the restored position before a read, and rebuilds an indexer pool when its last key is written. Each state uses about 63 MiB of system memory for Qwen4-35B-A3B, and six prompt states add at most about 379 MiB. An unchanged prompt still returns the saved logits of the last prompt.
- On an RX 580, the FITQ 2.0 small-M (`M = 2` to 4) GEMM kernels and the hyper-connection mixer take less time in a microbenchmark, with weights in the same values, precision and format. The `fq5`, `fq5p5` and `fq6` pair path hoists code unpack outside the token loop and uses FP32 dots: `fq5` M=3/4 drops 26.23/23.71 to 24.12/20.55 us/token and `fq5p5` 27.59/24.60 to 25.63/21.59. The mixer up pass keeps one accumulator per token in a rolled `c`/`k` loop (64 VGPRs, 4 subgroups/SIMD) and the down pass masks the norm once and uses an FP32 FMA dot: combined mixer M=3/4/5 drops 30.08/35.12/40.29 to 29.00/33.71/38.54 us. The full-model decode speed is not yet measured.
- Speculative decode with sampling uses less CPU time: the sampler filters the top-k with SIMD, and Qwen4 MTP verification uses the draft distributions again and does not make them a second time. With sampling, the adaptive MTP draft length follows the measured acceptance and not the probability of the draft token.
- Qwen4-35B-A3B FITQ 2.0 prefill on Vulkan collects the input rows of the experts with a shader and not with copy commands. On an RX 580 and a prompt of 2048 tokens, this takes 45 and not 323 ms.
- Qwen4-35B-A3B FITQ 2.0 prefill on Vulkan makes fewer copies of activations: the two matrices of a GDN layer write the joined rows directly, and the host no longer gets FFN rows that it does not read. On an RX 580 and a prompt of 2048 tokens, these copies take 6 and not 106 ms.
- The expert router of MoE models on Vulkan does less work: the route keeps the selected experts in registers, and the FP32 matrix of the router loads each row in one step.
- `scripts/eval` (suite v2) expands the evaluation to 346 items (69 in `--quick`): adds 10-option `supergpqa` (120 hard items, ODC-BY), `mmlu-pro` (80 items, MIT), 40 original `systems-mc` items (Vulkan/GPU, Linux kernel, concurrency, asm/SIMD), and 24 original compiled Odin/C11/Go tasks verified in bubblewrap; removes trivial arithmetic, factual and Python items. Adds continuous `mean_logprob` scoring of the correct option and paired 95% bootstrap confidence intervals alongside exact McNemar p-values.
- On an RX 580, the FITQ `fq5` output head (248320 × 2048) takes 1.66 ms instead of 2.28 ms in a Vulkan decode microbenchmark. The weights stay in the same format.
- Qwen4-35B-A3B FITQ 2.0 decode on Vulkan uses fewer dispatches and barriers: the hyper-connection mixer removes the output rotation of the layer before it, and makes the rotated 8-bit input of the layer or the experts after it. MTP verify windows of up to 5 tokens use the same stages, and not the prefill projections.
- The FITQ 2.0 hyper-connection mixer on Vulkan uses two GPU passes and not four. On an RX 580, one mixer drops from 46.7 to 44.2 us for one token, and from 61.7 to 58.2, 94.1 to 66.2, 106.8 to 74.5 and 136.5 to 82.2 us for MTP windows of 2 to 5 tokens (microbenchmark).
- LFM3 on Vulkan returns logits from the readback buffer without a second copy in host memory.
- When the CPU runs the Qwen4 trunk, Vulkan uses cached host memory for the expert output if available.
- The CPU divides the missed FITQ 2.0 experts of a token over all its threads, as it does for the other formats, and not one expert for each thread. On a Ryzen 7 5700X, 2, 3 and 4 missed experts of Qwen4-35B-A3B FITQ2 take 127, 181 and 231 us and not 255, 268 and 285 us; 1 and 8 take the same time.
- The FITQ 2.0 `plain8` prefill kernel takes 184-224 us and not 331-636 us for the hyper-connection matrices with 128 rows. On an RX 580, Qwen4-35B-A3B FITQ2 reads a prompt of 425 tokens at 130 and not 123 tok/s, and one of 1355 tokens at 152 and not 142 tok/s (plain decode). `tools/fitq_bench --gemm` and `--gemm-packed` print the time of the prefill kernels for each row count.
- Qwen4-35B-A3B in FITQ 2.0 verifies MTP and n-gram drafts of up to 4 tokens on Vulkan through the same graph as the other formats: the GPU plans the experts of the window, and the experts that miss go to VRAM as in plain decode. Longer drafts use the batch path.
- Qwen4-35B-A3B in FITQ 2.0 decodes on Vulkan through the same graph as the other formats: the GPU plans the experts of a layer by matrix code and starts them without the host, from cached commands. On an RX 580, plain decode of the 2.75bpw model goes from 39.4 to 43.7 tok/s when all experts are in VRAM, and from 37.6 to 39.6 tok/s in a chat where 5% of them are not.
- `mise run trace --report FILE experts` counts the expert cache of FITQ 2.0, and `memory` shows the size of the expert cache and the VRAM that the kernel moved to system memory.
- The `MTP verified` line of `run` and `bench` also gives the number of rounds.
- Qwen4 on Vulkan reads a prompt in fewer and larger chunks at `--prio low`, the default of `run` and `serve`: the first chunk has 256 tokens, not 128, and a chunk can be two times the one before. On an RX 580, Qwen4-35B-A3B FITQ 2.0 goes from 125 to 146 tok/s with a prompt of 452 tokens and from 140 to 189 tok/s with 1355 tokens; Q3_K_XXS goes from 230 to 258 and from 256 to 357 tok/s.
- Qwen4-35B-A3B in FITQ 2.0 reads a prompt on Vulkan through the same batch path as the other formats, with overlapped submissions and expert uploads on the transfer queue. On an RX 580, a prompt of 452 tokens goes from 51-74 to 116-128 tok/s and one of 1355 tokens from 62-79 to 143 tok/s (plain decode).
- The FITQ 2.0 experts of a prefill on Vulkan run in the grouped waves of the other formats. On an RX 580, a prompt of 452 tokens goes from 124-129 to 167-184 tok/s and one of 1355 tokens from 141-145 to 203-210 tok/s (plain decode).
- The FITQ 2.0 dense hyper-connection mixer on Vulkan uses 512-lane workgroups for the down projection and 128-thread workgroups for the up projection. On an RX 580, one mixer drops from 50.7 to 39 us.
- Qwen4 MTP on Linux starts the PLE table read of each token to verify while the MTP draft runs. The worker updates only the OS page cache; the verified tokens and their order do not change. The verify step no longer waits for a cold n-gram table read.
- A Tracy trace plots the routed experts of each Qwen4 verify round, divided into resident GPU experts and CPU misses, the CPU miss slots, the CPU miss time and the verify layer count (`moe.verify_*`). `mise run trace --report FILE experts` prints them.
- Qwen4 on Vulkan dispatches the routed experts of a layer only over the slab chunks of its slab layout class, not over every chunk of the expert pool. On an RX 580 with Qwen4-35B-A3B Q3_K_XXS, an M=4 verify round drops from 489 to 89 expert dispatches, and the routed expert kernels take 10.8 to 9.6 ms per round in a pair of traces. Four paired runs measured 53.7 against 52.8 ms for an M=4 round (noise). The tokens do not change.

### Fixed

- Shokado no longer needs an Intel extension for `add_sat`, `sub_sat`, `abs_diff`, `hadd` or `rhadd` on Vulkan.
- The Shokado compiler accepts a `workgroup if` on a workgroup memory load after a barrier in an imported helper such as `subgroups::wg_barrier()`. It rejects the program after linking if the helper has no barrier or the load can race with a write (`src/shokado/ir/uniformity.odin`).
- `mise run trace --report FILE` gives the rate, the limit and the headroom of the multi-column FITQ 2.0 kernels, and `experts` counts the hits and misses of a FITQ 2.0 prefill. Both were empty. A long prefill keeps the shapes of more dispatches.
- FITQ 2.0 format and execution conformance (`src/model/fitq_index.odin`, `src/gguf/fitq_convert.odin`, `src/quant/fitq.odin`, `src/cpu/fitq.odin`, `src/cpu/hadamard.odin`, `src/vk/fitq_runtime.odin`):
  - `a8_block_size: null` runs as one A8 block over the full token width and no longer falls back to 128. JSON floats or invalid block sizes are refused.
  - The manifest reader refuses `packedrow` and unknown tensor kinds, unknown required features, non-zero pad bits in packed signs, non-finite or zero scales, non-boolean `exact` bytes, invalid `sign_in` references, invalid rotations, and non-positive `unit` values.
  - Packed matrices with `rot_in == 1` run in A16 on CPU and Vulkan, with no input rotation and no A8 quantization.
  - Fused block-128 rotate-quantize and dense unrotation run only for 128-wide rotations and A8 blocks. Other valid block sizes and rotations use the generic path.
  - Original-basis weight unrotation computes in FP64 and rounds to FP32 once.
- `--mtp auto` keeps an approved draft cap only while its measured cost supports it. Each stream now resets the cap to 4, grows it only after three fresh probe samples show a 1.05 gain over the best approved depth, uses a median of the first three per-window samples, does not extrapolate an unmeasured cost across the M=4/5/8 verify boundaries, demotes with a 1.02 margin and two confirmations, backs off 64 to 512 rounds after a rejected probe, and lowers the cap after eight rounds below it. `--mtp auto` rejects `--adaptive-depth` and `--spec-gate=off`.
- `mise run build --release` does not print thousands of "is not a recognized feature for this target" lines when the system linker has a newer LLVM than Odin. The executable has the same instructions.
- Qwen4-35B-A3B FITQ 2.0 on Vulkan: the shared expert runs beside the routed experts again, in decode and in MTP verify windows. It ran alone before them.
- Qwen4 decode on Vulkan with sampling (a temperature above 0) and no `--mtp` reads the logits from cached host memory. Before, the CPU read about 1 MB of uncached memory for each token, which took 5 to 7 ms on an RX 580 system. Greedy decode and `bench` do not read it. The selected tokens do not change.
- Qwen4-35B-A3B FITQ 2.0 decode on Vulkan waits for the projections of the sparse attention index before it copies them. The copy could read old values.
- The expert cache of FITQ 2.0 on Vulkan no longer takes the VRAM that the KV cache and the prefill need. It follows the free VRAM as the other formats do, and the driver moves no memory of the process to system memory at a long context. On an RX 580, Qwen4-35B-A3B FITQ2 after a prompt of 32768 tokens decodes at 27.5 and not 23.3 tok/s, and reads the prompt at 345 and not 316 tok/s (plain decode, one traced run each). With 512 tokens the decode speed is the same and the prefill is about 4% slower.
- `--freeze-residency` also stops the expert uploads of FITQ 2.0 decode on Vulkan. Before, the decode ignored it.
- Qwen4 FITQ 2.0 on Vulkan could stop with `Qwen4 decode failed: Vulkan operation failed (ok)` at the first generated token: the runtimes and the promotion thread kept the address of an executor that init had moved. Init now builds the executor in place.

### Removed

- The engine prints no internal metrics as text: they are in the Tracy trace. This removes `TERNSHIFT_QWEN4_PREFILL_DEBUG`, the `MTP gate`, `MTP rounds`, `Ngram rounds` and `Prompt lookup gate` lines of `run` and `bench` (use `--report FILE spec`), and the FITQ 2.0, Inkling2 and VRAM lines about the expert cache (use `experts` and `memory`).

## 26.12.29

### Added

- The `serve` and router log lines start with the local date and time. A request logs when it starts, with the number of tokens that it reuses, then its progress each 10 seconds while it reads the prompt and while it generates, with the speed now and the mean speed.
- `--kv-ram`, and `kv-ram` in a models preset, keeps the KV cache of Qwen4 on Vulkan in system memory and gives its VRAM to the experts: 11.25 KiB for each token with q8_0 and 20 KiB with F16. The GPU reads the cache through the PCIe bus, which makes the attention slower. The cache of the MTP drafter stays in VRAM.
- After a failed GPU wait, the log names the dispatch that did not complete and those around it (`gpu.hang:` lines), on devices with `VK_AMD_buffer_marker`. It is on in Tracy builds and with `TERNSHIFT_GPU_TRACE=1`.

### Changed

- On Linux, Qwen4 on Vulkan reads the n-gram rows of the next prompt batch while the GPU processes the current batch.
- Inkling2 on Vulkan splits the columns of small dense prefill projections (`rank`, `router`, `taps`) across workgroups with `gemm_merge`. On an RX 580, `gemm_f32` in prefill drops from 266.5 to 100.9 ms and `pp512` rises from 176.0 to 186.0 tok/s (+2.1 MiB state VRAM).
- Inkling2 on Vulkan runs small and tail `gate_up` expert buckets (1 to 32 trailing rows) with `gemm_grouped16` instead of 64-token tiles during prefill. On an RX 580, `gate_up` experts drop from 1122.9 to 804.8 ms (-28.3%) and `pp512` rises from 186.0 to 210.2 tok/s (+0.3 MiB state VRAM).
- Inkling2 on Vulkan also runs small and tail `IQ4_NL` `down` expert buckets (`cols % 128 == 0`) with `gemm_grouped16` during prefill via an optional 128-element tail block in `run_gemm_small_m`. On an RX 580, `IQ4_NL` drops from 6.08 to 5.45 ms/call (-10.4%) and `pp512` rises from 210.2 to 216.4 tok/s (+0.16 MiB state VRAM).
- Inkling2 on Vulkan uses a single-pass `Native` fast path in `block_mix` for `rows < 8` that cuts workgroup barriers from ~9 to 2-3 and reads `current` and `query` once during scoring. On an RX 580, `block_mix.spv` drops 13.3% in decode (262.7 to 227.7 ms) and 9.8% in prefill (59.0 to 53.2 ms).
- The shared Vulkan GEMV kernels for `IQ2_XS` and `IQ2_XXS` prefetch raw weight words across all 4 rows before decoding (and `dot_iq2_xs_32` removes its 4x global re-read). On an RX 580, Inkling2 decode `gemv_expert_iq2_xs_rows` drops 6.3% (0.180 to 0.169 ms/call) and `gemv_expert_iq2_xxs_rows` drops 5.1% (0.142 to 0.135 ms/call).
- Inkling2 on Vulkan runs decode relative-bias projection (`rel_width == 16`, `queries <= 64`) with `attn_rel_bias16.spv` (32 workgroups with LDS-cached queries) instead of 8 tiles of `gemm_f32`. On an RX 580, `rel_bias` in decode drops 53.3% (58.2 to 27.2 ms across 64 tokens, 18.9 to 8.8 us/call).
- Inkling2 on Vulkan fuses `loop_ctrl_concat` into `block_mix_pair.spv` and overlaps the two independent mixes on repeat-loop inputs. On an RX 580, `loop_ctrl_concat.spv` drops from 6144 to 0 calls (53.85 to 0.00 ms across 64 decode tokens) and combined mix+concat time drops 14.0% (305.3 to 262.5 ms).
- Inkling2 on Vulkan dispatches `gemv_split_f32_r1.spv` (one row per workgroup) for small under-filled F32 matrices (`rows <= 128`) in decode instead of 6 rows per workgroup. On an RX 580, `ctrl.down` (`64x4608`) uses 64 workgroups instead of 11 and drops 16.4% (75.18 to 62.87 ms across 64 tokens, 96.4 to 115.3 GB/s).
- Inkling2 on Vulkan uses the shared dynamic multi-column GEMV kernels (`gemv_m_<fmt>.spv`) for dense projections of 6 to 9 tokens and for F32 projections of 2 to 9 tokens instead of falling back to prefill `gemm_*`. On an RX 580, DSpark verify GPU busy time across 31 rounds drops 23.4% (7875.7 to 6036.3 ms, -59.3 ms/round).
- The DSpark Vulkan drafter uses `gemv_m_<fmt>.spv` for non-Q8_0 projections wider than 5 tokens (`lm_head` Q5_K at batch 7) instead of `gemm_*`. On an RX 580, `dflash.draft` drops 12.3% (17.63 to 15.46 ms/round). Q8_0 draft projections stay on `gemm_q8_0` because un-staged `gemv_m_q8_0` is 2.7x slower at batch 8.
- Inkling2 DSpark on Vulkan uses the shared adaptive speculative gate (`qwen4_vk_spec_gate_*`) to pick the draft length (0 to 4) from measured round times and fall back to plain decode when drafting does not pay.
- `--spec-gate=0` now also disables the adaptive speculative gate for Inkling2 DSpark on Vulkan.
- Inkling2 DSpark verify on Vulkan groups duplicate expert routes with `gemv_expert_<fmt>_g2`/`_g3` (splitting counts of 4 into two `g2` pairs to avoid VGPR spills), writes `meta`/`sorted` on the CPU to skip `moe_bucket.spv` on non-grouped waves, and runs small wide F32 projections (`rows <= 128`, `cols >= 512`) with 256-thread `gemv_split_f32_m.spv`. On an RX 580, fixed-width verify drops from 91.8 to 72.1 ms (w2), 107.8 to 89.6 ms (w3), 120.3 to 105.6 ms (w4), and 199.3 to 160.0 ms (w8).
- The Qwen4 MTP drafter on Vulkan stores keys and values in F16. On devices with sparse buffers, its caches grow in place in steps of 4096 positions.
- The KV cache of Qwen4 on Vulkan grows in place, 4096 positions at a time. Before, each growth kept the old and the new cache in VRAM and moved most experts out: above 131072 tokens of context this occurred each 4096 tokens. A new conversation gives the memory of a long one back to the experts.
- Qwen4 on Vulkan scores the index pools of its sparse attention with a new kernel, and selects them with one workgroup for each row in prefill. On an RX 580 with 138000 tokens of context, a layer takes 0.23 ms and not 1.2 ms for the scores of a round of `--mtp 3`, and prefill takes 1.6 ns and not 7.6 ns for each pool and token.
- Qwen4 on Vulkan streams up to 8 missed experts in one group during prefill, before at most 4 with 256 rows in total, and multiplies the last rows of each expert with a kernel for 16 rows. In a benchmark of one MoE layer on an RX 580 in q2_k, uploads included, the time drops from 38.5 to 31.3 ms for 2048 rows and from 12.7 to 9.2 ms for 400 rows. The streaming buffer takes about 11 MiB more VRAM.
- Qwen4 on Vulkan reads a prompt faster, most of all short parts: the projections of the hyper-connection mixer and the router split their columns between workgroups when the batch is small. On an RX 580 the two mixer projections take 0.58 ms and not 1.52 ms for 400 tokens, and 2.46 ms and not 4.06 ms for 2048. The prefill workspace grows by about 0.5 MiB.
- Qwen4 on Vulkan walks the state of its recurrent layers in prefill with a kernel that needs no barrier for each token. On an RX 580 the walk of one layer drops from 4.4 to 2.6 ms for 2048 tokens and from 0.89 to 0.51 ms for 400. Devices without subgroups of 64 keep the present kernel.
- Qwen4 on Vulkan keeps a small workspace during decode and gives the memory of the prefill workspace to the experts, about 700 MiB at 160000 tokens of context. A prompt part of more than 512 tokens takes it back.
- With `--mtp` or n-gram drafts, Qwen4 on Vulkan no longer stops using a draft length for the rest of the answer after one slow round. It takes three samples before it trusts the cost of a length, and tries a rejected length again after 64 rounds when enough drafts are accepted. `mise run trace --report FILE spec` shows what the depth gate expected and chose.
- Speculative decoding on Vulkan verifies 2 or more drafts much faster with matrices in Q8_0, IQ4_XS, F16, Q2_0, Q2_K, Q3_K, Q4_0 to Q5_1 and the other IQ formats. On an RX 580, a matrix of 12288x2048 with 3 tokens drops from 553 to 139 us in Q8_0 (before Q8_0 moved back to full 8-word blocks; not measured again) and from 444 to 172 us in IQ4_XS.
- Qwen4 on Vulkan no longer keeps a copy of the KV cache in RAM. With `--ctx 256000` this copy used about 6 GB of RAM or swap.

- Qwen4 on Vulkan keeps the raw index keys of its sparse attention in system memory and gives their VRAM to the experts: 2.5 KiB for each token of context, and 0.5 KiB more with `--mtp`. At 155000 tokens this is about 380 MiB, or 450 MiB with `--mtp`. A GPU that shares its memory with the CPU can keep them where they were.
- Qwen4 on Vulkan runs prefill sparse attention with a new kernel that loads 4 consecutive values per lane and updates the softmax once per 4-key block. On an RX 580 with 155000 positions, the attention phase of a 512-row slice drops from 30 ms to 14 ms in F16 and from 37 ms to 15 ms in q8_0.
- Qwen4 on Vulkan scores the index pools for 16 tokens at a time in prefill and selects the top pools with a new kernel. On an RX 580 with 155000 positions and 512 rows, scoring drops from 13.7 ms to 6.5 ms and selection from 5.7 ms to between 1.7 ms and 3.8 ms, by the distribution of the scores.
- Qwen4 on Vulkan runs the hyper-connection mixer of verify rounds (2 to 4 rows) with the two fused pre-mix passes and fuses post-mix injection into the next pass when the weights are F32, BF16 or Q8_0. Standalone `hc_fused` dispatches also split the width across workgroups. On an RX 580 with Q8_0 weights (4x2048, low rank 256), `hc_fused` drops from 15.0 to 4.2-4.5 us for 1 to 4 rows, and the fused pre-mix takes 53.9 us at 2 rows (down 24.5, up 29.4), 72.3 us at 3 rows and 89.0 us at 4 rows. Prefill and single-token decode keep their present paths, and VRAM use does not change.
- Qwen4 on Vulkan selects the top pools of its sparse attention with one kernel in prefill, decode and verify. On an RX 580 with 101000 positions, the selection of a layer drops from 219 to 83 us for one token, from 260 to 82 us for a round of 2 and from 273 to 83 us for a round of 3. For 512 prefill rows it drops from 1.20 to 0.80 ms.
- Qwen4 on Vulkan runs the sparse attention of decode and verify with a new kernel. On an RX 580 with q8_0 keys and values, a layer drops from 97 to 85 us for one token, from 182 to 93 us for a round of 2 and from 267 to 119 us for a round of 3. With F16 it drops from 174 to 117 us for a round of 2.
- Qwen4 on Vulkan reads whole cache lines of the index pools when it scores them in decode and verify. On an RX 580 the scores of a layer drop from 115 to 66 us for a round of 2 with 101000 positions, and from 440 to 96 us with 156000 positions, where the pools do not fit in the L2 cache of the GPU.
- The Qwen4 MTP drafter on Vulkan scores and selects its index pools and attends with the kernels of the other layers. In a benchmark on an RX 580 with 101000 positions, its sparse attention drops from 2.63 to 0.34 ms for each draft step. It takes about 0.4 MiB more VRAM.

### Fixed

- `serve` keeps the tokens of its last answer when the client sends the same text back and the tokenizer splits it in another way. Before, it read the prompt again from the last saved state before the first different token, up to 20257 tokens (55 s) in one agent session.
- Vulkan: Qwen4 waits for the copy of the residual before the head mixer writes it, and the multi-column GEMV with shared memory waits for all lanes before it loads the next block. The second one can give wrong results on devices with subgroups smaller than 64.
- `mise run trace --report FILE shaders` shows each pipeline one time when a run creates it many times.
- Avoids an intermittent NaN during Qwen4 speculative verify on Vulkan (RX 580) in the multi-column Q8_0 GEMV by processing full 8-word Q8_0 blocks instead of 2-word or 4-word parts. The probable cause is a core voltage below the stable value of that card: see `EXPERIMENTS.md`.
- With `--mtp` or `--draft`, `serve` with Qwen4 on Vulkan reuses the answer that it generated. Before, it read each answer again as part of the next prompt. When the client sends the answer back with some different tokens, `serve` continues from the last saved state before the difference.
- Qwen4 on Vulkan sees when the kernel moved its VRAM to system memory on systems that report no eviction (`amd-evicted-vram: 0`), and makes the expert cache smaller. Before, some GiB stayed behind the PCIe bus in long sessions.
- Qwen4 on Vulkan includes `DRAW_INDIRECT` in the source stages of `qwen4_vk_hybrid_barrier_all`, and no longer attaches the trailing fence to the lead submission in the flight recorder (retiring it when the trailing submission completes).

## 26.12.28

### Added

- A Tracy trace plots `io.read_bytes` and `host.copy_bytes`, the completed file read and host copy bytes since the last sample. `mise run trace --report FILE transfers` prints the total of each and the bytes for each decode token, and reports `fill` with the direction `GPU fill`.
- `mise run trace --report FILE latency [--within ZONE] [--top N] [--json]` divides the time of each decode step (plain token, speculative round or LFM3 chain) into GPU busy, expert load, GPU wait, CPU zones and time with no name, compares the slowest 10% of the steps with the median ones and lists the slowest steps. `diff` now counts the tokens of speculative runs, Inkling2 and LFM3 single steps, and only in `bench.decode` when the trace has it.
- `mise run trace --report FILE requests` shows `media_ms` and `media_tokens` for each `serve` request, with the decode, resample, mel and encoder parts in `--json`. The media times agree with the `timings` of the HTTP response. The summary warns when the sampler ignored non-finite logits, with their total and the time of the first one.
- `mise run trace --report FILE experts` shows the Qwen4 MTP drafter's expert hits and misses in a separate `drafter` row (`drafter.hits` and `drafter.misses` plots).
- `serve` chat completions accept `image_url`, and `run` accepts `--image`, for LFM3-VL models with `--mmproj`.
- `mise run trace --report FILE summary --by shape` gives for each kernel the share of the memory peak, the FLOPs per byte of matrix kernels and the time that it saves at the peak (`--peak GB/s`, `--peak-gflops N`, `--sort headroom`), and the part of the GPU time that has bytes. Qwen4 and LFM3 attention, norm, mixer and activation dispatches now have bytes, and attention has `ctx=N`.
- A Tracy trace records the run that made it (architecture, model name, quantization, model bytes, device, build and sampling settings), the prompt token count and hash, and the GPU clock, memory clock, temperature and power from hwmon at most one time each second. `summary` prints the `Run:` and `GPU state:` lines (minimum, mean and maximum) and has both in `--json`. `spec --plain` warns when the model, prompt hash or device differ. Old traces without these records still work.
- `mise run trace --report BEFORE.tracy diff AFTER.tracy` compares two traces: totals, GPU kernels, CPU zones, memory peaks, transfer bytes and `run.info`/`run.prompt` differences. It marks changes below 3% or 3 standard errors as `noise`.
- A Tracy trace records the driver statistics of each compute shader pipeline when the device has `VK_KHR_pipeline_executable_properties` (`gpu.pipeline`). `mise run trace --report FILE shaders [--top N] [--json]` shows GPU time, statistics and a spill mark for each pipeline. The statistics use the driver names as snake_case keys.
- A Tracy trace records each Vulkan allocation in the pools `vram` and `host_visible`, the use of the memory by purpose, the memory and page fault totals of the process, and the bytes of file reads and staging copies. `mise run trace --report` has the commands `memory` and `transfers`. The GPU copy zones have names that tell their purpose (`copy.expert_upload`, not `copy`).
- `mise run trace --report FILE spec` tells if speculative decoding is a gain or an overhead: acceptance by draft position, the cost of each part of a round, the acceptance necessary to break even, and the time that rejected drafts waste. All Qwen4, LFM3 and Inkling 2 drafters send a record for each round. `tokens` shows the record of each round zone.
- `mise run trace --report FILE requests` prints one row for each `serve` request with queue, prefill, time to first token, decode, tokens each second, prompt, cached and output, with p50 and p95. A `serve` trace records `serve.request`, the plot `serve.queue_depth`, the plot `kv.tokens_used`, and the work sizes of `sample`, `tok.encode`, `tok.decode` and `load.part`.
- `mise run trace --report` has the commands `plots` and `tokens` and `--by shape`. The summary shows GPU coverage, idle gaps of each queue with their submit state, and marks an incomplete trace. The `zones` table has an `id` column and one row for each piece of a clipped zone; the JSON keys `submissions` and `longest_submission_ms` are now `buffers`, `batches`, `longest_buffer_ms` and `longest_batch_ms`.
- `scripts/build --tracy` makes `build/ternshift-tracy`, a release build with the Tracy 0.15.1 profiler.
- With `TERNSHIFT_GPU_SUBMISSION_TIMES=1`, `bench` on a GPU prints the longest GPU submission since the model load, with its phase, its layer and its exact time (`max_ns`).
- A Tracy trace has a zone for each GPU submission, dispatch, copy and fill, and the CPU zones `gpu.submit` and `gpu.wait`.
- A Tracy trace records each submitted batch, the GPU work that it could not time, and the error between the GPU and host clocks. The `file` field of a GPU zone gives the workgroups and, when known, the shape and the bytes.
- A Tracy trace times each GPU dispatch, also the expert dispatches of the Qwen4 `--mtp` verify pass and those in conditional blocks (Inkling 2 decode). The summary counts dispatches that a predicate skipped apart, as `Skipped` (JSON key `skipped`), and not as busy time. The zones `conditional ...` are gone.
- Tracy captures of Inkling 2 record the expert hits and misses of prefill, the weight bytes of the expert kernels, and zones inside `inkling2.record`. `experts` shows the data and `pool` says when the thread pool had no work.
- `mise run trace --report` has `--within NAME`, which limits `summary` and `zones` to the CPU zones with that name. The CPU table marks the zones that wait.
- `mise run trace` captures a run with no window and prints a summary of the GPU and CPU times, and reads saved traces.
- Tracy captures show CPU zones for important host work, thread names and expert I/O.
- Tracy captures show the host stages of the Qwen4 GPU and hybrid path and plot CPU expert misses and streamed bytes. Dense prefill submissions have the phase `prefill-dense`, not `split`.
- Tracy captures show the host stages of the LFM3, DFlash2 and Inkling 2 GPU paths and of the vision and audio encoders. LFM3 prefill submissions have the phase `prefill-dense`, not `split`.
- `mise run trace --report` has the commands `experts` (expert cache) and `pool` (imbalance, wake delay and join time of the thread pool).
- GPU zones have the phases `draft`, `verify`, `encoder`, `depth` and `codec` for speculative decoding and for the vision and audio paths. The `depth` and `codec` matrix zones have their shape.
- Tracy captures show CPU zones for the weight upload, the GPU engine setup, the tokenizer load, the Inkling 2 embedding and the speech frames.

### Changed

- Plain decode of Qwen4 on Vulkan is about 3% faster: the hyper-connection pre-mix uses two GPU passes, not three.
- Inkling 2 plain decode on Vulkan writes each descriptor set one time, not at each dispatch. This removes host time between GPU submissions.
- With a separate transfer queue, Qwen4 decode adjusts expert uploads to the time available.
- With a separate transfer queue and a free CPU core, Qwen4 decode also loads experts that the last token used, before their layer needs them.
- `--prio low|high` replaces `--profile balanced|performance`. It sets only who goes first when other programs want the machine: CPU, I/O and Vulkan queue priority, and the length of a GPU submission. `low` is the default, and `high` is the default of `bench` and `perplexity`. The memory margins, prefill chunk limits and expert cache are now the same for both, so `low` uses about 250 MiB more VRAM than `balanced` did. Qwen4 at `low` is about 24% faster in decode and 19% faster in prefill than at `balanced`. The key in the router file and in the output of `infer-batch` is `prio`.
- The README is shorter and starts with a download and a first run.
- The notes of a release on GitHub come from this file.

### Fixed

- `serve` with Qwen4 on Vulkan no longer crashes at the second request, or at exit. Expert loading kept memory of the first request after its release. The router loaded the model again after each crash, so no request used the prompt cache.
- The model list of the router reports the context size of each model (`meta.n_ctx`, `context_length`), so Pi shows the value of `--ctx` and not 128k.
- The model lists of `serve` and of the router report `image` or `audio` in `input_modalities` when `--mmproj` gives them, also before the router loads the model. Pi can then attach images.
- `GET /props` reports the chat template of the model and its reasoning levels (`chat_template_caps.reasoning_effort_levels`), so Pi can set the reasoning effort.
- LFM3 initial KV and state buffers report as `kv`, vision output slots that the encode allocates report as `encoder`, and the multimodal overlay buffer reports as `staging` in `memory`.
- After a timestamp read reports that the GPU device is lost, the engine submits no more GPU work.
- `mise run test --models` measures the GPU submissions of a new release build, not of an old one.
- `bench` with an LFM3-DFlash2 `--draft-model` measures the DFlash2 decode, not the plain decode, and prints the accepted and drafted tokens. It accepts `--draft-tree`.

### Removed

- The options `--metrics`, `--metrics-json` and `--metrics-window`.
- The option `--profile`. Use `--prio`.
- The option `--prefetch-router-q8`. Qwen4 decode now loads experts before their layer automatically, and is faster.
- The `--profile-vk` flag and its per-op GPU timing table.
- The environment variable `TERNSHIFT_ENCODER_PROFILE`.

## 26.12.27

The first public release.

### Added

- LFM3, Qwen4 35B-A3B and Inkling 2 on the CPU and on Vulkan GPUs.
- Models larger than the GPU memory: the busiest experts run on the GPU, the others on the CPU.
- Speculative decoding: `--mtp` for Qwen4, `--draft` for LFM3, and `--draft-model` for LFM3 and Inkling 2.
- An API server compatible with OpenAI, for one model or for a folder of models.
- LoRA adapters for LFM3 and Qwen4.
- A Linux binary for x86-64 processors with AVX2.

### Known issues

- Qwen4 on the GPU: if the state in GPU memory becomes corrupt, the engine can give a wrong answer without an error.
- LFM3 Q4_0 on the GPU: two runs with the same prompt can give slightly different scores.
