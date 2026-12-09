# Qwen4 decode roofline

## Changes

- Added per-shader decode timing and logical operand reads under `--profile-vk`. Added total and maximum compute queue gaps, including intervals between tokens, to `--metrics`.
- Fused attention residual injection with FFN normalization. Fused FFN injection with the next attention normalization when there is no intervening PLE. Final residual readback and PLE boundaries keep standalone injection. The FFN readback copy and GPU routing now share the same dependency on the FFN stream mix.
- Unrolled the F32 GEMV row loops and the GDN state passes. Compiled SPIR-V no longer has the corresponding dynamically indexed private accumulator or state arrays. Arithmetic and reduction order are preserved by design.

## Integrated GPU battery

1. Use a baseline with the instrumentation commit and a candidate with both W18-G commits, on otherwise identical integration trees. Use the RX 580, exact mode, Performance profile, matched expert residency seeds, and `-o:speed -microarch:native -no-bounds-check`. Record the GPU clocks and each GGUF shard's page-cache residency.
2. Run the same 512-token prompt with up to 128 decode forwards, first with `--profile-vk --metrics-json` for shader breakdown and again without timing instrumentation for throughput. Run `bench --pp 512 --tg 128 --reps 3 --profile-vk --metrics-json` for the zero-based decode reference. The benchmark starts decode from position zero.
3. Compare the greedy token-ID hashes. Run `vk.qwen4_hc_inject_norm_matches_separate_dispatches_bitwise` and the existing GDN decode and F32 router parity tests. The HC fixture compares the residual and both normalized rows bitwise. The existing GDN decode test permits maximum absolute errors of `1e-5` for output and recurrent state, and `1e-6` for convolution state. Check the portable shader variants in the integration battery.
4. Rank each shader by `ms_per_token - read_bytes_per_token / 256e6` from `decode_shaders`. Report before/after ms/token, read bytes/token, effective GB/s, and uninstrumented tok/s. Compare dispatches/token, GPU busy ms/token, compute queue gap ms/token, maximum gap, and GPU idle for CPU experts. A compute gap can overlap work on another queue. Compare gap timing in matched captures, since dispatch timestamps add execution barriers.
5. Stop on a fence over two seconds, a zero sysfs core or memory clock, or a kernel ring timeout, SMU failure, or `failed ret is 65535`. The integrated battery owns the GPU tests and full normal and ASan gates.

The W18-G worktree's `build/w18g/` contains a 512-token prompt and the guarded runner. Run `mise run shaders`, then `python build/w18g/build_guarded.py baseline` in the baseline tree or use `candidate` in the candidate tree. The runner takes the variant name and `run-profile`, `run`, or `bench`. It hashes the greedy IDs and uses a two-second fence deadline. The patch has no per-branch GPU measurements.

## Research

- Local llama.cpp's Vulkan Q4_K and Q5_K GEMV use narrower lane slices, then fold scale and minimum into the accumulated dot. This changes arithmetic order. Its generic Q8_0 path uses aligned vector loads and unrolling. IQ4_XS loads packed words, then does one sub-block's lookup and dot per lane.
- Strata's `engine/src/q4lite/q4_gemv.cu` splits over superblocks to overlap weight loads. Its parity variants preserve the lane folds and reduction order. TensorFold's Vulkan `kernels_pack.zig` and `bench_bench_gemv_qk4.zig` compare row tiles and cache policies using their packed weight layout.
- The prior W17-M RX 580 microbenchmark measured about 197 GB/s on the full-vocabulary Q6_K GEMV. Quantized GEMV arithmetic is unchanged pending live per-shader ranking.
- Decode submits GPU experts, runs the CPU misses, then records combine and the next dense block on the host thread. The next layer's routing still depends on that combine. Measure the remaining queue gaps before choosing how to overlap host recording with CPU expert work.
