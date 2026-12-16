# Shaders and kernel layout

All GPU kernels are written in [Bento](https://github.com/shokado/shokado) and compiled to SPIR-V by the pinned Shokado toolchain vendored in `third_party/shokado`. There is no GLSL. Kernels are generic parts that take the quant format, shape and execution mode as compile-time features, so one optimization serves every model and format that uses the part.

## Build

```sh
mise run build --release                      # single executable with embedded shader compiler
mise run shaders                              # precompile Vulkan 1.2 for tests
mise run shaders --vulkan-version 1.3         # target another machine
mise run shaders --validate                   # compare embedded output with validated SPIR-V for all targets
mise run build --release --vulkan-version 1.2 # opt in to a precompiled shader directory
```

The default build needs no Vulkan device. `scripts/shaders` prepares portable Bento modules and a link recipe per variant using the kernel families in `scripts/lib/shaders/`. The executable embeds the modules, recipes and pinned Shokado compiler. Distribute `build/ternshift` alone to machines with a compatible CPU and system libraries. GPU execution requires a working Vulkan loader and driver.

On first use the engine picks Vulkan 1.2, 1.3 or 1.4 from the effective API version and enabled features. It loads the native variant and selects `_subgroup` or `_portable` when needed. The cache in `$XDG_CACHE_HOME/ternshift/shaders` uses the target and a SHA-256 digest of the compiler, runtime linker code, options and linked module bytes. A new engine version can reuse unchanged entries. `TERNSHIFT_NO_DISK_CACHE=1` disables persistent caching.

On a cache miss the engine calls Shokado in memory. Pipeline creation reads the entry point and push constant block layout from SPIR-V. `mise run shaders` validates the generator output with `spirv-val` during development. The runtime launches no external shader tools.

An explicit `--vulkan-version` on `build` precompiles all variants into `build/shaders/`. Copy the directory including `.stamp` with that executable. `TERNSHIFT_SHADER_DIR` overrides runtime compilation with an existing precompiled directory.

## Layout

| Path | Role |
|---|---|
| `shaders/lib/quant_decode.bento` | one set of weight decoders for all supported GPU quant formats (Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32 and the IQ family); every GEMV and GEMM links against it |
| `shaders/lib/matvec_core.bento` | the shared matrix-vector core: dense, split, expert gate/up and down, indexed and multi-column variants |
| `shaders/lib/gemm_core.bento` | the shared tiled GEMM core for prefill, including routed and grouped expert GEMMs |
| `shaders/lib/attn_core.bento` | shared attention loops (decode and prefill, sliding window clamp) and the typed KV cache store and load helpers for every `--cache-type-k/-v` format |
| `shaders/lib/{norm_core,reduce,rope,subgroups,topk}.bento` | RMSNorm, reductions, RoPE, subgroup abstraction (`Native`/`Subgroup`/`Portable`) and top-k selection |
| `shaders/lib/route_plan.bento` | MoE dispatch planning parts shared by `moe_plan`, the fused `moe_route` tail and `moe_bucket`: residency lookup and route ranks |
| `shaders/kernels/gemv.bento`, `gemv_split.bento` | decode matrix-vector kernels, instantiated per format and geometry (single-token decode, multi-token verify windows, expert and indexed forms); the split variant serves short-N matrices |
| `shaders/kernels/gemm.bento` | prefill GEMM, instantiated per format |
| `shaders/kernels/attn_gqa.bento`, `attn_qsa.bento`, `qk_norm_rope.bento`, `attn_rel.bento` | grouped-query attention (LFM3, and Inkling2 through the `attn_core::AttnExt` relative-bias, sink and element-gate hooks; `PrefillSpec.Mask=Block` gives the DFlash draft block bidirectional attention over its causal context), Qwen4 sparse attention (QSA), fused Q/K norm, RoPE and KV store, Inkling2 query clipping and KV store |
| `shaders/kernels/gdn.bento`, `gdn_verify.bento` | Qwen4 Gated DeltaNet recurrence for prefill, decode and short verify windows |
| `shaders/kernels/hc.bento`, `hc_rows.bento`, `hc_premix_*.bento` | Qwen4 Hyper-Connections stages and fused decode pre-mix passes |
| `shaders/kernels/moe_route.bento`, `moe_plan.bento`, `moe_bucket.bento`, `moe_combine.bento` | expert routing, decode dispatch planning, prefill expert buckets and `gemm_grouped` tiles, and the weighted combine (with or without a shared expert) |
| `shaders/kernels/dflash.bento` | DFlash draft head: trunk tap mix with RMSNorm, Markov gate and draft logits; the draft layers run on the shared GEMM, norm, attention and activation kernels |
| `shaders/kernels/norm.bento`, `norm_scalar.bento`, `ple.bento`, `gather.bento`, `argmax.bento` | normalization, per-layer embeddings, embedding gather, greedy argmax |

Rules for changing kernels (also in `AGENTS.md`): extend a shared part rather than adding a model-specific kernel, keep every supported quant format working (a format without a tuned path falls back to the generic one), and record a measurement in the commit when a specialized variant is added.

## Toolchain

`third_party/shokado` holds the pinned upstream Bento/Shokado sources (`PINNED_REVISION`, `SHA256SUMS`, MIT license in `COPYRIGHT`). `mise run bento-lib` verifies the checksum, builds the shared compiler object `bento.o` and the `bento-compile` driver with `clang`, and compiles Bento's `std` module. The driver, tests and default executable link the same object statically. Missing Bento or Vulkan features that the engine needs are tracked in `third_party/shokado/FEATURE_REQUESTS.md`. See [bento/capability-matrix.md](bento/capability-matrix.md) for GPU support.
