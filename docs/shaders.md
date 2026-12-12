# Shaders and kernel layout

All GPU kernels are written in [Bento](https://github.com/shokado/shokado) and compiled to SPIR-V by the pinned Shokado toolchain vendored in `third_party/shokado`. There is no GLSL. Kernels are generic parts that take the quant format, shape and execution mode as compile-time features, so one optimization serves every model and format that uses the part.

## Build

```sh
mise run shaders        # (sources in shaders/, build in scripts/shaders) builds the Bento compiler (bento-lib) and every SPIR-V variant under build/shaders
```

`scripts/shaders` compiles the shared libraries first, then runs one fragment per kernel family from `scripts/lib/shaders/` (`attn`, `gather`, `gemm`, `gemv`, `moe`, `norm`, `quant`, `recurrent`). Every kernel is linked once per feature set and validated with `spirv-val`:

- three Vulkan environments: 1.2 (`build/shaders/`), 1.3 and 1.4 (`build/shaders/vulkan1.3/`, `vulkan1.4/`). The runtime picks the bundle from the enabled device features and limits, never from the vendor or device name.
- three subgroup modes per kernel: `Native` (default file name), `_subgroup` and `_portable`, selected from the device's subgroup size and supported operations.

## Layout

| Path | Role |
|---|---|
| `shaders/lib/quant_decode.bento` | one set of weight decoders for all supported GPU quant formats (Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32 and the IQ family); every GEMV and GEMM links against it |
| `shaders/lib/matvec_core.bento` | the shared matrix-vector core: dense, split, expert gate/up and down, indexed and multi-column variants |
| `shaders/lib/gemm_core.bento` | the shared tiled GEMM core for prefill, including routed and grouped expert GEMMs |
| `shaders/lib/attn_core.bento` | shared attention loops (decode and prefill, sliding window clamp) |
| `shaders/lib/{norm_core,reduce,rope,subgroups,topk}.bento` | RMSNorm, reductions, RoPE, subgroup abstraction (`Native`/`Subgroup`/`Portable`) and top-k selection |
| `shaders/kernels/gemv.bento`, `gemv_split.bento` | decode matrix-vector kernels, instantiated per format and geometry (single-token decode, multi-token verify windows, expert and indexed forms); the split variant serves short-N matrices |
| `shaders/kernels/gemm.bento` | prefill GEMM, instantiated per format |
| `shaders/kernels/attn_gqa.bento`, `attn_qsa.bento`, `qk_norm_rope.bento` | LFM3 grouped-query attention, Qwen4 sparse attention (QSA), fused Q/K norm, RoPE and KV store |
| `shaders/kernels/gdn.bento`, `gdn_verify.bento` | Qwen4 Gated DeltaNet recurrence for prefill, decode and short verify windows |
| `shaders/kernels/hc.bento`, `hc_rows.bento` | Qwen4 Hyper-Connections stages |
| `shaders/kernels/moe_route.bento`, `moe_plan.bento`, `moe_combine.bento` | expert routing, dispatch planning and the weighted combine |
| `shaders/kernels/norm.bento`, `norm_scalar.bento`, `ple.bento`, `gather.bento`, `argmax.bento` | normalization, per-layer embeddings, embedding gather, greedy argmax |

Rules for changing kernels (also in `AGENTS.md`): extend a shared part rather than adding a model-specific kernel, keep every supported quant format working (a format without a tuned path falls back to the generic one), and record a measurement in the commit when a specialized variant is added.

## Toolchain

`third_party/shokado` holds the pinned upstream Bento/Shokado sources (`PINNED_REVISION`, `SHA256SUMS`, MIT license in `COPYRIGHT`). `mise run bento-lib` verifies the checksum, builds `libternshift_bento.so` and the `bento-compile` driver with `clang`, and compiles Bento's `std` module. Missing Bento or Vulkan features that the engine needs are tracked in `third_party/shokado/FEATURE_REQUESTS.md`; what the compiler supports on the target GPUs is in [bento/capability-matrix.md](bento/capability-matrix.md).
