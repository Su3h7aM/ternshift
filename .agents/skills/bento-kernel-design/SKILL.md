---
name: bento-kernel-design
description: Design and integrate modular Bento shaders and Odin host code for quantization and compute kernels in Ternshift. Use when adding a new quant format, refactoring shared shader code, or wiring CPU and Vulkan dispatch.
---

# Bento Kernel Design in Ternshift

Keep shared math in Bento libraries and keep each kernel file small, focused on its workgroup layout and inner loop. Mirror the same contract across `src/quant/`, `src/cpu/`, `src/vk/`, and `shaders/`.

## 3-Layer Shader Architecture

Every new quantization format MUST follow this three-layer Bento layout from the start:

1. **Layer 1 — Shared stdlib (`shaders/lib/<family>_decode.bento`)**:
   - Format-agnostic primitives reused across all codes in the family: constants, hash/LUT tables, tile addressing, coarse/fine decoders, `unpack_i8x4_f32`, FMA/dot helpers, and epilogues.
   - Never duplicate these in per-code libraries or kernels.
2. **Layer 2 — Per-code base library (`shaders/lib/<family>_<code>.bento`)**:
   - Workload-agnostic tile-row / tile-block decode and dot functions for one code (no GEMV-only or GEMM-only scheduling assumptions).
   - Acts as a second library layer so both decode (M=1) and prefill (M>1) kernels reuse the exact same bit-windowing and tile decode logic.
3. **Layer 3 — Workload-specialized kernels (`shaders/kernels/<family>_gemv_<code>.bento`, `<family>_gemm_<code>.bento`)**:
   - Thin entry kernels that import Layer 1 + Layer 2 and own only the workload schedule: workgroup tiling, K-split, activation reuse across tokens (prefill), and reduction/epilogue.
   - Share one push-constant `Params` layout across sibling kernels (with `out_offset` for barrier-free microbenchmark loops).
   - Optimize for the real testable GPU first; no speculative untested coopmat/advanced paths unless asked.
   - `src/shokado/` is our in-repo Bento compiler: report any compiler bug, missing language/SPIR-V feature, or codegen optimization opportunity instead of hiding it behind a slow workaround.
4. **Shader build script (`scripts/lib/shaders/<family>.sh`)**:
   - Compile Layer 1 and Layer 2 with `compile_lib`, compile Layer 3 with `compile_kernel`, and link all `.sbc` modules with `link_spv` / `link_spv_variants`.
5. **Reuse existing pipelines**:
   - Reuse shared shaders (such as `hadamard_block` via `create_hadamard_block_pipeline`) instead of writing duplicate rotation shaders.
6. **Odin host alignment**:
   - `src/quant/<family>.odin`: format specs, validation, pure CPU reference decode and matvec.
   - `src/tensor/dtype.odin`: register `DType` enum values, block layouts, and names.
   - `src/cpu/scratch.odin` + `src/cpu/matmul.odin`: pre-allocate scratch buffers in `Scratch`; never allocate/free per `mat_mul` call.
   - `src/vk/<family>.odin`: `#assert(size_of(Params) == ...)` matching the Bento struct, pipeline creation, and dispatch helpers.
7. **Tests and docs**:
   - Add behavior tests in `tests/quant/`, `tests/cpu/`, and `tests/vk/` using synthetic deterministic inputs.
   - Update `CHANGELOG.md` under `## Unreleased` and `EXPERIMENTS.md` for measured dead ends, using Simplified Technical English (ASD-STE100).
   - Verify with `mise run shaders && mise run check && mise run test --changed` (plus `--asan` for pointer/allocator changes).
