---
name: bento-kernel-design
description: Design and integrate modular Bento shaders and Odin host code for quantization and compute kernels in Ternshift. Use when adding a new quant format, refactoring shared shader code, or wiring CPU and Vulkan dispatch.
---

# Bento Kernel Design in Ternshift

Keep shared math in Bento libraries and keep each kernel file small, focused on its workgroup layout and inner loop. Mirror the same contract across `src/quant/`, `src/cpu/`, `src/vk/`, and `shaders/`.

## Architecture checklist

1. **Shared Bento library** (`shaders/lib/<family>_decode.bento`):
   - Put shared constants, hash/LUT tables, tile address math, coarse/fine decode helpers, dot helpers, and epilogues here.
   - Do not duplicate shared helpers across sibling kernel files.
2. **Per-code Bento kernels** (`shaders/kernels/<family>_gemv_<code>.bento`):
   - Import the shared library and `subgroups`.
   - Use one shared push-constant `Params` layout across sibling kernels when possible (include `out_offset` so microbenchmarks can time barrier-free loops).
   - Optimize for the real testable GPU first. Do not add untested cooperative-matrix or advanced-GPU fallback paths unless asked.
3. **Shader build script** (`scripts/lib/shaders/<family>.sh`):
   - Compile the shared library once with `compile_lib`, compile each kernel with `compile_kernel`, and link with `link_spv` (or `link_spv_variants` when feature flags differ across Vulkan versions).
4. **Reuse existing pipelines**:
   - Reuse shared shaders (such as `hadamard_block` via `create_hadamard_block_pipeline`) instead of writing duplicate rotation shaders.
5. **Odin host alignment**:
   - `src/quant/<family>.odin`: format specs, validation, pure CPU reference decode and matvec.
   - `src/tensor/dtype.odin`: register `DType` enum values, block layouts, and names.
   - `src/cpu/scratch.odin` + `src/cpu/matmul.odin`: pre-allocate scratch buffers in `Scratch`; never allocate/free per `mat_mul` call.
   - `src/vk/<family>.odin`: `#assert(size_of(Params) == ...)` matching the Bento struct, pipeline creation, and dispatch helpers.
6. **Tests and docs**:
   - Add behavior tests in `tests/quant/`, `tests/cpu/`, and `tests/vk/` using synthetic deterministic inputs.
   - Update `CHANGELOG.md` under `## Unreleased` and `EXPERIMENTS.md` for measured dead ends, using Simplified Technical English (ASD-STE100).
   - Verify with `mise run shaders && mise run check && mise run test --changed` (plus `--asan` for pointer/allocator changes).
