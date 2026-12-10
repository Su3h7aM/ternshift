# Bento + Shokado Capability Matrix

- **Pinned Shokado / Bento revision:** `6eceee0bb121da408050d79a5162bf80756bf925` (`0.1.1-alpha`, MIT, vendored as `third_party/shokado/bento.h` + `third_party/shokado/std.bento`)
- **Host compiler / tools:** `clang` (C11), `odin dev-2026-12-nightly:709b1cf`, `glslc 2026.4`, `spirv-val` / `spirv-dis` (SPIRV-Tools v2026.4)
- **Measured GPU:** AMD Radeon RX 580 Series (`RADV POLARIS10`, `vendorID=0x1002`, `deviceID=0x67df`), Mesa RADV `26.3.2-arch3.1`, Vulkan API `1.4.363`, Linux `7.3.8-1-cachyos`
- **Untested GPUs (explicitly marked):** RDNA2/3/4, NVIDIA Turing/Ampere/Ada/Blackwell, Intel Arc, Apple/MoltenVK, Qualcomm/ARM mobile.

Legend: `native` = direct hardware & SPIR-V instruction support; `emulated` = legal SPIR-V or language lowering, software/multi-instruction on target GPU; `unavailable` = unsupported by compiler or device; `untested` = supported in spec/source, not yet executed on hardware.

## 1. Core Compute & Memory ABI

| Capability | Bento Frontend | Shokado SPIR-V (`vulkan1.2`) | RX 580 (RADV Polaris10) | Notes / Verification |
|---|---|---|---|---|
| Compute stage & workgroup size | `native` (`[[stage(.Compute), workgroup_size(X,Y,Z)]]`) | `native` (`OpExecutionMode LocalSize`) | `native` (max 1024 invocations, 1024×1024×1024) | Verified via `spirv-val` + `spirv-dis` |
| Storage buffers (`std430`) | `native` (`[[storage(N)]]`) | `native` (`StorageBuffer`, Set 0, Binding N when no `[[constant]]`) | `native` (max range 2 GiB+, >= 16 bindings) | Matches `create_compute_pipeline` ABI 1:1 |
| Scalar block layout | `native` (`[[layout(.Scalar)]]`) | `native` (`--vk-scalar-block-layout`) | `native` (`scalarBlockLayout = true`) | Not currently enabled in `create_device`; enable feature-gated if used |
| Push constants (`[[immediate]]`) | `native` (`[[immediate(offset)]]`) | `native` (`PushConstant` Block) | `native` (`maxPushConstantsSize = 256` B) | Verified via `spirv-dis` |
| Workgroup shared memory (LDS) | `native` (`let x: workgroup [array; N]T`) | `native` (`Workgroup` storage class) | `native` (`maxComputeSharedMemorySize = 65536` B) | `[[workgroup_limit(B)]]` compile-time check supported |
| Barriers & memory fences | `native` (`std::barrier`, `std::fence`) | `native` (`OpControlBarrier`, `OpMemoryBarrier`) | `native` | Explicit execution/memory scopes & semantics |
| Buffer Device Address (BDA) | `unavailable` | `unavailable` | `native` (unused by engine) | Not needed; engine uses descriptor-bound storage buffers |
| Vulkan `OpSpecConstant` | `unavailable` | `unavailable` | `native` | Replaced by Bento `feature` + `const if` + `skd_ir_instantiate` (AOT or runtime C ABI) |

## 2. Numeric Types & Packed Storage

| Capability | Bento Frontend | Shokado SPIR-V (`vulkan1.2`) | RX 580 (RADV Polaris10) | Notes / Verification |
|---|---|---|---|---|
| `f32` / `i32` / `u32` ALU & vectors | `native` | `native` | `native` | Primary compute path on Polaris |
| `f16` ALU (`shaderFloat16`) | `native` (`f16`, `f16x2`, `f16x4`) | `native` (`OpCapability Float16`) | `unavailable` (`shaderFloat16 = false`) | Polaris has no native FP16 ALU; use `f32` ALU + packed `u32` `unpack_half2x16` |
| `bf16` native type | `unavailable` | `unavailable` | `unavailable` | Same as GLSL: load `u16`/`u32`, `uint_bits_to_float(x << 16)` |
| 16-bit storage (`storageBuffer16BitAccess`) | `native` (`u16`/`i16`/`f16` in storage) | `native` (`SPV_KHR_16bit_storage`, core SPIR-V 1.3) | `native` (`storageBuffer16BitAccess = true`) | Feature-gate before emitting `StorageBuffer16BitAccess`; `create_device` does not enable it yet |
| 8-bit storage (`storageBuffer8BitAccess`) | `native` (`u8`/`i8` in storage) | `native` (`SPV_KHR_8bit_storage`, core SPIR-V 1.5) | `native` (`storageBuffer8BitAccess = true`, `shaderInt8 = true`) | Feature-gate before emitting; `u32`/`u32x4` aligned loads remain preferred for coalescing |
| `pack_half2x16` / `unpack_half2x16` | `native` (`std::pack_half2x16`, `std::unpack_half2x16`) | `native` (`GLSL.std.450`) | `native` (`v_cvt_f32_f16` / `v_cvt_pkrtz_f16_f32`) | Fast hardware conversion on Polaris without `shaderFloat16` |
| Bit extraction / insertion | `native` (`std::bitfield_extract`, `std::bitfield_insert`, `find_lsb`, `find_msb`, `bit_count`) | `native` (`OpBitFieldUExtract` / `SExtract` / `Insert`) | `native` (`v_bfe_u32` / `v_bfe_i32`) | Critical for Q4_K / Q5_K / Q6_K / IQ unpack |
| `fma` & fast-math contraction | `native` (`std::fma`, `[[math(...)]]`, `--math-flags`) | `native` (`Fma` / drops `NoContraction`) | `native` (`v_fma_f32` / `v_mad_f32`) | **Important:** Bento emits `NoContraction` by default; pass `TERNSHIFT_BENTO_MATH_CONTRACT` (`SKD_IR_FAST_ALLOWCONTRACT`) or explicit `std::fma`! |
| Trinary min/max (`min3`/`max3`/`median3`) | `native` (`std::min3`, `std::max3`, `std::median3`) | `native` (`VK_AMD_shader_trinary_minmax`) | `native` (extension rev 1) | Emulated cleanly when extension disabled |

## 3. Subgroups (Wave64 / Portable)

| Capability | Bento Frontend | Shokado SPIR-V (`vulkan1.2`) | RX 580 (RADV Polaris10) | Notes / Verification |
|---|---|---|---|---|
| Subgroup basic/vote/ballot/arithmetic/shuffle/clustered/quad | `native` (`std::SimdGroup`, `std::simdgroup_*`, `std::quad_*`) | `native` (`GroupNonUniform*`) | `native` (fixed `subgroupSize = 64`, `computeFullSubgroups = true`) | Verified via `simdgroup.bento` + `spirv-val` |
| Dynamic subgroup broadcast (`subgroupBroadcastDynamicId`) | `native` (`std::simdgroup_broadcast`) | `native` (`OpGroupNonUniformBroadcast`) | `native` (`subgroupBroadcastDynamicId = true`) | Enabled in `create_device` |
| Subgroup rotate (`VK_KHR_shader_subgroup_rotate`) | `native` (`std::simdgroup_rotate`) | `native` (`--vk-subgroup-rotate`) or `emulated` via shuffles | `native` (extension rev 2, not enabled in `create_device`) | Emulated via shuffles on `vulkan1.2` default |
| Uniformity analysis | `native` (compile-time proof) | `native` | N/A | Rejects divergent barriers/subgroup ops at compile time |

## 4. Atomics, Integer Dot Product & Matrix Hardware

| Capability | Bento Frontend | Shokado SPIR-V (`vulkan1.2`) | RX 580 (RADV Polaris10) | Notes / Verification |
|---|---|---|---|---|
| 32-bit int atomics (workgroup & storage) | `native` (`std::atomic_add`, etc.) | `native` (`OpAtomic*`) | `native` | Used in QSA radix histogram & MoE routing |
| 32-bit float atomics (`VK_EXT_shader_atomic_float`) | `native` (`std::atomic_add` on `f32`) | `native` (`--vk-atomic-float`) | `unavailable` (`shaderBufferFloat32AtomicAdd = false`) | Not used on Polaris |
| Integer dot product (`dot4_add_i8` / `dot4_add_u8`) | `native` (`std::dot4_add_i8`, `std::dot4_add_u8`) | `native` (`OpSDot`/`OpUDot` with `--vk-integer-dot-product`) or `emulated` | `emulated` (`shaderIntegerDotProduct = true`, ALL `*Accelerated = false`) | Do NOT enable on Polaris; gate strictly on `caps.integer_dot_product_4x8_signed_accelerated` |
| Mixed float dot product (`dot2_add`) | `native` (`std::dot2_add`) | `native` (`VK_VALVE_shader_mixed_float_dot_product`) | `unavailable` (`shaderFloat16 = false`) | Feature-gated for future GPUs |
| Cooperative matrix (`VK_KHR_cooperative_matrix`) | `unavailable` | `unavailable` | `unavailable` | Neither Shokado nor Polaris supports `VK_KHR_cooperative_matrix` |

## 5. Compilation, Specialization & Linking Pipeline

| Capability | Status | Verification |
|---|---|---|
| Separate module compilation (`.bento` -> `.sbc`) | `native` | Verified (`std.bento` -> `std.sbc`, 147 KiB) |
| Multi-module IR linking (`skd_link`) | `native` | Verified in `bento_shim.c` (`ternshift_bento_link_spirv`) |
| Uber-shader `feature` + `const if` dead-branch elimination | `native` | Verified in `vk.test_bento_runtime_compile_link_and_feature_specialize` (7.16 ms total for std + shader + 2 variants) |
| Optimizer (`SKD_OPT_ALL`: SROA, mem2reg, CSE, algebra, bits, fold, ifconv, inline, loop, DCE) | `native` | Enabled in both AOT CLI and Odin runtime C ABI |
| Runtime Odin C ABI (`core:dynlib` -> `libternshift_bento.so`) | `native` | Verified with `ODIN_TEST_FAIL_ON_BAD_MEMORY=true` (zero leaks) |
| AOT CLI (`build/bento-compile`, `mise run shaders-bento`) | `native` | Verified; GLSL `mise run shaders` kept 100% intact |

## 6. Known Shokado/Bento Limitations & Workarounds

1. **No `OpSpecConstant`:** GLSL shaders `lfm3_fused_res_norm`, `qwen4_gemv_m_*`, and `lfm3_gemv_m_*` use `layout(constant_id = 0/1)` for workgroup size or `M`.
   - **Workaround:** Bento `feature` + `const if` instantiated per variant (AOT for fixed set, or runtime via `ternshift_bento_link_spirv`). Cost: zero runtime overhead (actually *better* codegen because loop bounds and workgroup arrays are true compile-time constants); tiny compilation cost (< 5 ms per variant).
2. **Default `NoContraction` on FP arithmetic:** Without `TERNSHIFT_BENTO_MATH_CONTRACT` (`SKD_IR_FAST_ALLOWCONTRACT`) or explicit `std::fma`, Shokado marks `a * b + c` as `NoContraction`, preventing GCN `v_fma_f32`/`v_mad_f32` fusion.
   - **Workaround:** Enable `TERNSHIFT_BENTO_MATH_CONTRACT` by default for compute kernels and use explicit `std::fma` in hot dot/GEMM loops; keep `--strict-math` available for exact verification.
3. **Descriptor binding numbering:** Shokado assigns storage buffer bindings sequentially *after* any `[[constant]]` buffers in set 0.
   - **Workaround:** Use only `[[storage(N)]]` and `[[immediate(offset)]]` (push constants) in compute shaders — never `[[constant]]`. Verified via `spirv-dis`: `[[storage(N)]]` maps 1:1 to `DescriptorSet 0, Binding N`.
4. **No `VK_KHR_cooperative_matrix` / `bf16`:** Neither is supported on RX 580 Polaris either. BF16 uses packed `u32` + `uint_bits_to_float(x << 16)` (identical to GLSL).
