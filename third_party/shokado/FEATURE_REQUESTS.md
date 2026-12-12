# Bento and Shokado feature requests

These are features the ternshift shaders could use that the pinned Bento/Shokado revision (see `PINNED_REVISION`) does not provide. Each entry says what is missing, what it would buy us, what we do today instead, and where the evidence is. Use this list when updating the pinned revision or when talking to upstream.

When a kernel change hits a missing feature, add an entry here with the measurement or the file that shows the cost. Remove an entry once a pinned revision provides the feature and a kernel uses it.

## Code generation

### Specialization constants (`OpSpecConstant`)

- **Missing:** Bento has no way to declare a Vulkan specialization constant, and Shokado emits none.
- **Benefit:** one SPIR-V module per kernel, with tile sizes, row counts (`M`) and format switches chosen at pipeline creation. Fewer build artifacts and faster shader builds. Tile sizes could be tuned at run time from measurements without relinking.
- **Today:** Bento `feature` + `const if`, instantiated per variant at build time or at run time through `ternshift_bento_link_spirv`. The build emits 789 validated artifacts across the Vulkan 1.2/1.3/1.4 bundles.
- **Evidence:** `docs/bento/capability-matrix.md` (section 6, item 1).

### Workgroup size from specialization constants (`LocalSizeId`)

- **Missing:** `workgroup_size(X, Y, Z)` lowers only to `OpExecutionMode LocalSize` with literal values.
- **Benefit:** the workgroup size could follow the device's subgroup size and limits at pipeline creation instead of needing a separate variant per size.
- **Today:** one build variant per workgroup size.
- **Evidence:** the pinned generator has no option for it; found while adding the Vulkan 1.4 target (commit `910ca98`).

### Zero-initialized workgroup memory

- **Missing:** no codegen for `Workgroup` variables with a null initializer (`VK_KHR_zero_initialize_workgroup_memory`, core in Vulkan 1.3). The engine already enables the feature on the RX 580.
- **Benefit:** a kernel that needs zeroed workgroup memory, such as an accumulating reduction, would not need its own zeroing loop and barrier.
- **Today:** such a kernel must zero the memory itself and then call `std::barrier`.
- **Evidence:** the pinned generator has no option for it; found while adding the Vulkan 1.4 target (commit `910ca98`).

### Expect and assume hints (`SPV_KHR_expect_assume`)

- **Missing:** no Bento builtin for `OpAssumeTrueKHR` or `OpExpectKHR`.
- **Benefit:** lets the driver compiler drop bounds and tail checks that a kernel knows are always true, such as shapes that are multiples of the tile size, and lay out likely branches first.
- **Today:** none; such checks stay in the hot loops.
- **Evidence:** the pinned generator has no option for it; found while adding the Vulkan 1.4 target (commit `910ca98`).

### Per-scope floating-point contraction

- **Missing:** Shokado marks `a * b + c` as `NoContraction` unless contraction is allowed for the whole module (`SKD_IR_FAST_ALLOWCONTRACT`).
- **Benefit:** allow `v_fma_f32`/`v_mad_f32` fusion in hot dot-product loops while keeping strict math elsewhere in the same shader.
- **Today:** `TERNSHIFT_BENTO_MATH_CONTRACT` for the whole module plus explicit `std::fma` in hot loops.
- **Evidence:** `docs/bento/capability-matrix.md` (section 6, item 2).

## Linker and specialization limits

### Independent compute entry point interfaces

- **Missing:** Shokado checks immediate ranges across entry points in one source module. Two entry points with different push-constant types at offset zero trigger an overlap error. The linked SPIR-V also exports the Bento function name, with no override for the Vulkan entry point name.
- **Benefit:** prefill, decode, and split merge could share one source file with their own push-constant layouts and use the same Vulkan pipeline loader.
- **Today:** the GQA entries share a 60-byte push block. The build rewrites the selected `OpEntryPoint` name to `main` and validates all three Vulkan targets.
- **Evidence:** `shaders/kernels/attn_gqa.bento` and `scripts/lib/shaders/attn.sh`.
- **GEMV evidence:** selecting a single-token link variant leaves the full shared 24-byte push block in SPIR-V. Vulkan validation rejects a pipeline with a range sized for the variant's live fields. The GEMV host layouts reserve the full block.

### Dead push-constant members after specialization

- **Missing:** specialization removes references to unused `[[immediate]]` members but retains their declarations in the SPIR-V push-constant block.
- **Benefit:** shared variants could keep smaller host push ranges while the compiler preserves the offsets of active members.
- **Today:** the small-kernel build fragments run `spirv-opt --eliminate-dead-members` on variants with narrower host ranges.
- **Evidence:** the single-token MoE planner declared 56 bytes with a 44-byte host range. Vulkan pipeline validation rejected the range before dead-member elimination.

### Variant-dependent storage buffer types

- **Missing:** the compiler rejects overlapping storage bindings with distinct element types before link-time feature selection can choose one.
- **Benefit:** the same source module could offer scalar and vector storage interfaces at a fixed descriptor layout.
- **Today:** `norm.bento` and `norm_scalar.bento` have separate bindings and share arithmetic through `lib/norm_core.bento`. HC uses the same split in `hc.bento` and `hc_rows.bento`.

### Function cloning and unroll limits during specialization

- **Missing:** the pinned linker hits its function-cloning and unroll limits when a shared kernel is specialized with a smaller workgroup-memory allocation.
- **Benefit:** a 64-row routed GEMM prototype, which has a smaller LDS weight array, reached 362.29 tok/s on Qwen4 GSQ 2K prefill. The shipped shared kernel keeps a 128-row LDS allocation and reached 354.68 tok/s. Higher or configurable limits would let the shared kernel take that 2% gain.
- **Today:** `scripts/lib/shaders/gemm.sh` compiles the same entry point against two `gemm_shape` modules. Each supplies one constant for the weight array. The shared core infers the row count from its length. A feature-dependent `const if` inside generic `run` is rejected. A `workgroup if` instantiates both shapes and exceeds the generic cloning limit.
- **Evidence:** measured on the RX 580 in Performance mode while building the shared GEMM core (commit `a9e9c9f`).
- **GEMV evidence:** nested unrolling of the fixed-width accumulator and quant decode exceeded the function-cloning limit. `shaders/lib/matvec_core.bento` keeps unrolling inside the individual quant decoders and uses bounded loops over activation columns.

### Link-time features in generic functions

- **Missing:** feature-dependent `const if` was rejected inside the generic grouped-attention partition.
- **Benefit:** the partition could select the subgroup reduction in place when linking native and portable kernels.
- **Today:** `grouped_partition` specializes on constant dimensions and calls the concrete `grouped_score` helper to select the reduction.
- **Evidence:** `shaders/lib/attn_core.bento`.
- **GEMV evidence:** the compiler rejected a feature-dependent `const if` in a shared generic matvec function. The entry point in `shaders/kernels/gemv.bento` resolves the feature and passes its value as an ordinary argument for link-time folding.

## Language

### Interfaces or traits for generic parameters

- **Missing:** `interface` is a reserved word that the parser rejects (`bento.h`, "'interface' is reserved").
- **Benefit:** quant formats could be written as types that implement one decode interface, so a shared GEMM or GEMV takes a format type instead of switching on a format constant.
- **Today:** a `const` format parameter with `const if` branches in `shaders/lib/quant_decode.bento`, plus generic `[T: Bound]` for small helpers.
- **Evidence:** measured while consolidating the shared GEMV and GEMM kernels.

### Explicit bindings for `[[constant]]` buffers

- **Missing:** Shokado numbers storage-buffer bindings after any `[[constant]]` buffers in set 0, so a `[[constant]]` buffer shifts every `[[storage(N)]]` binding.
- **Benefit:** constant buffers could be used for small read-only tables without breaking the host binding layout.
- **Today:** kernels use only `[[storage(N)]]` and `[[immediate(offset)]]`, never `[[constant]]`.
- **Evidence:** `docs/bento/capability-matrix.md` (section 6, item 3).

## Not needed on the RX 580, useful on other GPUs

Polaris lacks the hardware for these, so they do not block current tuning. They matter for the portability direction in `AGENTS.md`.

- **Cooperative matrix (`VK_KHR_cooperative_matrix`):** not in Shokado. The main GEMM speedup on RDNA3+, NVIDIA and Intel Arc.
- **Native `bf16` type:** not in Shokado. BF16 weights are loaded as packed `u32` and widened with `uint_bits_to_float(x << 16)`.
- **Buffer device address:** not in Shokado. The engine uses descriptor-bound storage buffers and does not need it today.
