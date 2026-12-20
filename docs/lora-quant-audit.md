# Quantized LoRA adapter contract audit

This audit records the GGUF LoRA contract emitted by Muse Ember and compares it
with llama.cpp's adapter loader and quantization decoders, ternshift's
`tensor.DType` layouts, and ternshift's Vulkan LoRA upload/dispatch paths.
No production code was changed by this audit.

## Observed Muse Ember exports

Muse Ember emits GGUF v3 LoRA adapters with `general.alignment = 32` and one
`<base>.lora_a` / `<base>.lora_b` tensor pair per adapted projection. The
observed profiles are:

| Profile | A tensor | B tensor | Rank | LFM3 pairs | Qwen4 pairs |
| --- | --- | --- | --- | --- | --- |
| F16 | F16 | F16 | 32 | 153 | 40 |
| Q4_K_S | Q4_K | F16 | 32 | 153 | 40 |
| Q8_0 | Q8_0 | Q8_0 | 32 | 153 | 40 |

The LFM3 files use `cols` 2048 or 7680; the Qwen4 files use `cols` 2048 or
4096. Every B matrix has 32 columns (`rank = 32`) and is either F16 or one
Q8_0 block wide.

The common metadata is:

- `general.architecture`: the base architecture (`lfm3` or a `qwen*` prefix).
- `general.type = "adapter"`.
- `adapter.type = "lora"`.
- `adapter.lora.alpha` as GGUF F32, equal to 64 in all observed files. With
  rank 32 this gives the delta scale `alpha / rank = 2`.
- `general.quantization_version`, plus ordinary `general.*` metadata.

No adapter-specific quantization metadata is present. Dtypes come from the
GGUF tensor records; rank comes from `lora_a`'s second GGUF dimension (and is
cross-checked against `lora_b`'s first dimension).

For a base projection with GGUF dimensions `[cols, rows]` and logical shape
`rows x cols`, the adapter dimensions are:

```text
lora_a: [cols, rank]    logical rank x cols, row-major
lora_b: [rank, rows]    logical rows x rank, row-major
delta:  scale * B * (A * x)
```

## Comparison with llama.cpp

References are to llama.cpp commit
`2d69dd657e5ef863759e435e42feed3bcbf01dff`:

- <https://github.com/ggml-org/llama.cpp/blob/2d69dd657e5ef863759e435e42feed3bcbf01dff/src/llama-adapter.cpp>
- <https://github.com/ggml-org/llama.cpp/blob/2d69dd657e5ef863759e435e42feed3bcbf01dff/convert_lora_to_gguf.py>
- <https://github.com/ggml-org/llama.cpp/blob/2d69dd657e5ef863759e435e42feed3bcbf01dff/ggml/src/ggml-common.h>
- <https://github.com/ggml-org/llama.cpp/blob/2d69dd657e5ef863759e435e42feed3bcbf01dff/ggml/src/ggml-quants.c>
- <https://github.com/ggml-org/llama.cpp/blob/2d69dd657e5ef863759e435e42feed3bcbf01dff/ggml/src/ggml.c>

### Metadata and tensor geometry

llama.cpp's converter emits `general.type = "adapter"`,
`adapter.type = "lora"`, `general.architecture`, and
`adapter.lora.alpha`; the loader checks those keys and checks
`A.ne[0] == base.ne[0]`, `B.ne[1] == base.ne[1]`, and
`A.ne[1] == B.ne[0]`. ternshift matches the observed Muse Ember metadata and
shape contract.

Two intentional differences remain in the adapter loader:

- llama.cpp ignores adapter tensors whose name ends in `_norm.weight`
  (`llama-adapter.cpp`); ternshift rejects every tensor name that is not
  `.lora_a` or `.lora_b` (`lora_collect_builds`). Muse Ember emits no norm
  tensors in the observed profiles.
- llama.cpp treats a missing `adapter.lora.alpha` as zero and has special
  flipped A/B handling for `token_embd.weight`; ternshift rejects a missing or
  non-positive alpha and rejects `token_embd.weight` targets. Muse Ember emits
  a positive alpha and no token-embedding targets.

### Block sizes and row strides

`ggml_row_size(type, ne)` is `type_size * ne / blck_size` and requires `ne`
to be a whole number of blocks; `ggml_nbytes` then multiplies that row size by
all outer dimensions. GGUF has no per-row padding beyond those blocks.
ternshift's `gguf.tensor_nbytes` and `lora_validate_tensor_bytes` implement
the same rule: `dims[0]` must be divisible by the dtype block size, and the
whole tensor must be an exact multiple of the block byte size.

This has two concrete consequences for the rank-32 Muse Ember files:

1. Q4_K has 256 values per 144-byte superblock. A Q4_K `lora_a` row has
   `cols` values, so `cols` must be a multiple of 256 (2048 and 7680 both
   qualify). A Q4_K `lora_b` row has `rank` values, so a rank-32 B cannot be
   Q4_K; Muse Ember stores B as F16 instead.
2. Q8_0 has 32 values per block. A rank-32 `lora_b` row is exactly one Q8_0
   block, so its GGUF row size is 34 bytes. A Q8_0 `lora_a` row has
   `cols / 32` blocks and is `(cols / 32) * 34` bytes.

### Decoder layouts

The official and ternshift block layouts agree:

| Format | Elements/block | Host bytes/block | Layout | ternshift |
| --- | ---: | ---: | --- | --- |
| F16 | 1 | 2 | IEEE binary16 | `tensor.DType.F16`, `quant.dequantize_row_f16`; GPU F16 scalar/vector loads |
| Q4_K | 256 | 144 | `d@0` F16, `dmin@2` F16, `scales[12]@4`, `qs[128]@16` | `tensor.DType.Q4_K`, `quant.Block_Q4_K`, `quant.dequantize_q4_k`, GPU `quant_decode::dot_q4_k_32` |
| Q8_0 | 32 | 34 | `d@0` F16, `qs[32]@2` signed int8 | `tensor.DType.Q8_0`, `quant.Block_Q8_0`, `quant.dequantize_q8_0`, GPU `quant_decode::dot_q8_0_32` on 36-byte device blocks |

For Q8_0, both decoders compute `x[i] = f16(d) * qs[i]`. For Q4_K, both use
eight 32-value sub-blocks per superblock, the `get_scale_min_k4` 6-bit
scale/min unpacking, low nibbles for the first 32 values of each 64-value
chunk, and high nibbles for the next 32; ternshift's CPU and Vulkan decoders
match the llama.cpp formula.

The one deliberate device-layout difference is Q8_0: ternshift keeps the
34-byte GGUF layout on the host and repacks each block to 36 bytes for Vulkan
(`d` F16, two zero padding bytes, then the same 32 signed payload bytes). This
is a value-exact byte-layout change implemented by
`quant.repack_q8_0_for_gpu_into` and `shaders/lib/quant_decode.bento`
(`Q8_0_BLOCK_BYTES = 36`). Q4_K requires no device repack: the 144-byte block
layout is already word-aligned and is read directly by
`quant_decode::dot_q4_k_32`.

## CPU/Vulkan dtype matrix

`CPU` is the LoRA loader's exact F32 decoder in `src/model/lora.odin`.
`Vulkan now` is the current LoRA support in `src/vk/lora_delta.odin`,
`src/model/lora_vk.odin`, `src/model/lfm3_vk.odin`, and
`src/model/qwen4_vk_lora.odin`. `Vulkan target` is the contract after adding
Q4_K and Q8_0 adapter operands; every other non-F32/F16/BF16 dtype remains
CPU-only and must keep failing explicitly before any device buffer is
allocated.

| `tensor.DType` | Host block/elements | CPU | Vulkan now | Vulkan target |
| --- | --- | --- | --- | --- |
| F32 | 1 / 4 B | Yes | Yes | Yes |
| F16 | 1 / 2 B | Yes | Yes | Yes |
| BF16 | 1 / 2 B | Yes | Yes | Yes |
| Q4_K | 256 / 144 B | Yes | No | **Yes** (copy as stored) |
| Q8_0 | 32 / 34 B | Yes | No | **Yes** (repack 34 -> 36 B) |
| Q4_0 | 32 / 18 B | Yes | No | No (CPU-only) |
| Q4_1 | 32 / 20 B | Yes | No | No |
| Q5_0 | 32 / 22 B | Yes | No | No |
| Q5_1 | 32 / 24 B | Yes | No | No |
| Q8_1 | 32 / 36 B | Yes | No | No |
| Q2_K | 256 / 84 B | Yes | No | No |
| Q3_K | 256 / 110 B | Yes | No | No |
| Q5_K | 256 / 176 B | Yes | No | No |
| Q6_K | 256 / 210 B | Yes | No | No |
| Q8_K | 256 / 292 B | Yes | No | No |
| IQ4_XS | 256 / 136 B | Yes | No | No |
| IQ4_NL | 32 / 18 B | Yes | No | No |
| IQ2_XXS | 256 / 66 B | Yes | No | No |
| IQ2_XS | 256 / 74 B | Yes | No | No |
| IQ2_S | 256 / 82 B | Yes | No | No |
| IQ3_XXS | 256 / 98 B | Yes | No | No |
| IQ3_S | 256 / 110 B | Yes | No | No |
| IQ1_S | 256 / 50 B | Yes | No | No |
| IQ1_M | 256 / 56 B | Yes | No | No |
| TQ1_0 | 256 / 54 B | Yes | No | No |
| TQ2_0 | 256 / 66 B | Yes | No | No |
| MXFP4 | 32 / 17 B | Yes | No | No |
| NVFP4 | 64 / 36 B | Yes | No | No |
| Q1_0 | 128 / 18 B | Yes | No | No |
| Q2_0 | 64 / 18 B | Yes | No | No |
| F8_E4M3 | 1 / 1 B | Yes | No | No |
| I32 | 1 / 4 B | No | No | No |
| U32 | 1 / 4 B | No | No | No |

GGUF's `I8`, `I16`, `I64`, and `F64` tensor types are not represented in
`tensor.DType` and are rejected by `dtype_from_ggml`; they are not adapter
operand candidates. `I32` and `U32` have no exact dense F32 LoRA decoder.

## Device layout and stage sizes

The adapter runtime must keep host and device byte counts separate:

```text
host_row_bytes(W)   = (W / block_elements) * gguf_block_bytes
device_row_bytes(W) = (W / block_elements) * device_block_bytes

Q4_K: block_elements = 256, gguf_block_bytes = 144, device_block_bytes = 144
Q8_0: block_elements = 32,  gguf_block_bytes = 34,  device_block_bytes = 36
```

The formulas below use the observed Muse Ember row widths. For A, the
whole-operand column assumes `rank = 32`; for B, the row width is `rank = 32`
and the whole operand depends on `rows`:

| Operand | GGUF bytes/row | Vulkan bytes/row | Whole-operand device bytes at rank 32 |
| --- | ---: | ---: | ---: |
| Q4_K A, cols 2048 | 1152 | 1152 | 36,864 |
| Q4_K A, cols 7680 | 4320 | 4320 | 138,240 |
| Q4_K A, cols 4096 | 2304 | 2304 | 73,728 |
| Q8_0 A, cols 2048 | 2176 | 2304 | 73,728 |
| Q8_0 A, cols 7680 | 8160 | 8640 | 276,480 |
| Q8_0 A, cols 4096 | 4352 | 4608 | 147,456 |
| Q8_0 B, rank 32 | 34 | 36 | rows * 36 |
| F16 B, rank 32 | 64 | 64 | rows * 64 |

For a pair, A starts at a 16-byte-aligned offset and occupies
`rank * device_row_bytes(A, cols)` bytes; B starts at the next 16-byte-aligned
offset and occupies `rows * device_row_bytes(B, rank)` bytes. The push
constants pass `a_stride` and `b_stride` as device row bytes, while `cols` and
`rank` remain logical element counts. Source, destination, and rank scratch
remain F32 with 4-byte aligned offsets and strides.

Two implementation details follow from these formulas:

- Q8_0 can be uploaded only by repacking whole 34-byte blocks to 36-byte
  blocks; element-sized chunking or copying raw bytes directly is wrong.
- Q4_K raw bytes can be copied directly, but the row stride is
  `(W / 256) * 144`, not `W * 4` or `W * 2`.

## Current gaps and required changes

The current loader accepts Muse Ember Q4_K/F16 and Q8_0 adapters on the CPU.
Both Vulkan adapters currently reject them at runtime setup because
`lora_operand_format` and `lfm3_vk_lora_format` accept only F32, F16, and
BF16. With `--device vk` or `--device auto`, startup fails in
`session_upload_lora`; it does not silently migrate the adapter to the CPU.

### 1. Shared Vulkan format and operand helpers

`src/vk/lora_delta.odin`:

- Extend `LoRA_Delta_Format` with `Q4_K` and `Q8_0` and update
  `LORA_DELTA_FORMAT_COUNT`.
- Extend `lora_delta_format_name` with `q4_k` and `q8_0` so shader names are
  `lora_delta_{a,b,b_indexed}_{q4_k,q8_0}.spv` and
  `lfm3_{lora,gate_up_lora,in_proj_conv_lora}_*_{q4_k,q8_0}.spv`.
- Introduce a block-layout descriptor
  `{block_elements, host_block_bytes, device_block_bytes}` (returned by a
  format-layout helper, replacing the element-only `lora_delta_format_bytes`
  for size decisions) for F32, F16, BF16, Q4_K, and Q8_0. Have
  `lora_delta_operand_host_bytes` and `lora_delta_operand_device_bytes`
  validate `elements > 0`, `elements % block_elements == 0`, and overflow, and
  return exact host and device byte counts separately. The row helper must
  also reject `row_elements % block_elements != 0`, so an invalid rank-32
  Q4_K row fails before any device buffer is allocated.
- Make `lora_delta_operand_valid` validate raw bytes against the host block
  size for quantized operands and require stored raw bytes (reject a
  quantized operand that only has decoded F32 values, so the engine never
  requantizes an adapter).
- Make `lora_delta_prepare_operand` copy Q4_K bytes unchanged, repack Q8_0
  blocks with `quant.repack_q8_0_for_gpu_into`, and retain the existing
  encode-to-F32/F16/BF16 path for adapters without raw bytes.
- Make `lora_delta_upload_operand` chunk Q4_K by 144-byte blocks and Q8_0 by
  whole 34-byte blocks through staging, calling the repacker for Q8_0 and
  copying Q4_K unchanged. Do not use scalar `elem_bytes` for these formats.
- Keep `LoRA_Delta_Params` unchanged; `a_stride` and `b_stride` are already
  byte strides, so they become the device row bytes from the layout helpers.

### 2. Model runtimes

`src/model/lora_vk.odin`:

- Add `.Q4_K` and `.Q8_0` to `lora_operand_format`; delegate the LFM3 mapping
  in `lfm3_vk_lora_format` to this one function instead of maintaining a
  second list.
- Keep `lora_delta_operand_valid` as the raw-byte gate;
  `lora_operand_row_bytes` already feeds `a_stride`, `b_stride`, `a_bytes`,
  `b_bytes`, buffer sizing, and pair offsets from the shared device-byte
  helper.

`src/model/lfm3_vk.odin`:

- Change every LoRA pipeline array and counted loop from `[3]` / `0..<3` to
  `vk.LORA_DELTA_FORMAT_COUNT` (`LFM3_Vk_Pipelines`,
  `lfm3_vk_lora_ensure_pipelines`, `lfm3_vk_set_lora`, and the fused helper
  signatures).
- In `lfm3_vk_lora_validate_pair`, compare raw A/B bytes against host row
  bytes, not device row bytes; keep the device row bytes for the range and
  stride checks.
- `lfm3_vk_set_lora` must allocate and upload using device bytes
  (`rank * a_stride`, `rows * b_stride`). Its current `lfm3_vk_lora_bytes`
  helper is correct for total elements only after the block layout helper is
  updated, but the row-wise form is clearer and avoids mixing raw and device
  sizes.
- The existing 4-byte alignment checks in `lfm3_vk_lora_prepare_fused_b`
  remain satisfied for Q8_0 (36-byte blocks and rows) and Q4_K (144-byte
  blocks and rows), so the fused gate/up and in-projection paths can use the
  same format extension without changing their dispatch geometry.

`src/model/qwen4_vk_lora.odin`:

- Once the shared helpers are block-aware, dense validation uses
  `lora_operand_row_bytes` for device rows and `lora_delta_operand_valid` for
  raw bytes. The routed-expert validators and builders already compute host
  rows for raw-byte checks; keep device rows for every `a_offset`/`b_offset`,
  buffer size, and span calculation.
- Replace the element-byte multiplication in
  `qwen4_vk_lora_apply_entry_rows` (`format_bytes * rank`) with
  `lora_operand_row_bytes(format, row_elements)` times the row count.
- Keep the per-expert immutable buffer packing (A followed by 16-byte aligned
  B) unchanged; its byte sizes must use the new device row bytes.

`src/model/qwen4_mtp_vk_lora.odin`:

- Replace the element-byte span calculation in
  `qwen4_mtp_vk_lora_entry_preflight` (`rank * cols * format_bytes` and
  `rows * rank * format_bytes`) with row-count times
  `lora_operand_row_bytes(format, row_elements)`.

### 3. Shader variants and dispatch

- `scripts/lib/shaders/lora.sh`: add `Q4_K` and `Q8_0` to the format loops
  for `lfm3_lora`, `lfm3_gate_up_lora`, `lfm3_in_proj_conv_lora`, and
  `lora_delta`. `scripts/lib/shaders/quant.sh` already maps Q4_K to
  `Q4K_BLOCK_BYTES` (144) and Q8_0 to `Q8_0_BLOCK_BYTES` (36).
- `shaders/kernels/lora_delta.bento`:
  - For A, decode each row's Q4_K superblocks (144 bytes, 256 values) or
    Q8_0 blocks (36 bytes, 32 values) and reduce against the F32 source row.
  - For B, do the same for `rows` rows, with `rank / block_elements` blocks
    per row, and keep indexed B using the same block path with a gathered row
    base.
  - Reuse `quant_decode::dot_q4_k_32` / `decode_q4_word` and
    `quant_decode::dot_q8_0_32` / `load_q8_0_header`; do not duplicate the
    official decoder formulas in the LoRA kernel.
  - Keep the F32/F16/BF16 paths byte-for-byte equivalent; use
    `a_stride`/`b_stride` as device byte strides and block-count loops, not
    `cols`/`rank`-scaled element loops.
- `shaders/lib/lora_ops.bento`:
  - Extend `load_b`/`b_dot` (and any shared A loader) with block-aware
    Q4_K/Q8_0 paths. For Q8_0, a rank-32 B row is one block: all 16 lanes in
    a reduction group must partition the 32 payload bytes rather than each
    lane computing the whole block, otherwise `reduce_16` over-counts the
    dot.
  - For Q4_K, decode the 8 sub-blocks with the official scale/min pair
    formula and distribute the 256 values across the workgroup.
- `shaders/kernels/lfm3_lora.bento`:
  - Add quantized branches to `dot_a_row` (including its coalesced 4-value
    path) and to the B and multi-token B loops. Keep the existing F32/F16/BF16
    code unchanged.
  - `lfm3_gate_up_lora.bento` and `lfm3_in_proj_conv_lora.bento` both call
    `lora_ops::b_dot`; once that helper supports Q4_K/Q8_0 they need only the
    generated variants and the widened pipeline arrays.
- `src/vk/lora_delta_test.odin`, `src/model/lora_vk_test.odin`, and the
  LFM3/Qwen4 GPU tests: widen the format tables beyond three entries and add
  Q4_K/F16, Q8_0/Q8_0, indexed B, routed-expert, and mixed A/B parity cases.
  Add an explicit upload test checking Q8_0 raw 34-byte rows become 36-byte
  device blocks and Q4_K rows remain 144 bytes per superblock.

No shader optimization or model integration should be changed as part of
validating this contract; the changes above are limited to operand formats,
upload byte layouts, dispatch selection, and their contract tests.
