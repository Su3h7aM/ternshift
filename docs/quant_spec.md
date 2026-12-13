# Quantized tensor reference

Each matrix row contains whole blocks of its stored type. For a row of `n` elements, `ggml_row_size = n / block_size * type_size`. `ggml_half` is IEEE binary16. The last column describes the CPU dot product's temporary activations. Vulkan reads the same stored weights with F32 activations.

| Type | Elements/block | Bytes/block | Bits/element | CPU dot activations |
|---|---:|---:|---:|---|
| F32 | 1 | 4 | 32 | F32 |
| F16 | 1 | 2 | 16 | F32 |
| BF16 | 1 | 2 | 16 | F32 |
| F8_E4M3 | 1 | 1 | 8 | F32 |
| Q1_0 | 128 | 18 | 1.125 | F32 |
| Q2_0 | 64 | 18 | 2.25 | F32 |
| Q4_0 | 32 | 18 | 4.5 | Q8_0 |
| Q4_1 | 32 | 20 | 5 | Q8_0 |
| Q5_0 | 32 | 22 | 5.5 | Q8_0 |
| Q5_1 | 32 | 24 | 6 | Q8_0 |
| Q8_0 | 32 | 34 | 8.5 | Q8_0 |
| Q8_1 | 32 | 36 | 9 | Q8_0 |
| Q2_K | 256 | 84 | 2.625 | Q8_K |
| Q3_K | 256 | 110 | 3.4375 | Q8_K |
| Q4_K | 256 | 144 | 4.5 | Q8_K |
| Q5_K | 256 | 176 | 5.5 | Q8_K |
| Q6_K | 256 | 210 | 6.5625 | Q8_K |
| Q8_K | 256 | 292 | 9.125 | F32 |
| IQ1_S | 256 | 50 | 1.5625 | Q8_K |
| IQ1_M | 256 | 56 | 1.75 | Q8_K |
| IQ2_XXS | 256 | 66 | 2.0625 | Q8_K |
| IQ2_XS | 256 | 74 | 2.3125 | Q8_K |
| IQ2_S | 256 | 82 | 2.5625 | Q8_K |
| IQ3_XXS | 256 | 98 | 3.0625 | Q8_K |
| IQ3_S | 256 | 110 | 3.4375 | Q8_K |
| IQ4_NL | 32 | 18 | 4.5 | Q8_0 |
| IQ4_XS | 256 | 136 | 4.25 | Q8_K |
| TQ1_0 | 256 | 54 | 1.6875 | F32 |
| TQ2_0 | 256 | 66 | 2.0625 | F32 |
| MXFP4 | 32 | 17 | 4.25 | F32 |
| NVFP4 | 64 | 36 | 4.5 | F32 |

## Block layouts and dequantization

### F32, F16, BF16

Each value is stored directly at its respective 32-, 16-, or 16-bit precision. Dot products widen operands to float for multiplication/accumulation; the generic scalar F32 implementation accumulates in double precision. F16 and BF16 reference paths use pairwise FMA with widened values.

### Q8_0

```text
block_q8_0: fp16 d @0, int8 qs[32] @2                 // 34 bytes
d = fp16(amax / 127)
qs[j] = round(x[j] / d)
x̂[j] = d * qs[j]
```

The Q8_0 × Q8_0 dot is `d_x*d_y * Σ(qs_x[j]*qs_y[j])`.

### Q4_K

```text
block_q4_K: fp16 d @0, fp16 dmin @2,
            uint8 scales[12] @4, uint8 qs[128] @16  // 144 bytes
```
Eight sub-block scale/min pairs cover 32 values each. Each 4-bit value is stored low nibble first, then high nibble. The 6-bit scale/min unpack for index `j` is:

```text
if j < 4: d_scale = scales[j] & 63; d_min = scales[j+4] & 63
else:     d_scale = (scales[j+4] & 15) | ((scales[j-4] >> 6) << 4)
          d_min   = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
```

For each sub-block, `x̂ = d * d_scale * q - dmin * d_min`, with `q ∈ [0,15]`. Quantizer writes scale/min values as 6-bit values and stores global `d=fp16(max_scale/63)`, `dmin=fp16(max_min/63)`.

For Q4_K × Q8_K, the dot is the weighted sum of each 32-element integer dot, scaled by `d_x*d_y*d_scale`, less the minimum correction `dmin_x*d_y * Σ(y.bsums[j]*d_min[j/2])`. `bsums` are sums of each Q8_K 16-value group.

### Q5_K

```text
block_q5_K: fp16 d @0, fp16 dmin @2,
            uint8 scales[12] @4, uint8 qh[32] @16,
            uint8 qs[128] @48                       // 176 bytes
```

The low four bits are packed like Q4_K. The fifth bit comes from `qh`: each sub-block uses one bit of each byte, with masks `1,2,4,…,128` across the eight 32-value sub-blocks. Reconstructed `q` is low nibble plus 16 when that high bit is set. Dequantization is `x̂=d*d_scale*q-dmin*d_min`. Q5_K × Q8_K uses the Q4_K dot formula with 5-bit `q` values.

### Q6_K

```text
block_q6_K: uint8 ql[128] @0, uint8 qh[64] @128,
            int8 scales[16] @192, fp16 d @208     // 210 bytes
```

For each 128-value half, combine four 2-bit high fields with low nibbles and subtract 32. The four reconstructed lanes per `l` are:

```text
q1 = ((ql[l]    & 15) | (((qh[l] >> 0) & 3) << 4)) - 32
q2 = ((ql[l+32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32
q3 = ((ql[l] >> 4)     | (((qh[l] >> 4) & 3) << 4)) - 32
q4 = ((ql[l+32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32
```

Apply corresponding signed scale: `x̂=d*scales[group]*q`; groups cover 16 values. Q6_K × Q8_K is `d_x*d_y * Σ(group_scale * Σ(q6*q8))`, with no min correction.

### Q8_K

```text
block_q8_K: float32 d @0, int8 qs[256] @4,
            int16 bsums[16] @260                     // 292 bytes
```

`x̂=d*qs`. Each `bsums` entry sums 16 quantized values. Reference quantization uses signed `iscale=-127/max_signed`; `qs=min(127,round(iscale*x))`, and `d=1/iscale`.

### IQ4_NL

18 bytes for 32 values: fp16 block scale followed by 16 bytes containing two 4-bit lookup indices per byte. Each index maps through:

```text
kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
```

Dequantization is `x̂ = d * kvalues_iq4nl[index]`. The dot-product activation block is Q8_0; pairwise products use the lookup value and signed Q8_0 value, with both block scales applied.

### IQ4_XS

136 bytes for 256 values. Layout is fp16 global scale `d`, packed 6-bit high fields for eight sub-block scales, four bytes of packed low scale nibbles (two scales per byte), then 128 bytes of packed 4-bit lookup indices. Eight 32-value sub-blocks use the IQ4_NL lookup. Each signed sub-block scale is reconstructed from its low nibble and packed high bits, then multiplied by the global scale. The dot-product activation block is Q8_K; accumulate lookup-index × Q8_K integer products per sub-block and apply global and sub-block scales.

## Generic dot reference

For float types, the dot is `Σ(x_i*y_i)` after widening as above. For Q8_0 pairs, use the block-scaled integer dot. Q4_K/Q5_K use Q8_K activations and include the per-sub-block minimum correction; Q6_K uses Q8_K without a minimum term. IQ4_NL pairs with Q8_0; IQ4_XS pairs with Q8_K. Matrix multiplication applies the operation's outer scaling after the row dot product.

## Notes on exactness

The byte offsets and reference formulas describe GGML's serialized blocks and scalar/reference computation. SIMD kernels may reorder accumulation while preserving the same quantized representation; floating-point results can therefore differ by rounding. Quantizer search routines are implementation-specific; the decoding equations above define the stored representation.
