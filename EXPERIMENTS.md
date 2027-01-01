# Experiments with no gain

Optimizations that we measured and did not keep. Search this file for the kernel, file or technique before you start: `grep -i -A4 'gemm' EXPERIMENTS.md`. Do not read all of it.

An entry is not a prohibition. Try again when `Retry if` is true or when your idea is different, and say what is different.

Rules: one entry for each idea, at most four lines, with the newest first in its area. Update an entry when you try the idea again; do not add a second one. Delete it when the idea becomes a gain or its code is gone. Results are for an RX 580 (RADV) unless the entry says otherwise. A gain goes in the commit message, not here. Put all the entries of one thread in one commit, at its end.

## FITQ 2.0 CPU kernels

### Shared window constants for V4 groups (`fitq_avx2_amd64.odin`)
- 2026-12, microbenchmark, Ryzen 7 5700X, 1024x2048 `fq2p5` gate_up: about 225 us/call for both the old and the shared-constant form; the disassembly kept the same 16 `vpermd` instructions and spills.
- Why: not traced. The compiler already reused the constant window indices for groups with the same bit offset.

### Explicit scalar `fq5` fine extraction (`fitq_avx2_amd64.odin`)
- 2026-12, microbenchmark, Ryzen 7 5700X, 1024x2048 `fq5` gate_up: 250.9 us/call against 251.4 us/call with `fitq_avx_fine`.
- Why: the compiler already inlined the helper and folded the constant cases. Reverted.

## FITQ 2.0 kernels

### 1024-lane small dispatches for FITQ GEMV, PLE and norm (`shaders/kernels`)
- 2027-01, RX 580: synthetic traces 2 to 2.7 times faster (512x2048 `fq6` 34.8 to 17.5 us), but no gain on Qwen4 FITQ2 2.75bpw; 2048x2048 `fq6` got slower. Not merged.
- Why: not traced on the model; many small dispatches already overlap other work. Retry if a model trace shows that these dispatches limit the step.

### FITQ small-M: LDS tree reduction for the 16-row output (`fitq_gemm.bento`)
- 2027-01, RX 580, `fitq_bench`, 512x2048 `fq5` M=5/8: a tree reduction in LDS kept 152 VGPRs and 1 subgroup/SIMD and gave no clear gain against the serial sum; reverted.
- Why: all splits write the same scratch size, and the reduction is not the critical path. Retry if a trace shows that the serial sum dominates a small-row kernel.

### FITQ small-M: runtime-bounded activation staging (`fitq_gemm.bento`)
- 2027-01, RX 580, `fitq_bench`: restricting the staged activation loop to the runtime tile count lowered VGPRs from 152/112 to 108/92, but increased the staging loop cost and regressed wall time for M=5..16; reverted.
- Why: the extra branch and loop in the staging pass cost more than the occupancy gain. Retry if the compiler removes the loop overhead or a kernel is occupancy-limited at the same count.

### LDS-staged activations in FITQ small-M pair path (`fitq_gemm.bento`)
- 2027-01, RX 580, `fitq_bench`, 4096x4096: staging token activations in workgroup memory as the `MAX_TOKENS > 4` path does regressed `fq5` M=2/3/4 by +13.5/+6.4/+0.6%, `fq5p5` by +12.3/+6.1/+1.6% and `fq6` by +15.9/+9.7/+4.1%.
- Why: barriers and LDS latency exceeded the repeat activation reads at M<=4. Retry if the latency is hidden behind weight decode.

### FP32 dots for `fq3p5` and `fq4` in the FITQ small-M pair path (`fitq_gemm.bento`)
- 2027-01, RX 580, `fitq_bench`, 4096x4096: adding `fq3p5` and `fq4` to the hoisted FP32-dot path regressed `fq3p5` M=2/3/4 by +10.2/+3.8/+0.4% and `fq4` by +11.4/+7.0/+3.0%.
- Why: not traced. The register pressure and extra work rose. Keep these codes on the integer pair dot. Retry if a layout lowers VGPRs or cuts unpack work.

### Pre-unrotate the HC mixer block output as a separate dispatch (`fitq_dense_unrotate_rows`)
- 2027-01, RX 580, `fitq_bench --hc`: unrotating `block_output` once before the down pass added down M=1/2/3/4/5 time by +11.3/+5.4/+3.5/+0.1/-1.0% and total M=1/2/3 time by +4.9/+3.3/+1.4%.
- Why: the extra dispatch and barrier cost more than the per-stream unrotation saved at small M. Retry if the unrotation fuses into an existing dispatch.

### 32 rows per workgroup for the HC down pass (`fitq_hc_down.bento`)
- 2027-01, RX 580, `fitq_bench --hc`: `ROWS=32` (`reduce_scatter_32`, grid `low_rank/32+1`) changed down time by +10.7/+1.5/-2.0/-4.0/-6.5% and total by +4.5/+1.5% for M=1,2 and was faster for M=3..5; the half variant with two `reduce_scatter_16` gave the same split.
- Why: 128 VGPRs and 2 subgroups/SIMD hurt M=1 and M=2. Retry only as an M>=4 kernel.

### Unroll token accumulators in the HC up pass (`fitq_hc_up.bento`)
- 2027-01, RX 580, `fitq_bench --hc`: one accumulator for all tokens (`TOKENS`-wide arrays disabled) used 256 VGPRs and 1 subgroup/SIMD and regressed M=3/4/5 by +27/+46/+124%; unrolling the `k`/`c` loops (`u4`, `u5`) used 212/244 VGPRs and also regressed.
- Why: all token accumulators live together overflow the VGPR budget on Polaris 10. Retry if VGPRs stay at or below 85.

### Other HC registers and unpack forms (`fitq_hc_up.bento`, `fitq_hc_down.bento`)
- 2027-01, RX 580, `fitq_bench --hc`: a single float convert in the HC up pass (`u3_nomem`) gave no gain; unpacking the weight word before the token loop (`u6`) gave ±0.7% (the compiler already hoisted it).
- A full micro variant of the down pass (hoisted column, norm, block signs and gate scale, and combined norm*signs) was slower than the active-mask and centre forms, by +4.1/+2.2/+1.7% at M=2/3/4.
- Why: not traced for `u3_nomem`; the down micro variant adds register pressure. Retry if a trace shows those instructions on the critical path.

### Unroll eight centre terms in FITQ small-M (`fitq_gemm.bento`)
- 2027-01, RX 580, `fitq_bench`, 4096x4096: `fq5` M=3 went from 26.29 to 25.89 us/token, but `fq6` M=4 went from 23.65 to 24.45. At 2048x512, `fq5` M=3 stayed at 1.79.
- Why: the loop still has one sum, and `fq5` went from 546 to 564 VALU instructions. Retry if the trace shows a wait for the centre terms.

### Unroll the FITQ GEMV reductions or add a block-128 loop
- 2026-12, RX 580, Qwen4 2.75 bpw shapes, one token: unroll the LDS sum and eight centre terms at a time, 8.00–8.03 to 7.93–7.94 ms. Sum the centre in the `fq4p5` dot loop, 2.04 to 2.04 ms.
- With `fq5` FP32 dots, a separate block-128 loop cuts the head from 1.66 to 1.51 ms but all `fq5` calls only from 2.89 to 2.79–2.87 ms. The shader grows from 409 to 662 instructions.

### Pack A8 in 64 lanes without LDS (`fitq_rotate_quantize_a8`, `fitq_swiglu_a8`)
- 2026-12, `fitq_bench --moe`, mixed, one row: rotation 2.08–2.24 to 2.24 us, SwiGLU 2.24–2.40 to 2.24–2.40 us.
- Two XOR shuffles packed the bytes. The extra reduction steps and packing gave no clear gain. Retry if the GPU can pack four bytes in one step.

### Workgroup geometry and column splits for the MoE layer (`fitq_moe.odin`, batch GEMV)
- 2026-12, serial layer, RX 580, M=1 mixed gate_up {fq2, 4x fq2p5, 3x fq3}, down {2x fq2, 3x fq2p5, 3x fq3}, shared fq5: 97.1 us with grouped 256/256/256/512-lane batch workgroups, `gate_splits=2`, `down_splits=1`, slowest code first; Q3_K 130.1 us.
- fq2p5 128-lane two-tile 104.6 us (gate 67.4 against 58.7 us); fq5 256-lane 105.0 us; fq2 128-lane 97.8 us; four gate splits 98.1 us; two down splits 105.3 us; one batch dispatch for each expert 100 to 104 us.
- Why: grouped code dispatches already fill the phase wave; smaller workgroups add reduction and wave overhead, and a down split halves k while it doubles partial-sum traffic. Retry if: a code group has fewer workgroups than CUs, or the GPU has more CU capacity per wave.

### FITQ 2.0 prefill: transposed LDS layout (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, 4096x4096 M=67: `fq2p5` 14.0 to 14.6 us/tok and `fq3` 11.4 to 13.4 us/tok; reverted.
- Why: RADV still emitted `ds_read_b64` instead of `ds_read_b128`, and the new layout added address math and bank conflicts.
- Retry if: RADV emits `ds_read_b128`, or a new layout removes bank conflicts.

### FITQ 2.0 small16: two 8-token workgroups for each row tile (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, M=16, 4096x4096: `fq2p5` 13.4 to 14.6 us/tok and `fq3` 12.5 to 14.7 us/tok; reverted.
- Why: two waves run for each row tile and each wave decodes the same weights.
- Retry if: a row tile has sufficient workgroups, or token tiles share the weight decode.

### FITQ 2.0 small16: unconditional token loop in the staged path (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, M=16, 4096x4096: removing `if col < local_tokens` raised VGPRs from 84 to 128, lowered occupancy to 2 subgroups/SIMD, and regressed.
- Why: the token loop holds all 16 token values in registers.
- Retry if: VGPRs stay below 85, or the device has more VGPRs per SIMD.

### FITQ 2.0 small8: use the pair path for all codes (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, 4096x4096 M=8: routing non-pair `fq3` to `small_pair` changed the median from 15.25 to 15.75 us/tok; kept `small_single`.
- Why: `small_pair` uses 32 row pairs and 8 K splits, which does not help codes that decode one row at a time.
- Retry if: the layer-2 libraries have pair decoders for the non-pair codes.

### FITQ 2.0 prefill: block-128 specialization (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, 4096x4096 M=67: `batch_count = tiles_per_block >> 1` and `[[assume(block_size == 128)]]` gave no gain and stayed within noise; reverted.
- Why: the block loop overhead is small relative to tile decode and FMA work.
- Retry if: measurements show loop overhead in a larger shape or a smaller block size.

### FITQ 2.0 small16: 8-split pair path for `fq3` (`fitq_gemm.bento`)
- 2026-12, microbenchmark, RX 580, M=16, 4096x4096: `fq3` 12.4 to 17.9 us/tok; reverted.
- Why: the pair path uses more VGPRs and reads staged activations for both rows, which lowers occupancy.
- Retry if: a pair path for `fq3` keeps occupancy at 3 subgroups/SIMD or does not repeat activation reads.

### `plain8` GEMM: 256-column activation stage (`fitq_gemm_plain8.bento`)
- 2026-12, microbenchmark, RX 580, 128 rows, 256x8192 / 8192x256 / 2048x4096: 207 / 205 / 945 us, against 187 / 224 / 837 us with 128 columns.
- Why: not traced. Workgroup memory doubles to 16 KiB, and the two hyper-connection shapes cancel out.
- Retry if: most of the work moves to matrices with k = 256.

### `plain8` GEMM: `f32x4` LDS tile and `4x4` per-group tile (`fitq_gemm_plain8.bento`)
- 2027-01, microbenchmark, RX 580, `fitq_bench --gemm`: storing `tile_x` as `f32x4` kept identical RADV/ACO stats (84 VGPRs, 3 subgroups/SIMD, 351 VALU, 488 instructions) and no clear gain (2048x4096 rows=128: 947.6 us; 8192x256 rows=128: 318.2 us). A `4x4` per-group tile dropped VGPRs to 64 (4 subgroups/SIMD, 4 KiB LDS) and sped up rows=1..4 (`2048x4096` rows=1 80.1 -> 38.1 us, rows=4 91.7 -> 43.4 us), but regressed prefill (`2048x4096` rows=128 980.7 -> 1846.3 us; `8192x256` rows=128 253.4 -> 295.3 us).
- Why: the `4x4` tile halves tokens per workgroup, doubling VRAM weight reads on `2048x4096` (8.39 MiB overflows the 2 MiB L2). Retry `4x4` only as a small-M (`tokens <= 4`) variant.

### FITQ 2.0 prefill: XOR-swizzled row-major 16 KiB LDS layout (`fitq_gemm.bento`)
- 2027-01, microbenchmark, RX 580, `fitq_gemm_fq2p5` `main`: replacing `ROW_SLOTS = 17` with `ROW_SLOTS = 16` plus `kstep ^ group` XOR swizzle reached 16384 bytes LDS and 4 subgroups/SIMD, and cut `fq3` `rows=128` (`1024x2048` 353.4 -> 282.3 us, `2048x512` 140.9 -> 110.7 us), but raised VALU from 1665 to 2084 (+419) and code size from 2682 to 3093 instructions.
- Why: dynamic `kstep ^ group` offsets prevented RADV from folding `ds_read_b64` offsets into immediates. Replaced by the k-major `[16][64]f32x2` layout (16384 bytes, 4 subgroups/SIMD, 1629 VALU, 2629 instructions).

### 8-bit row GEMV: A8 integer and FP32-unpacked forms (`fitq_gemv_row_i8.bento`)
- 2026-12, microbenchmark, RX 580: A16 5.51/8.38/2.29/37.03 us at 256x8192 / 8192x256 / 2048x512 / 2048x4096; A8 integer 7.39/11.01/4.05/38.21 us; A8 FP32-unpacked 7.72/11.15/4.26/38.56 us. A16 also removes the quantizer pass.
- Why: gfx803 has no `dp4a_s8`; integer `dot4_add_i8` uses quarter-rate multiply, and A8 FP32-unpacked adds the quantizer pass. Retry if: the target has accelerated `dp4a_s8` or activation traffic dominates weight traffic.

### FITQ 2.0 small16: word-outer loop and scale in the single-row path (`fitq_gemm.bento`)
- 2026-12, microbenchmark, M=8..16, 4096x4096 / 12288x2048: the word-outer loop regressed `fq3` by 10% and pair codes by 35-49%; folding the block scale into staged activations regressed the single-row path by 1-5%.
- Why: not traced. The word loop expands the tile body and serializes adds on each token accumulator.
- Retry if: the compiler keeps 4-word weight groups without unrolling the token loop, or the device has more VGPRs.

### FITQ 2.0 small16: unpack pair rows one at a time (`fitq_gemm.bento`)
- 2026-12, microbenchmark, M=16, 4096x4096 / 12288x2048: unpacking row 0 and row 1 in separate loops regressed pair codes by 1-5%.
- Why: the kernel still used 2 subgroups/SIMD (100 or more VGPRs) and loaded the staged activations twice.
- Retry if: a layout lowers VGPRs below 85, or the activations stay in registers across both rows.

### FITQ 2.0 multi-column prefill: packed-word dot (`fitq_gemm.bento`)
- 2026-12, microbenchmark, 4096x4096: the first packed-word prefill form was about 20% slower than the staged FP32 FMA form.
- Why: not traced. The packed form repeats byte extraction for each token column.
- Retry if: the target has accelerated `dp4a_s8` or cooperative matrix INT8.

### `fq2` and `fq1p75` GEMV: variable-shift funnels and u64 window packing (`fitq_gemv_fq2.bento`, `fitq_gemv_fq1p75.bento`)
- 2026-12, microbenchmark, 4096x4096 (baseline 256-lane 4-tile WG: `fq1p75` 30.29 us / 121.69 GB/s, `fq2` 34.77 us / 121.09 GB/s): constant-shift `fq1p75` funnels 31.99 us; arithmetic runtime-zero `fq1p75` 32.85 us; u64 window packing 33.02 us (`fq1p75`) and 36.65 us (`fq2`); runtime-zero `fq2` via `reserved` 36.65 us (+24 VALU). The winning `fq1p75` form passes `reserved` (0) as the shift offset.
- Why: RADV/ACO emits `v_lshlrev_b32` + `v_lshrrev_b32` + `v_or_b32` instead of `v_alignbit_b32` unless the shift count comes from a funnel with a uniform runtime zero; doing that for `fq1p75` removes a VGPR and cuts VALU, while `fq2` already folds constant shifts and the extra add/shift raises VALU. Both kernels are at the RX 580 ALU floor (32 VGPRs, 0 spills, 8 subgroups/SIMD).
- Retry if: ACO learns to fold constant-shift `(a << s) | (b >> (32-s))` to `v_alignbit_b32`, or the target supports `dp4a_s8`/cooperative matrix INT8.

### `fq5`/`fq5p5`/`fq6` GEMV: workgroup size and split layout (`fitq_gemv_fq*.bento`)
- 2026-12, microbenchmark, 4-tile 64-row workgroup, 4096x4096 / 12288x2048: 256 lanes `fq5` 64.6 / 112.9 us and `fq6` 101.0 / 173.9 us; 512 lanes `fq5` 55.7 / 89.3 us, `fq5p5` 60.8 / 98.3 us and `fq6` 107.2 / 177.9 us; 768 lanes `fq6` 72.1 / 116.3 us; 1024 lanes `fq5` 68.7 / 111.1 us, `fq5p5` 78.8 / 126.8 us and `fq6` 71.2 / 115.5 us. `fq6` with 512 lanes and 4 tile phases by 4 block phases 110.4 us.
- Why: not traced. Each geometry has 64 VGPRs, 4 subgroups/SIMD and the same loop body. Only the wave count and the 192-byte `fq6` tile stride differ.
- Retry if: the `fq6` 512-lane slowdown is traced to a cache or scheduler cause.

### `fq6` GEMV: drop the `wm` load, and unroll 2 blocks (`fitq_gemv_fq6.bento`)
- 2026-12, microbenchmark, 4096x4096: at 512 lanes, `wm = w0` (no `wm` load) 110.4 us against 107.2 us; at 1024 lanes, 2-block unroll 112.0 us against 111.9 us with 793 VALU.
- Why: `wm` is in the same 64-byte cache line as `w0` and `w1`, so its load adds no memory traffic. Unrolling uses more VGPRs and lowers occupancy.
- Retry if: the device has more VGPRs per SIMD.

### `fq5`/`fq5p5`/`fq6` GEMV: manual `mad24` dot (`fitq_decode.bento`)
- 2026-12, microbenchmark, 4096x4096: `fq5` with `unpack_i8x4_i32` and 24-bit `bitfield_extract`/`mad24` 81.7 us against 95.7 us FP32 at 256 lanes (before the 4-tile layout); the MoE layer with manual `mad24` 154.0 us against 97.1 us with `dot4_add_i8`. RADV/ACO emitted extra `v_bfe_i32` and quarter-rate multiplies.
- Why: Polaris 10 has no `dp4a_s8`; Shokado does not fold the byte extracts into `v_mad_i32_i24`. The packed biased i8 dot is kept in the MoE batch path (120.6 -> 105.3 us fq2p5-only) despite the missing `dp4a_s8`.
- Retry if: Shokado emits `v_mad_i32_i24` without extra 24-bit extracts, or the GPU has `dp4a_s8`.

### `fq1p5`..`fq0p5` GEMV: variable-shift funnel forms and byte-offset indexing (`fitq_decode.bento`)
- 2026-12, RX 580, `RADV_DEBUG=asm` probe: `(w0 << off) | (w1 >> (32 - off))` lowers to `v_lshlrev_b32` + `v_lshrrev_b32` + `v_or_b32` (3 ops), not `v_alignbit_b32`; the 64-bit form `(uint64(w0) << 32 | w1) >> (32 - off)` lowers to 4 ops (`v_lshlrev_b64` + 2 `v_or` + `v_lshrrev_b64`); indexing `streams[(base_bytes + j_bytes) >> 2]` keeps `v_and_b32 v, -4, v`, so it does not remove the address shift.
- Why: RADV/ACO on gfx803 does not combine variable-shift funnels into `v_alignbit_b32`, and the 64-bit shift costs the same as the branchless `window32` select.
- Retry if: ACO gains a variable-shift funnel combine, or Shokado adds a direct funnel-shift intrinsic.
### `fq2p5` GEMV: LDS staging, 16-bit u24 mul split, and 4 rows/lane (`fitq_gemv_fq2p5.bento`)
- 2026-12, microbenchmark, 4096x4096 (baseline v11 2 rows/lane + `std::fma`: 43.30 us, 121.46 GB/s, 48 VGPRs): coalesced LDS staging 47.14 us; 16-bit `u24` split of `K0`/`K1` 45.71 us (+63 VALU); 4 rows/lane 47.71 us (84 VGPRs); fused output rotation 500 us; split-K on 512x2048 3.39 vs 2.59 us. The MoE layer keeps integer `dot4_i8` because it lowers instructions (105.6 -> 101.4 us mixed, 120.6 -> 105.3 us fq2p5-only).
- Why: Polaris 10 has no `dp4a_s8` and executes `v_mul_lo_u32` at quarter rate; LDS adds barriers without helping, `u24` splitting costs more VALU, and `>= 84` VGPRs cuts wave occupancy.
- Retry if: a target GPU supports accelerated `dp4a_s8` or cooperative matrix INT8.

### `fq3` GEMV: LDS staging, 64-lane 1-tile WG, subgroup shuffle in predicated loop, and 4-tile unroll (`fitq_gemv_fq3.bento`)
- 2026-12, microbenchmark, 4096x4096 (baseline 256-lane 4-tile WG: 33.8 us, 186.7 GB/s, 32 VGPRs): 8-tile LDS staging 124 GB/s; 64-lane 1-tile WG 77.6 GB/s; 4-accumulator 4-tile unroll gave no gain; `simdgroup_shuffle` for `w_prev` was rejected by Shokado inside predicated control flow.
- Why: 64-lane 1-tile under-fills CUs; LDS staging adds barriers and strided loads; the 256-lane 4-tile kernel is already bandwidth-bound at 8 subgroups/SIMD with 0 spills.
- Retry if: a future shader uses uniform loop bounds for subgroup shuffles or targets a GPU with different wave/LDS balance.

## Qwen4 decode

### LDS bank padding in the Qwen4 HC pre-mix kernels (`matvec_core.bento`)
- 2026-12, MTP 3, prose, paired runs on RX 580: M=4 mean round 45.97 / 43.73 ms base against 46.57 / 43.93 ms padded. No gain.
- Why: the pre-mix is 7.2 ms of an M=4 round (49 GB/s), but the LDS reads are not limited by bank conflicts.
- Retry if: a trace shows that the pre-mix is LDS-bound, or another workgroup layout removes the conflicts.

### Batched catch-up KV after a partial accept (`qwen4_mtp_vk.odin`)
- 2026-12, MTP 3, prose: per-token draft phase 4.11 to 5.26 ms/round, batched 4.77 to 5.43 ms/round; batched rounds 47.06 to 51.95 ms against per-token 46.62 to 53.71 ms.
- Why: the draft phase hides the catch-up KV cost behind its small GPU work; the batch adds a copy and extra submissions.
- Retry if: the draft has many more accepted tokens, or catch-up KV moves off the draft critical path.

### Two experts for each lookahead layer (`qwen4_lookahead.odin`)
- 2026-12, MTP 3, prose: decode miss rate 17.7 to 14.0 per token; 3 pairs new 62.19 / 46.90 / 52.82 ms against base 49.74 / 48.30 / 50.13 ms. Four experts thrash the cache: decode hit rate 53.9%, prefill 29.4%.
- Why: the second expert adds uploads and does not remove the forced misses.
- Retry if: an expert upload is much cheaper, or the lookahead has much higher precision.

### Lookahead of the next layers' experts for the FITQ 2.0 expert arena
- 2026-12, RX 580, `serve --ctx 256000`, plain, prose and code, 2 pairs: FITQ2 2.75bpw 39.4 tok/s with the miss division below, and 39.4 with the lookahead added.
- Why: the promotions of the token before leave few experts to predict. Retry if: a trace shows more than two misses for each token that a prediction finds.

### Divide missed experts between the CPU and the GPU by measured time
- 2026-12, RX 580, `serve --ctx 256000`, plain, 2 pairs: FITQ2 2.75bpw 39.6 to 39.4 tok/s. All misses on the GPU (pp512 tg96): Q3_K_XXS 46.1 to 41.5, FITQ2 38.3 to 37.6.
- Why: the CPU completes the few misses while the GPU does the other work of the layer. Retry if: the CPU is slower, or many more experts are not in VRAM.

### Verify graph for FITQ 2.0 windows of 6 to 16 tokens
- 2026-12, RX 580, `serve --ctx 256000`, 2 pairs, together with the miss division: `--mtp auto` 46.3 to 46.0 tok/s, plain 42.7 to 41.9; Q3_K_XXS `--mtp auto` 48.3 to 48.4.
- Why: not traced; long drafts are probably rare in prose and code. Retry if: the text is very predictable, such as a file that the model repeats with small edits.

### Highest-recent-hit expert in the lookahead (`qwen4_lookahead.odin`)
- 2026-12, MTP 3, prose, quiet pairs: new 49.73 / 48.78 / 51.45 / 67.53 ms against base 48.54 / 46.98 / 47.36 / 64.37 ms.
- Why: not measured; the selection changed the chosen experts but not the round time.
- Retry if: a trace shows that the selection lowers the miss rate against the current one.

### MTP shortlist sizes 8192 and 49152 against 24576
- 2026-12, MTP 3, prose 96 tokens: 8192 gave 21 to 22/32 at position 1 and 17/32 at position 2 (24576: 23/30 and 18/29) and needed 31 to 32 rounds against 30; 49152 gave the same 24/30, 23/30, 18/29 and 30 rounds as 24576, with 2.06 against 1.42 ms/draft.
- Why: the shorter low-id base removes tokens that the draft still needs at positions 1 and 2; the longer base costs more head time without more accepted tokens.
- Retry if: a model has a different token-id distribution, or the head kernel is much faster.

### Fewer GPU experts for each MTP draft (`--mtp-active`)
- 2026-12, bench, fixed MTP 3: `--mtp-active 1` gave 35.85 tok/s, 2 gave 40.98, and the default 45.18; position 1 acceptance was 7/56, 15/49 and 15/46.
- Why: the CPU misses and the second submission cost more than the resident GPU experts.
- Retry if: a device has slow small GPU dispatches and fast CPU expert compute.

### Release experts that are not used, to free VRAM (`qwen4_vram.odin`)
- 2026-12, 3 runs for each fixed size, prose / code tok/s: 2600 experts 39.2 / 41.2, 2288 (-370 MiB) 38.0 / 40.4, 1859 36.8 / 39.1. RAM: the engine owns only 390 MiB; the kernel can take back the file pages.
- Why: each expert that leaves VRAM gives more CPU misses. A policy that adapts was not built.
- Retry if: a CPU miss costs less, or a user accepts 2% to 3% less speed for the memory.

### Predict the next layer with a Q8 copy of its router on the CPU (`--prefetch-router-q8`, removed)
- 2026-12, 1 run, prose / code: 35.2 / 35.1 tok/s, against 40.9 / 42.9 with the experts of the last token.
- Why: it kept the limit of one move for each token. Its prediction with the adaptive moves was not measured.
- Retry if: the misses that remain are experts that the last token did not use.

### Residency read with the logits, ranks of the MTP drafter in registers (`moe_route.bento`)
- 2026-12, microbenchmark, RX 580, one token: `moe_route_fused`, `_coded`, `_sigmoid_fused` and `_resident` all gave 2.56 us before and after.
- Why: not known. Four different shaders with one time, far below the 12 to 20 us of the engine traces, make these rows doubtful.
- Retry if: a trace of decode shows that `moe_route` waits for the residency read.

### Other forms of the fused HC pre-mix (`hc_premix_down.bento`, `hc_premix_up.bento`)
- 2026-12, trace, q8_0, down pass; the form in use needs 19.8 us. Three passes with the columns split across four waves 23.8 us; four streams in one wave 27 to 33 us; input row read by each wave 22.8 us. Merge shared by four waves in `up`: no gain.
- Why: each wave read the residual, norm and input again, and long unrolled code costs instruction fetch.
- Retry if: a model uses bf16 for most of these weights (four streams in one wave: 32 against 43 us).

### Word-outer Q8_0 loop in multi-row fused HC pre-mix (`matvec_core.bento`, `strip_shared_m`)
- 2026-12, microbenchmark, RX 580, q8_0, 4x2048=8192, low_rank=256: row-outer `load_q8_raw_strip` takes 24.48 us down and 29.44 us up at M=2 (34.24/38.08 at M=3); word-outer took 28.16/30.72 at M=2 (35.36/40.32 at M=3).
- Why: holding 4 rows of `bdot[M]`, scales, word bases and 4 unpacked words uses more registers and splits each row's 32-byte burst across loop iterations.
- Retry if: a GPU has more registers for each wave or a much slower LDS relative to global memory.

### Queue the next layer ahead, one layer, predicated (`qwen4_vk_decode_graph.odin`)
- 2026-12, estimate from a trace, not built: -0.7% to -3.6% with 46% of the layers free of expert misses, +3% with 99%.
- Why: the next submission is already queued in 97% of the layers with no miss, but the compute queue still needs 42 to 55 us between two submissions (12 us on the graphics queue, microbenchmark).
- Retry if: 95% or more of the layers have no miss, or that 55 us has a fix.

### Queue three layers ahead, predicated (`TERNSHIFT_QWEN4_DECODE_PREDICATED`)
- 37.7 to 28.7 tok/s. Why: each miss skips the queued layers and submits them again, about 1.2 ms.
- Retry if: a token has almost no miss.

### Record the next layer before the wait, with or without an early route event
- 2026-12, 3 pairs: early record 34.18 to 33.85 tok/s; with a GPU-set event and a host poll 33.85 to 33.38 tok/s.
- Why: the host record is only 4 to 7 us of a gap of 79 us (no miss) or 155 us (miss).
- Retry if: the host record becomes a large part of the gap.

### All GDN steps in one pass, one 512-lane workgroup for each value head
- 2026-12, microbenchmark, RX 580, old and fused: decode 37.0 and 55.2 us; FITQ decode with its rotations 44.9 and 56.8; windows of 2, 3, 5 tokens 45.7, 47.9, 54.7 and 67.6, 71.5, 77.3; prefill of 16, 64, 512 tokens 83, 211, 1386 and 119, 307, 2085.
- Why: the state step is 28.8 us of the decode time (4 MB, 16 to 21 us at 200 to 256 GB/s), the convolution 4.5 and the norm 4.2. The fused pass takes 46.5 us and the Q/K history 3.2 more. The same state layout (4 columns by 8 rows for each lane) in 128 lanes takes 33.8 us, so the layout and the workgroup both cost time; the cause was not traced.
- Retry if: a state step alone is faster than 28.8 us. To fuse only the other steps saves less than 0.3 ms for each token.

### One pipeline for each phase of `attn_qsa`, to remove its register spills
- 2026-12, 4 pairs, plain: pp512 37.5 to 35.9 tok/s, pp4096 29.0 to 28.6 (noise). KV partition 75.9 to 69.9 us, about 0.08 ms for each token.
- Why: 9 spilled SGPRs cost little. The spills of `gdn_verify` cost nothing: `--mtp 2` runs `gdn_prefill` and never dispatched it.
- Retry if: attention becomes a large part of the token, or a change needs a spill-free `gdn_verify`.

### Graphics queue family as the default (`--vk-queue graphics`)
- 2026-12, 3 pairs: Inkling2 21.0 to 22.5 tok/s (+7%), LFM3 equal, Qwen4 36.8 to 33.9 and `--mtp 2` 45.2 to 43.8 (noisy). The default stays compute.
- Why: the gap between two submissions falls from 42 to 12 us, but Qwen4 does not gain; the reason is not known.
- Retry if: the reason is found, or the default can depend on the model.

### K-split for the single-row F32 GEMV (`gemv_split_f32_r1`)
- 2026-12, microbenchmark, RX 580, 64x2048 and 256x2048 FP32 GEMV, M=1: the 256-thread K-split gave 6.24 and 18.40 us against 5.12 and 13.92 us with the 64-lane row kernel.
- Why: for M=1 the 64-lane row kernel already spreads one row over a full wave and has the 8-unit load unroll, so four waves per row add reduction and LDS traffic without hiding latency.

### Unroll the loads of `strip_multi_f32` (`matvec_core.bento`)
- 2026-12, microbenchmark, RX 580, 64x2048 and 256x2048 FP32 GEMV, M=2: unrolling two units before the first wait gave 10.88 and 24.0 us against 10.72 and 24.0 us; the driver pipeline hash did not change.
- Why: ACO already moves the loads of the next iteration ahead of the FMA chain; the loop is not latency-bound here.
- Retry if: the same unroll is measured on a device whose compiler does not reorder the loop.

### Fold a whole Q8_0 block in each step of the multi-column GEMV (`strip_fixed_q8_0`)
- 2026-12, benchmark, RX 580, 12288x2048, M=2 / 3 / 4: one step for each half (M=2) or quarter of a block, 145 / 138 / 165 us. All activations of the block first 160 / 174 / 220 us. Quarters in one step, with the bits of the old result, 216 / 353 / 435 us. Activations staged in LDS 180 / 213 / 278 us.
- Currently `gemv.bento` uses full 8-word blocks (`WORDS=8`) to avoid an intermittent NaN on RX 580. Probable cause: a core voltage too low for the card. One dispatch alone, with equal input, gave 470 wrong results in 1.76 million at 1366 MHz and 1090 mV, and none in 0.96 million at the factory 1150 mV; timings for `WORDS=8` are not measured again.
- Why: a block needs 144 to 252 registers, thus one wave runs on each SIMD. The first form, one word of all columns at a time (M=3 553 us), also read each cache line up to four times.
- Retry if: the device has more registers or a larger L1 cache, or `WORDS=2/4` gives no NaN at a stable core voltage.

## LFM3 decode

### Drop trailing barriers from `norm_residual` (`norm.bento`)
- 2026-12, RX 580, LFM3-1.7B QAD-Q4_0 decode trace (`tg64`): `norm_residual.spv` went 27.85 -> 28.24 ms (0.0091 -> 0.0092 ms/call, +1.4%, noise).
- Why: at 9.1 us per single-workgroup dispatch, `norm_residual` is dominated by inter-dispatch latency/barriers rather than its internal LDS barriers.
- Retry if: `norm_residual` is fused into the preceding GEMV or following projection.

## Inkling2 decode

### Prefetch raw words across all 4 rows for IQ2_S and IQ3_XXS in `matvec_core::strip`
- 2026-12, RX 580, Inkling-2-Mini IQ3_XXS decode trace (`tg64`): `gemv_expert_iq2_s_rows.spv` went 0.2049 -> 0.2441 ms/call (+19.1% slower, +36.0 ms); `gemv_expert_iq3_xxs_rows.spv` went 0.1846 -> 0.1826 ms/call (-1.1%, noise). Kept `IQ2_XS` (-7.1%) and `IQ2_XXS` (-5.5%).
- Why: `Iq2SRaw` holds 6 u32s per row (24 VGPRs for 4 rows) on top of 32 VGPRs for activations, lowering occupancy on Polaris10.
- Retry if: the device has more VGPRs per SIMD or `strip` loads fewer rows per lane.

### Record the next chain while the GPU runs the present one (`inkling2_vk_moe.odin`, `ink_vk_decode_layers`)
- 2026-12, with cached descriptor sets: secondary buffers for each visit, 8 runs, 21.50 to 21.45 tok/s; primary buffers, 3 runs, 22.23 to 21.67.
- Why: primary buffers raised the GPU wait in a trace from 3.8 to 8.9 ms for each token. Secondary buffers: not traced, and they had no Tracy GPU zones.
- Retry if: the position leaves the push constants and recorded visits are used again for the next token.

### Split promotable misses into a second stream wave plus GPU copy (`inkling2_vk_moe.odin`, `ink_vk_stage_routes`)
- 2026-12, DSpark verify: w4 went from 120.3 to 133.0 ms/step (w8 199.3 to 216.1 ms/step). w1 improved slightly (p50 62.2 to 60.8 ms).
- Why: staging promotable misses directly into `cache.buffer` runs one wave, while a second stream wave adds +14 compute submissions/step, +2.1 to +2.8 ms `gpu_wait`, and +5 to +8 ms `gpu_busy` for promotion copies.
- Retry if: misses can be staged into `cache.buffer` before the layer finishes routing, without a second wave.

### One row per workgroup or 4 columns in grouped expert GEMV (`gemv.bento`, `run_multi_expert`)
- 2026-12, DSpark verify, RX 580: `g4` dropped to 26 GB/s on `iq4_nl` (vs 140 GB/s `M1`, 93 GB/s `g2`, 61 GB/s `g3`); `ROWS=1` (64 lanes/row) dropped w4 from 25.45 to 19.13 tok/s and w8 from 19.71 to 12.13 tok/s.
- Why: `g4` spills VGPRs on Polaris10, and `ROWS=1` launches 4x more workgroups that re-read each activation line 4x.
- Retry if: a GPU has more VGPRs per SIMD or a larger L1 cache.

## Prefill, expert uploads

### Keep the missed FITQ experts of a prefill chunk in the VRAM pool (`qwen4_vk_fitq_pool.odin`, `qwen4_vk_hybrid_batch_moe_split`)
- 2026-12, FITQ2 `run`, evicting only experts that the chunk before did not use: prompts of 452, 1355 and 4924 tokens at 149, 193 and 167 tok/s against 149, 194 and 168; the first 15 decode tokens about 5% faster, 127 tokens equal. The pool misses of these 15 tokens fell from 22% to 14%.
- Why: the uploads run on the transfer queue beside the compute, thus fewer uploads do not make a chunk shorter. The decode promotes its own misses in its first tokens.
- Retry if: the GPU waits for uploads in a trace, because the expert kernels are faster or the PCIe bus is slower.

### Parallel expert staging on the transfer queue (`qwen4_vk_hybrid_batch_prestage_offload_wave`)
- 2026-12, FITQ2 2.75bpw plain prefill, 4 alternating pairs, mean: pp1355 143.6 to 144.3 tok/s, pp452 127.4 to 127.9; the ranges overlap. Staging used 8 threads, but its wall time went only from 2014 to 1632 ms and its CPU time became 3965 ms.
- Why: the GPU is the limit. In the trace of the old code only 437 ms of staging ran with no GPU compute; with the new code compute was busy for 8.5 of 9.4 s. A dispatch had a mean of 2.4 experts. `qwen4_vk_fitq_pack_expert` is already four plain copies at 10 GB/s.
- Retry if: GPU time for each expert falls much, or staging becomes a large part of the time with no GPU compute (`trace --report FILE transfers`, `alone_ms`).

### Large and small offloaded experts in turn (`qwen4_vk_hybrid_batch_moe_split`)
- 2026-12, FITQ2 2.75bpw, RX 580, plain prefill, 6 alternating runs each, mean: pp2048 386.0 to 382.8 tok/s; the ranges overlap. The code put a small bucket after each large one, in place of the largest first.
- Why: not traced in quiet pairs. The idea was that the host needs the same time to copy each expert, so the GPU waits in the last waves, which have only small buckets.
- Retry if: a trace shows that the idle time of the compute queue is in the last waves of a layer.

## Prefill, recurrent layers

### Walk the GDN state in blocks of tokens (compact WY form, `gdn_walk.bento`)
- 2026-12, benchmark, 2048 tokens, one token at a time in `gdn_prefill` 4.45 ms: blocks of 4 tokens 8.2 ms, of 8 tokens 8.9 to 18.9 ms, of 16 tokens 19 to 67 ms. The error against F64 stays near 3e-7.
- Why: the sums and deltas of a block need 207 to 364 registers for each lane, thus one wave runs on each SIMD, or the kernel spills. With the decays kept out of the state, the walk of one token does the same number of multiplications.
- Retry if: the compiler keeps the block below 128 registers, or the device has more registers.

### Walk the GDN state by blocks of 16 tokens with 16-token prefetch (`gdn_walk.bento`)
- 2026-12, microbenchmark, RX 580, 32 value heads: `BLOCK=16` gave 3467 -> 3355 us at 2048 tokens; a vectorized `f32x4` LDS layout for keys, queries and values gave another 4%; the `(v * inv - pred) * beta` delta form and `[[unroll]]` on the token loop then gave 3111 us (33.7 GB/s) against 3467 us (30.2 GB/s) before, 816 against 878 us at 512 tokens. 104 VGPRs, 2 subgroups/SIMD, no spills. BLOCK=8 gave 3312 us, BLOCK=12 3310 us, BLOCK=4 7549 us.
- The rare `MIN_SCALE` rescale block inlined 16 times costs about 5% (2956 us without it). Outlining it with a helper is slower (3781 us): the helper reloads the state and stops the unrolled schedule. No unroll is 5584 us. `[[dont_unroll]]` on the rescale block gives 3391 us.
- Other failed layouts and orders: 2 columns and 4 tiles for each head (5263 us, 76 VGPR, 3 subgroups); 512-thread workgroup (3560 us); 4 rows and 32 lanes (4286 us); 16 rows (3656 us, 149 VGPR, 1 subgroup); 16 rows and 2 columns with 3-step shuffle (4001 us); `q.s + (q.k) * delta` form with a separate q.k reduction (3761 us); per-token decay multiply of all 32 state registers (3201 us); cached inverse decay (3152 us); block-level decay product (3262 us).
- Retry if: the compiler can put the rescale block out of line without reloading the state, or a layout keeps the state in LDS and uses local memory reads only.

### Wider GDN prefill workgroup (`gdn_prefill.bento`, 256 threads)
- 2026-12, microbenchmark, RX 580, op 1 (state walk) with 32 value heads: 256 threads is faster on MTP windows of 1 to 3 tokens (21.9 to 22.6 us against 28.6 to 32.3 us) and slower on `pp2048` (5340 against 4585 us), and op 0 is equal or slower. Op 2 (norm and Z gate) improves on `pp512` (131 against 156 us) and `pp2048` (550 against 611 us).
- The wide path reduces the state rows of each thread from 32 to 16 and uses 64 VGPRs, 4 subgroups/SIMD, no spills; the narrow path uses 128 VGPRs, 2 subgroups/SIMD, no spills. Kept as a second entry point for MTP state and the norm pass only.
- A 128-thread 8 by 16 state tile (72 VGPRs, 3 subgroups/SIMD) was slower on `pp2048` op 1 (5409 against 4606 us) and on MTP, from duplicated Q and K loads.
- LDS staging of `v` in op 1 was slower on `pp2048` (5748 against 4606 us). Scalar LDS dot helpers reduced VGPRs to 84 and 3 subgroups/SIMD, but were slower (5005 against 4606 us).
- Retry if: a kernel keeps the Q and K history in LDS and the state tile in registers without the duplicated loads, or if a device has more VGPRs per SIMD.

## Prefill, `gemm`

### Other tiles for the routed experts (`gemm.bento`, `Grouped` and `main_grouped16`)
- 2026-12, benchmark of one MoE layer, five formats. Tile of 128 matrix rows in place of 64: resident waves 3% to 10% faster in K-quants and q2_0, but up to 11% slower in iq2_s, and no gain with the tiles of 16 tokens. Tile of 16 tokens with 128 matrix rows: resident waves 5% to 39% slower than with 64. Tiles of 8 tokens for at most 16 last rows, in place of 16 tokens for at most 32: 1% faster to 16% slower.
- Why: few workgroups, and 64 accumulators for each lane. The reasons were not traced.
- Retry if: a layer has many more rows for each expert, or one tile size must serve all row counts.

### Multiply only the live rows of a small row tile (`gemm_core.bento`, `accumulate`)
- 2026-12, 3 runs, Qwen4: pp512 equal, pp2048 400 to 391 tok/s.
- Kept later, with the skewed column walk: together they take the HC pair (256 and 4 rows, 8192 columns) from 4.09 to 2.68 ms at 2048 rows.

### One pass for the 256-row and the 4-row output of the HC mixer
- 2026-12, microbenchmark, RX 580: a tile of 128 + 4 rows with a second output takes the same time as two dispatches with live rows only (0.63 and 0.61 ms at 400 rows, 2.66 and 2.60 ms at 2048 rows, medians).
- Why: the 4 rows cost little when their tile multiplies only live rows, and each tile pays for the extra rows.

### Split the columns of a dispatch that already fills the device
- 2026-12, microbenchmark, 256 rows by 8192 columns, 2048 tokens, with the skewed walk: 2.45 ms whole, 2.35 ms in 2 parts, 2.44 ms in 4 parts. A 512 x 2048 matrix goes from 1.13 to 1.21 ms in 2 parts.
- Why: the partial sums and the merge cost more than the better balance gives. `gemm_splits` splits only below 72 workgroups.

### Skewed column walk for many row tiles, and for the fused gate and up
- 2026-12, microbenchmark, 2048 tokens: 8192 x 256 goes from 2.02 to 2.09 ms and 12288 x 2048 from 26.6 to 27.1 ms. The fused 512 x 2048 gate and up is equal (2.28 and 2.27 ms).
- Why, not traced: many row tiles share each activation read in the L2 cache, and the skew stops the token tiles from sharing the weights.

### Token tile of 32 or 16 for dispatches with fewer workgroups than compute units
- 2026-12, 3 runs: tile 32 gave Qwen4 pp512 equal, pp2048 400 to 398 tok/s, LFM3 no clear change. Tile 16 was slower in a first test.
- Why: the weights are decoded again for each token tile. Retry if: the decode can be shared between tiles.

### Dynamic `gemv_m_q8_0` for batch 8 in DSpark draft (`dflash_vk.odin`)
- 2026-12, Tracy trace, RX 580: `gemm_q8_0` 363.9 ms (0.44 ms/call, 825 calls) vs `gemv_m_q8_0` 988.5 ms (1.20 ms/call, 2.7x slower); `dflash.draft` rose 17.63 to 29.20 ms/round.
- Why: `gemv_m_q8_0` is un-staged (no LDS activation caching) and loops `token += 5` across 8 columns. Retry if: `gemv_q8_0_lds` is extended to dynamic width or 8 columns.

## FITQ 2.0 Batch B (`fq3p5`, `fq4`, `fq4p5`)

### 64-lane one-tile workgroup for `fq3p5`, `fq4`, `fq4p5`
- 2026-12, microbenchmark, RX 580: 4096x4096 `fq3p5` 59 us (125 GB/s) vs 36 us (202 GB/s) with 256-lane four-tile workgroups; 12288x2048 `fq4p5` 112 us vs 76 us.
- Why: too few workgroups and four times the activation reads. Retry if: a shape has at least as many row tiles as workgroups of the smaller layout.

### `fq4p5` loop split on `tiles_per_block == 8`
- 2026-12, microbenchmark, RX 580: 2048x512 3.14 to 3.10 us and 4096x4096 46.6 to 46.1 us, but 12288x2048 76.2 to 76.9 us (larger code, 36 VGPRs). Reverted for `fq4p5`.
- Retry if: a shape runs only `tiles_per_block == 8` and code size does not cut instruction cache residency.

## FITQ 2.0 Dense HC mixer variants

### 512-thread HC up pass layouts (512 threads, contiguous rows)
- 2027-01, RX 580, `fitq_bench --hc`, Tracy: the 512-thread row-pass workgroup gave up M=1 26.4 us against 29.1 us (-9%) and M=2 28.7 us against 29.7 us, but M=3 38.9 against 30.9 us (+26%), M=4 48.8 against 32.2 us (+52%) and M=5 54.8 against 33.9 us (+62%) (112 to 84 VGPRs, spills in the contiguous form). The 256-thread workgroup already has 64 workgroups (every CU), so the wider workgroup only adds a second barrier and shuffle reductions.
- Why: the 512-thread loop keeps one accumulator per token and loses the rolled `c`/`k` common subexpression; it regressed M>2. Retry if: a 512-thread form keeps the rolled loop and 64 VGPRs, or only the M=1 decode variant is split out.

### 8-row HC down pass rows (`fitq_hc_down.bento`)
- 2027-01, RX 580, `fitq_bench --hc`, Tracy: with ROWS=8 the grid must become 4 x (low_rank / 8 + 1) = 4x33 workgroups; the current host grid stays at 4x17, so it was not measured. No gain is recorded.
- Why: not measured (needs the host grid change). Retry if: the host dispatch is changed to `low_rank / 8 + 1` and the reduce_scatter_8 path is measured.

### One fused dispatch for HC up, mix and inject
- 2026-12, microbenchmark, RX 580: a 512-lane workgroup for each 128-column block gives 16 workgroups and takes 27 us for up+mix, against 14 us for up and 5 us for mix as two dispatches.
- Why: 16 workgroups use only 16 of 36 compute units. Retry if: each workgroup covers fewer columns and the unrotation does not need a workgroup-wide block.

### Four 64-thread workgroups for HC normalization
- 2026-12, microbenchmark, RX 580: prep takes 11.5 us with one workgroup for each stream, against 4.2 us with eight 256-thread workgroups.
- Why: four workgroups cannot hide the load latency of the full stream. Retry if: the stream is much shorter than 2048 channels.

### Separate HC middle rotation kernel
- 2026-12, microbenchmark, RX 580: a separate 256-thread kernel for the 256-wide middle step gives 17.2 us for middle plus up, against 14.8 us with the middle step inline in up.
- Why: the extra dispatch and barrier cost more than the repeated inline work. Retry if: the low-rank width is much larger than 256.

### Wide 128-thread plain8 GEMV with a 16 KiB workgroup activation tile
- 2026-12, microbenchmark, RX 580, cold copies: 2048x4096 takes 60.6 us raw and 167.6 us with barriers, against 40.9 us raw and 75.4 us with barriers for the 64-thread kernel.
- Why: the 16 KiB workgroup array limits residency, and 128 workgroups are too few for full occupancy. Retry if: the activation tile comes from the L2 cache instead of workgroup memory.

### Load the HC up weights per column half inside the token loop
- 2026-12, microbenchmark, RX 580: the M=2 and M=4 kernels kept 128 VGPRs and the same time (28.48 and 32.64 us against 28.32 and 32.48 us), and the compiler still allocated 8 VGPRs for the weights before the loop.
- Why: the 32 weight VGPRs were not the live range that set 128 VGPRs. Retry if: the Hadamard and sigmoid stage gets smaller, so the token loop defines the maximum live range.

### Long-plus-recent heat score for the learned tier tables
- 2026-12, offline access-sequence simulation, no model: a programming task of 3000 accesses over experts 0..11, a 300-access research task over experts 20..31, then 3000 programming accesses again, in a 16-slot cache. LRU reaches 0.66 overall, a single decaying window (halves every 64 steps) reaches 0.77, and the combined score `long + 8 * recent` (long halves every 1024 steps) reaches 0.75. The combined score keeps the programming experts during the short research task and learns the research set, while LRU has no frequency memory. The real-model hit rate is not measured yet.
- Sources: W-TinyLFU (Einziger, Friedman, Manes, "TinyLFU: A Highly Efficient Cache Admission Policy", 2014) for splitting frequency and recency; ARC (Megiddo, Modha, "ARC: A Self-Tuning, Low Overhead Replacement Cache", FAST 2003) for keeping both a recent and a frequent view of the cache.
