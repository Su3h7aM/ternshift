---
name: shader-profile
description: Measure Vulkan compute kernels, build hardware rooflines (VRAM bandwidth and ALU ceilings), and isolate bottlenecks in Ternshift. Use when optimizing a shader, comparing against Q2_K/Q3_K/Q4_K baselines, or deciding whether a kernel is memory-bound or ALU-bound.
---

# Shader Profile: Roofline and Bottleneck Isolation

Always compute the hardware roofline before editing a kernel. Measure every change with GPU timestamps on the same shapes as the baseline kernels.

## Rules

- Never judge a kernel by wall-clock batch time alone. Use GPU timestamp queries (`vk.elapsed_ns`).
- Compare every new kernel against existing Ternshift baselines (`Q2_K`, `Q3_K`, `Q4_K`) on both a small expert shape (`2048x512` or `512x2048`) and a large shape (`4096x4096` or `12288x2048`).
- Report both `us` and `GB/s` (plus `%` of VRAM roofline and `%` of ALU floor when ALU-bound). Note when compressed payload sizes make logical `GB/s` differ from physical traffic.
- Record every measured idea that gives no gain in `EXPERIMENTS.md` with exact numbers and why it failed.
- Do not run full-machine benchmarks (`mise run ab`, `versus`, `eval`, `speed`, `test --models`) from subagents or while the machine is busy.

## Step 1: Read hardware clocks and caps

```sh
echo '--- SCLK'
cat /sys/class/drm/card*/device/pp_dpm_sclk 2>/dev/null
echo '--- MCLK'
cat /sys/class/drm/card*/device/pp_dpm_mclk 2>/dev/null
```

Check Vulkan capabilities in `vk.Compute_Context` (`ctx.caps`):
- `subgroup_size` (64 on GCN4/Polaris)
- `shader_int8`
- `shader_integer_dot_product` and `dp4a_s8` / `integerDotProduct4x8BitPackedSignedAccelerated`
- `timestamp_period` (ns per tick)

## Step 2: Compute both ceilings

1. **VRAM bandwidth floor**:
   `time_mem_us = payload_bytes / (peak_GB_s * 1e3)`
   Example (RX 580 GDDR5 256-bit @ 2000 MHz): `peak = 256.0 GB/s`.
2. **ALU floor**:
   `full_rate_TVALU_s = CUs * 64 * sclk_GHz / 1000`
   Example (RX 580, 36 CUs, `1257 MHz` active / `1340 MHz` boost): `2.90–3.09 TVALU/s`.
   On GCN4, `v_mul_lo_u32` is quarter-rate (`0.724–0.772 Gmul/s`, `4` cycle-equivalents each).
   Count irreducible inner-loop ops per step to get `time_alu_us`.
3. **True roofline**: `max(time_mem_us, time_alu_us)`. Do not chase VRAM peak when `time_alu_us > time_mem_us` without first reducing ALU ops.

## Step 3: Clean GPU timing protocol

- Warmup: `24–32` dispatches before timing.
- Timed passes: `5` passes, take the median (or report median + best).
- Barrier-free loop: write iteration `i` to `out_offset = i * n` (disjoint output slice) so back-to-back dispatches need no compute barrier inside the timed window.
- Multi-stage paths (e.g. A8 + GEMV + rot_out): timestamp each stage and the full path separately. Use buffer-scoped barriers (`cmd_barrier_compute_buffers`), never global barriers, and never drop a required barrier to fake speed.

## Bottleneck isolation router

| Experiment | Observation | Diagnosis | Next move |
| --- | --- | --- | --- |
| Coalesced LDS tile staging vs direct loads | Time unchanged or slower | ALU-bound (or barrier overhead) | Revert LDS; cut inner-loop VALU instructions |
| 64-lane 1-tile WG vs 256-lane 4-tile WG | Large shape much faster with 256 lanes | CU under-occupancy | Increase rows/WG or K-split until CUs saturate |
| Large shape fast, small shape (`K=512`) slow | Idle lanes in K-split | Too many K-splits for small `n_blocks` | Factor K-split as `(blk_split x lt_split)` |
| 4 rows/lane (`84` VGPRs) vs 2 rows/lane (`48` VGPRs) | 4 rows/lane slower despite half loads | VGPR occupancy cliff | Keep `VGPRs <= 48` (or `<= 32` for max 8 waves/SIMD) |
| Inner `kt / tiles_per_block` | Noticeable regression | Integer division in hot loop | Use nested `(blk, lt)` loops or bit shifts |
| Software `u24` split of 32-bit mul | More VALU and slower | Hardware `v_mul_lo_u32` beats 12-op split | Keep hardware mul; only split if inputs are `< 24` bits |
