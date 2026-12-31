---
name: shader-debug
description: Inspect and debug Bento, SPIR-V, and RADV/ACO Vulkan compute shaders in Ternshift. Use when a shader produces wrong output, hits a Shokado/Bento compile error, spills registers, loses occupancy, or emits suboptimal GCN/RDNA instructions.
---

# Shader Debug: Bento -> SPIR-V -> RADV/ACO

Follow the fast path: test correctness on synthetic inputs first, dump compiler output once to `/tmp/re/`, then grep the dump. Never read a full disassembly into context.

## Rules

- Always set a fresh `XDG_CACHE_HOME=/tmp/radv_<tag>` before `RADV_DEBUG=*`. Otherwise RADV reuses the disk shader cache and prints nothing.
- Dump `spirv-dis` and `RADV_DEBUG=shaders` output to files under `/tmp/re/`, then slice with `rg` or `awk`.
- Batch independent probes into one shell call with `echo '--- <label>'` markers.
- Mark every diagnosis as **observed** (exact `shaderstats` line or ACO instruction) or **inferred**. Do not guess what the compiler emitted.
- `src/shokado/` (the Bento shader compiler) is owned in-repo. If you hit a Shokado/Bento compiler bug, missing feature, or codegen/SPIR-V optimization opportunity, report it (or fix it when in scope) instead of silently accepting a slow workaround.

## First move: compile, verify, and dump stats

```sh
mkdir -p /tmp/re
mise run shaders
mise run test vk --filter <name>
spirv-dis build/shaders/<name>.spv > /tmp/re/<name>.spvasm
XDG_CACHE_HOME=/tmp/radv_stats_1 RADV_DEBUG=shaderstats \
  ./build/<bench_bin> <args> 2> /tmp/re/<name>.stats
rg -n 'SGPRs|VGPRs|Spilled|Scratch|Code size|LDS|VALU|SALU|VMEM|Max Waves|Subgroups' /tmp/re/<name>.stats
```

## Dump NIR and ACO assembly

```sh
XDG_CACHE_HOME=/tmp/radv_asm_1 RADV_DEBUG=shaders \
  ./build/<bench_bin> <args> 2> /tmp/re/<name>.asm
# Find the inner loop and hot instructions:
rg -n 'no-reassoc|v_mul_lo_u32|v_mad_i32_i24|v_fma_f32|v_mac_f32|v_bfe_|s_barrier|scratch_' /tmp/re/<name>.asm | head -80
```

Use `RADV_DEBUG=asm` when you only need final ISA without NIR.

## Symptom router

| Symptom / Red flag | Cause | Fix |
| --- | --- | --- |
| `RADV_DEBUG=shaderstats` prints nothing | RADV hit its disk pipeline cache | Run with a new `XDG_CACHE_HOME=/tmp/radv_<new>` |
| `// no-reassoc` splits `v_mul_f32` + `v_add_f32` | Strict FP reassociation prevents FMA fusion | Call `std::fma(a, b, acc)` explicitly in Bento |
| Many `v_mul_lo_u32` on Polaris 10 (`gfx803`) | 32-bit integer mul is quarter-rate on GCN4; RADV/ACO also lowers signed `i24` `OpIMul` to `v_mul_lo_u32` | Use unsigned `u24` (`std::mad24` on `u32` / `OpBitFieldUExtract` -> full-rate `v_mad_u32_u24`), FP32 `std::fma`, or algebraic identities (`a - 15*hi` -> `lo + hi`) |
| `std::dot4_add_i8` / `OpSDot` is slow | Device has `dp4a_s8 == false`; RADV lowers it to extracts + scalar muls | Check FP32 `std::fma` with `std::bitfield_extract` when exact in 24-bit mantissa, or benchmark both |
| Shift + mask per byte (`>> 8`, `& 0xFF`) | Manual byte unpack emits 2 ops per lane | Use `std::bitfield_extract(word, offset, 8)` so ACO emits `v_bfe_u32` / `extract_i8` |
| `VGPRs >= 64` or `Scratch > 0` | Register pressure cuts wave occupancy or spills to scratch | Reduce rows per lane or live accumulators; target `<= 48` VGPRs and `0` spills on GCN4 |
| Shokado rejects `simdgroup_shuffle` | Subgroup shuffle inside non-uniform predicated loop | Move shuffle outside divergent `thread if` or use uniform loop bounds / direct loads |
| Wrong output on small or odd shapes | Tail bounds or `k_tile` / `a8_block` split mismatch | Test `N=16`, `K=16`, `K=128`, `K=512`, `K=4096` against CPU reference; assert `max_err < 1e-4` |

## Correctness checks

- Verify on synthetic deterministic buffers; never download full model weights just to debug a kernel.
- Test CPU-vs-GPU parity across: single tile (`16x16`), non-multiple-of-workgroup rows, small `K` (e.g. `512` with `a8_block=128`), and large `K` (e.g. `4096`).
- Check edge values: all-zero activations (verifies `1e-8` floor), ties-to-even rounding (`.5`), and maximum code values (no `i32` or FP32 mantissa overflow).
