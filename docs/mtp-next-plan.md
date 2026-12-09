# Qwen4 MTP Next Plan — Reaching ≥ 2× Plain Decode on RX 580

Baseline commit on `su3h7am/w20n-mtp` (rebased onto `main` `df82b3e`): **`4b1a482`**.

## Measured State at `4b1a482` (RX 580, Performance, `-o:speed -microarch:native -no-bounds-check`)

Measured on `code` 1K (`SEED_HEAT=1`, frozen 1,994 slabs, exact bitwise hash match `d9ef9f9d2a919276`, clocks 1300/2000 MHz):

| Mode | tok/s | vs Plain | Verify ms | Draft ms/tok | Commit ms | GPU busy | Queue gap | Fences/rd | Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain (matched) | 22.29 | 1.00× | — | — | — | — | — | — | 25.7% |
| `mtp-k2` (M=3) | 30.07 | 1.57× (vs 19.1) | 75.5 | 2.94 | 0.45 | ~34 ms | ~45 ms | 41.7 | 25.7% |
| `mtp-k3` (M=4) | **36.01** | **1.62×** | **73.2** | 2.90 | 0.72 | ~42 ms | ~45 ms | 41.7 | 29.5% |
| `mtp-k4` (M=5) | 32.32 | 1.53× (vs 21.1) | 92.1 | 2.76 | 1.21 | 51.7 ms | 52.1 ms | 41.7 | 30.8% |

Per-shader GPU breakdown (`code`, `mtp-k4`, M=5, total GPU busy **51.71 ms**, down from 145.7 ms):

| Shader | ms/rd | disp/rd | MB/rd | Eff. GB/s | Status |
|---|---:|---:|---:|---:|---|
| `qwen4_gemv_m_q8_0_lds.spv` | **26.99** | 492.0 | 1,897.9 | **70.3** | **#1 GPU bottleneck (52% of GPU busy)** |
| `qwen4_moe_batched_gate_up_swiglu.spv` | 3.78 | 91.9 | 570.7 | 150.9 | Good (dedup helps at 70% hit) |
| `qwen4_hc.spv` | 3.69 | 162.0 | — | — | Small-N / barrier overhead |
| `qwen4_moe_batched_down.spv` | 2.43 | 91.9 | 352.0 | 144.9 | Good |
| `qwen4_gemv_m_q6_k_lds.spv` | 2.39 | 1.0 | 417.2 | **174.3** | Done (9.7× faster) |
| `qwen4_gdn_prefill.spv` | 2.27 | 154.7 | — | — | Done (12× faster) |
| `qwen4_gemv_m_f32.spv` | 1.92 | 80.0 | 87.5 | 45.6 | Low WG count (`N=256` → 64 WGs) |
| `qwen4_qsa_batch.spv` | 1.72 | 40.0 | — | — | Done (6× faster) |
| `qwen4_gemv_m_bf16_lds.spv` | 0.93 | 22.0 | 69.0 | 74.0 | Same small-N geometry as `q8_0_lds` |
| All other shaders combined | 2.47 | 290.9 | — | — | Done |

### Why Verify Is Currently 73–92 ms (Critical-Path Accounting)

In `qwen4_vk_hybrid_batch_run_chunk` (`src/model/qwen4_vk_hybrid_batch.odin:3691-3744`), every layer executes serially:
```
verify_wall ≈ GPU_dense (45 ms @ M=5, 34 ms @ M=4)
            + max(GPU_experts (6–14 ms), CPU_misses (42.7 ms @ 30% hit, ~15–18 ms @ 70% hit))
            + host_sync_and_record_gap (~6–10 ms across 41.7 fences / 81.7 submits)
```
At 30% hit rate, `45 + 43 + 4 ≈ 92 ms` (M=5) and `34 + 37 + 2 ≈ 73 ms` (M=4).
At 70% hit rate (warm residency), `CPU_misses` drops ~2.4× (`43 → ~18 ms`, `37 → ~15 ms`), leaving **GPU dense** and **41.7-fence host sync gaps** as the dominant terms.

Cutting `q8_0_lds` (`27 → 12 ms`, −15 ms) + timeline/indirect verify (−6 to −10 ms, 42→1 fence) at warm 70% residency brings:
- **Verify M=5**: `~36 ms GPU dense + ~18 ms CPU/GPU experts + ~4 ms sync ≈ 54–60 ms` (**≤ 65 ms target met**).
- **Verify M=4 (`K=3`)**: `~27 ms GPU dense + ~15 ms experts + ~3 ms sync ≈ 42–48 ms`.
  - Round time (`K=3`): `3 × 2.8 ms draft + 45 ms verify + 0.7 ms commit ≈ 54 ms` for `~3.0` tokens (`code`) → **`~55 tok/s`** vs `~26–27 tok/s` plain = **`2.0–2.1×`**.
- **Verify M=3 (`K=2`)**: `~22 ms GPU dense + ~12 ms experts + ~3 ms sync ≈ 35–40 ms`.
  - Round time (`K=2`): `2 × 2.8 ms draft + 38 ms verify + 0.5 ms commit ≈ 44 ms` for `~2.45` tokens (`code`) → **`~56 tok/s`** (**`2.1×`**).

---

## Ranked Implementation Tasks

### Task 1 (P0): Fix `qwen4_gemv_m_q8_0_lds` & `qwen4_gemv_m_f32` Occupancy + Coalescing (−13 to −16 ms on M=5, −10 to −12 ms on M=4)

**Why it is slow right now**:
`qwen4_gemv_m_q6_k_lds.spv` uses the exact same 128-thread / 16-row/WG / 5 KiB LDS / `SPEC_M` design and achieves **174.3 GB/s** on `N=248,320`. `qwen4_gemv_m_q8_0_lds.spv` achieves only **70.3 GB/s** across 492 dispatches/rd for two concrete reasons:
1. **Severe under-occupancy at 16 rows/WG**:
   - RX 580 has 36 CUs × 20–24 waves/CU = **720–864 waves capacity** (`360–432` WGs of 128 threads).
   - Over 450 of the 492 `Q8_0` dispatches have `N ≤ 2048`:
     - `hc_down_inj` (`N=4`, 80×) and `hc_down_low` (`N=16`, 81×) launch **1 WG** (1/36 CUs = 2.8% GPU!).
     - `gdn_beta_alpha` (`N=64`, 30×) launches **4 WGs** (11% GPU!).
     - `sh_gate`/`sh_up`/`qsa_k`/`qsa_v` (`N=512`, 100×) launch **32 WGs** (< 1 WG/CU!).
     - `gdn_out`/`qsa_out`/`sh_down` (`N=2048`, 80×) launch **128 WGs** (only 35% of GPU wave capacity!).
2. **Poor VMEM coalescing & 2-wave barriers**:
   - In `shaders/qwen4_gemv_m_q8_0_lds.comp:106-115`, each lane reads 1 full 34-byte Q8_0 block (9 scalar `uint` loads) with 34-byte stride across `lane_unit=0..7` (8 lanes × 8 rows/wave = ~40 cache lines touched per scalar load), plus 2 `barrier()`s per 256-element tile across 2 waves.
3. **`qwen4_gemv_m_f32.comp` (`1.92 ms`, `45.6 GB/s`)**:
   - Runs 40× router (`N=256, K=2048`, 83.9 MB) + 40× `shared_bias` (`N=1, K=2048`) at 4 rows/WG = **64 WGs** across 36 CUs (1.8 waves/CU).

**Files / functions to touch**:
- `shaders/qwen4_gemv_m_q8_0_lds.comp` (or new `shaders/qwen4_gemv_m_q8_0_w64.comp` + keep small-`N` path)
- `shaders/qwen4_gemv_m_f32.comp`
- `src/model/qwen4_vk_hybrid_batch.odin`: `Qwen4_Vk_Hybrid_Batch`, `qwen4_vk_hybrid_batch_load_gemv_m_pipelines`, `qwen4_vk_hybrid_batch_dispatch_gemv_m`
- `src/vk/qwen4_gemv_m_test.odin`
- `src/model/qwen4_vk_hybrid_batch_test.odin` (`test_qwen4_vk_hybrid_batch_gemv_m_pipelines_use_the_context_cache` if pipeline count changes)

**Approach**:
1. **Replace `qwen4_gemv_m_q8_0_lds.comp` with a 64-thread (1-wave), 4-row/WG, 16-lane/row half-block kernel** (`local_size_x = 64`, `SPEC_M` on `constant_id = 1`):
   - Each row has 16 lanes (`lane_unit = lane & 15u`): `blk = lane_unit >> 1u` (`0..7`), `half_blk = lane_unit & 1u` (`0..1`).
   - Each lane reads ONLY **half a Q8_0 block** (1 scale word shared by 2 adjacent lanes + 5 contiguous payload words = **6 loads instead of 9**, cutting VGPRs to `~32` → **7–8 waves/SIMD**!).
   - 16 lanes span 272 contiguous bytes (4.25 cache lines) × 4 rows/wave = **17 cache lines/wave** (less than half the L1 pressure).
   - **4× more workgroups**: `N=2048` → `512 WGs` (100% saturation), `N=512` → `128 WGs` (3.6 WGs/CU), `N=64` → `16 WGs`.
   - **LDS sizing**: Pack `sh_x` as fp16 (`shared uvec2 sh_x[5u * 64u]` = **2.5 KiB at M=5**, `packHalf2x16`/`unpackHalf2x16`) — halves LDS footprint so 1-wave WGs get `64 KiB / 2.5 KiB = 25 WGs/CU` (zero LDS occupancy limit!) AND halves LDS read traffic (`ds_read_b64`). Keep XOR swizzle `swz(i) = i ^ ((i >> 3u) & 7u)` so all 16 lanes remain bank-conflict-free. (Alternative if fp32 `sh_x` is preferred: 128-thread 8-row/WG × 16-lane/row gives 5 KiB LDS / 2 waves = 24 waves/CU, 2× WGs; benchmark both with `RADV_DEBUG=shaderstats,nocache` and pick higher GB/s!)
   - **Zero workgroup barriers on Wave64**: when `!defined(TERNSHIFT_PORTABLE)`, guard with `if (gl_SubgroupSize < 64u) { barrier(); } else { subgroupMemoryBarrierShared(); }` (uniform condition; ACO folds `barrier()` out completely on Wave64 while remaining 100% valid on Wave32 NVIDIA/RDNA).
2. **Small-`N` dispatch (`rows <= 128`, covers `hc_down_inj` N=4, `hc_down_low` N=16, `gdn_beta_alpha` N=64)**:
   - Either dispatch a 1-row/WG (`64 lanes/row`) `SPEC_M` Q8_0 variant (`groups_x = rows`) — gives 16× more WGs for `N=16` and `N=64` AND only 4 iterations for `K=8192` — OR add a Split-K pass for `rows <= 32 && cols >= 4096`. Start with 1-row/WG (`64 lanes/row`, no LDS needed since each lane owns 1 block per step and reads `x` from L2 across 1 row) — takes ~60 lines of GLSL and immediately fixes all 191 tiny-`N` dispatches!
3. **`qwen4_gemv_m_f32.comp` (`1.92 ms → ~0.6 ms`)**:
   - Change from `4 rows/WG` to `1 row/WG` (`64 lanes/row`) when `rows <= 512` (or always for F32 router): `N=256` launches `256 WGs` (7.1 WGs/CU) instead of `64 WGs`. Verify `qwen4_vk_hybrid_gemv_plan(.F32, ...)` matches or set `groups_x = u32(rows)` for `gemv_m_spec[.F32][tokens]`.

**Pitfalls**:
- **NEVER put runtime `if (tm >= 2..5)` inside inner loops** — RADV/ACO splits VMEM clauses and causes a 5–10× regression (proven earlier: 161 branches / 116 VMEM clauses = 19 GB/s). Always keep `SPEC_M` (`constant_id = 1`) as a compile-time constant.
- **Check `RADV_DEBUG=shaderstats,nocache`** on `vk.qwen4_gemv_m_lds_matches_cpu` BEFORE touching the RX 580 lock: require **0 spills, ≤ 8 branches, ≤ 6 VMEM clauses, ≥ 5 subgroups/SIMD**.
- **Portable variants**: `mise run shaders` compiles `_portable.spv` and `_subgroup.spv` whenever `#ifndef TERNSHIFT_PORTABLE` is present. Test both `subgroupShuffleXor` masks (`1, 2, 4, 8`) with `workgroup_subgroups.glsl` (all `< 16`, valid on Wave32/Wave64/portable).
- If `sh_x` uses fp16, relax `vk.qwen4_gemv_m_lds_matches_cpu` tolerance from `1e-4` to `1e-3` and verify zero PPL/KL regression on the real model (user explicitly approved non-bitwise tolerances).

**How to measure**:
- Unit + ACO stats (no GPU lock): `mise run shaders && mise run check && RADV_DEBUG=shaderstats,nocache odin test src/vk -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_NAMES=vk.qwen4_gemv_m_lds_matches_cpu`
- RX 580 (under `LOCK gpu`, pre-built guarded release binary): `TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 TERNSHIFT_TEST_QWEN4_SPEC_PROFILE=performance TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT=1024 TERNSHIFT_TEST_QWEN4_SPEC_CASE=code TERNSHIFT_TEST_QWEN4_SPEC_VARIANT=mtp-k4 TERNSHIFT_TEST_QWEN4_SPEC_SEED_HEAT=1 TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_VERIFY=1 TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_SHADERS=1 ./build/test_model_guard`
- **Target**: `qwen4_gemv_m_q8_0_lds` **27.0 ms → 11–14 ms (`140–170 GB/s`)**, `qwen4_gemv_m_f32` **1.92 ms → ≤ 0.7 ms**, total GPU busy **51.7 ms → ≤ 36 ms**.

---

### Task 2 (P0): GPU-Driven Indirect + Timeline-Semaphore Verify (−6 to −12 ms, Fences 42 → 1)

**Why it matters**:
Plain decode (`b5e64f7`, `src/model/qwen4_vk_decode_graph.odin`) cut fences from `5,350 → 358` per 128 tokens by:
1. Pre-recording per-layer `route` (dense + router + `qwen4_moe_plan`) and `experts` (indirect batched GPU experts) command buffers.
2. Submitting `route` + `experts` **together** in one `vkQueueSubmit`, with `route` signaling a `VkSemaphore` (timeline semaphore) value `V`.
3. Waiting on the timeline semaphore instead of a fence, so the GPU starts `experts` **immediately (~1 µs)** after `plan` with **zero host round-trip bubble**, while the host wakes and executes CPU misses in parallel.
4. Taking **1 fence at the end of the whole forward pass**.

Verify currently still does **81.7 submits and 41.7 fences per round** (`gap = 52.1 ms`, `idle_cpu = 33.1 ms`), re-recording all 40 layers' dense + expert command buffers on every round AND inserting a host round-trip bubble between `route L` finishing and `verify_experts L` starting on every single layer!

**Files / functions to touch**:
- `shaders/qwen4_moe_plan.comp` (or new `shaders/qwen4_moe_plan_batch.comp` — cleaner to add a dedicated 100-line batch planner so plain decode's `qwen4_moe_plan.comp` stays untouched)
- `src/model/qwen4_vk_verify_graph.odin` (new file, modeled 1:1 on `src/model/qwen4_vk_decode_graph.odin`)
- `src/model/qwen4_vk_hybrid_batch.odin`: wire verify mode in `qwen4_vk_hybrid_batch_run_chunk` (`mode == .Verify && qwen4_vk_verify_graph_supported(executor, tokens_count)`)
- `src/model/qwen4_vk_hybrid_batch_test.odin`: add synthetic mixed-residency verify-graph parity test

**Approach**:
1. **`shaders/qwen4_moe_plan_batch.comp`** (`local_size_x = 1`, runs in ~2 µs per layer):
   - Inputs: `router_ids[M * top_k]`, `router_weights[M * top_k]`, `residency[layers * experts]` (copied once per verify round!).
   - Outputs:
     - `expert_table` (`struct Expert { uint gate, up, down, slot, input_row; }` — **20-byte struct already used by `qwen4_moe_batched_gate_up_swiglu.comp`!** Set `input_row = token`, `slot = gpu_slot_idx`).
     - `dispatches[chunks * 6]` (`VkDispatchIndirectCommand` pairs for `gate_up` and `down`, `groupCountY = chunk_entries`).
     - `combine_routes[M * top_k]` (`{ float weight; uint output_index; }` — **exact same format `qwen4_moe_combine_batch.comp` already reads!** Set `output_index = 0xffffffffu` for CPU misses!).
     - `route_readback[layer]` (compact list of `(token, expert_id, weight)` for CPU misses only, plus `cpu_count` and `valid` flag).
   - **Bonus (expert dedup across M on CPU)**: host still runs `qwen4_batch_routes_build` (or bucket-sorts only the `cpu_count` misses from `route_readback`, skipping all GPU hits!) and runs `qwen4_moe_cpu_run_buckets` with prepared Q8_K rows.
   - **Check `combine_batch` `has_cpu_partial`**: either always pass `has_cpu_partial = 1` and zero `ffn_read_b` when `cpu_count == 0`, OR write `cpu_count` into a device buffer read by `qwen4_moe_combine_batch.comp` (1-line change in `combine_batch` — even cleaner!).
2. **`src/model/qwen4_vk_verify_graph.odin`**:
   - Per layer `0 ..< 40`:
     - `route[layer]`: combine(L-1) + post(L-1) + dense(L) + router(L) + `qwen4_moe_plan_batch(L)` + copy `ffn_mixed_b → ffn_read_b` + `cmd_barrier_host_read`.
     - `experts[layer]`: `cmd_barrier_compute_to_indirect` + shared expert (`sh_gate`/`sh_up`/`swiglu`/`sh_down`) + indirect `qwen4_vk_hybrid_record_batched_gate_up` + barrier + indirect `qwen4_vk_hybrid_record_batched_down`.
     - **Command buffer caching**: for fixed `tokens_count` (`M`), ALL 30 GDN `route[layer]` (when `snap == nil` or fixed `snap.recurrent`) AND ALL 40 `experts[layer]` CBs are **100% cacheable across rounds** when `ctx.metrics == nil`! Only the 10 QSA layers (which depend on `start_pos`) and layer 0/head need re-recording per round!
   - Submit loop (identical to `qwen4_vk_decode_graph_run` lines 409-431):
     - Submit `route[layer]` (signals timeline `V`) + `experts[layer]` in one `vk.cmd_submit_reuse` call.
     - `vk.wait_timeline_semaphore(ready, V)` → wakes as soon as `route[layer] + plan` finishes while GPU is ALREADY running `experts[layer]`!
     - Run CPU misses for `layer` (bucketed by `expert_id` across all `M` tokens using `cpu.mat_mul_prepare_rows` + `qwen4_moe_cpu_run_buckets`) and copy `cpu_partial` to `ffn_read_b`.
     - After layer 39: submit `tail` (combine 39 + post 39 + head + LM head + argmax) with the **SINGLE fence wait** of the entire verify round!

**Pitfalls**:
- **`batched_table` capacity**: Verify can have up to `M * top_k = 5 * 8 = 40` GPU hits in a single chunk (vs `8` in decode). Size `expert_table` stride per chunk to `QWEN4_VK_HYBRID_BATCH_MAX_VERIFY * top_k` (40 entries per chunk, not 8!), and pass `entries_per_chunk = M * top_k` in push constants!
- **Snapshot binding (`snap_after_first`)**: When `snap != nil`, `qwen4_gdn_prefill` writes post-token-0 state to `snap.recurrent` (binding 9 of `gdn_sets`). Cache invalidation must key on `(tokens_count, snap_rec_handle, has_snap)` so switching between `M=4`, `M=3`, `M=1` or rollback snapshots never reuses stale CBs!
- **Offload buckets**: In verify (`M ≤ 5`), `QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES = 32` is never triggered (`M <= 5 < 32`), so every miss goes to CPU and every hit is resident. No offload staging needed in verify graph.
- **Guard compatibility**: `tools/guard_vk_fences.py` guards both `vkWaitForFences` AND `vkWaitSemaphores` (verified in `df82b3e`/`b5e64f7`). Keep each submit well under 100 ms.
- **No promotions during verify**: Verify runs with frozen residency (or single snapshot view for the whole round, identical to `decode_graph`), copying `residency.slab_for_expert` once at round start.

**How to measure**:
- Focused parity test: `odin test src/model -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_NAMES=model.test_qwen4_vk_hybrid_batch_verify_matches_decode_within_tolerance`
- RX 580: check `[qwen4-spec-vk]` line — expect **`fences = 1` (was 41.7)**, **`submits = 41` (was 81.7)**, `gap` cut by **~10–15 ms**, verify wall cut by **~6–12 ms**.

---

### Task 3 (P0): Matched Warm Residency Benchmark (~70% Hits) + Pick Default `K` (`K=1, 2, 3`, `K=4` ref)

**Why our previous runs showed 25.5% hits (vs W19-G3's 70–80%)**:
Look at `src/model/qwen4_spec_bench_test.odin:244-256`:
1. Even with `TERNSHIFT_TEST_QWEN4_SPEC_SEED_HEAT=1`, the harness prefills 928 tokens of `docs/qwen4_mtp_spec.md` + `src/model/qwen4_mtp_vk.odin` (with promotions ON), then **immediately freezes promotions** before decoding unrelated Python `code` / literary `prose` / `chat` suffixes — AND `~/.cache/ternshift/profiles/` has two older `.tsprof` files (`70e4f65c7a55a14b.tsprof`, `da63467064a365d3.tsprof`) that may not match the active model's shard fingerprint or prompt distribution.
2. In contrast, W19-G3 (`df82b3e`, `src/cli_bench.odin`, `docs/qwen4-decode-roofline.md`) warms residency on a real text corpus (`testdata/baselines/ppl_corpus.txt`) with an unmeasured warmup pass before the timed pass, reaching **71–80% GPU expert hits** and **25.4–26.5 tok/s** plain decode.

**Files / functions to touch**:
- `src/model/qwen4_spec_bench_test.odin`:
  - Print whether `residency_profile_loaded` succeeded (and slab fill count) so silent misses are impossible.
  - Add an optional `TERNSHIFT_TEST_QWEN4_SPEC_WARMUP_DECODE=1` mode (or match `cli_bench` style): before freezing residency for a prompt case, run one unmeasured warmup decode of that case (or warm on `ppl_corpus.txt` matching W19-G3) so BOTH plain and MTP start from the **exact same warm ~65–75% residency** (and fixed slab count, e.g. matched budget!).
- `src/model/qwen4_vk_spec.odin`: set `QWEN4_VK_SPEC_DEFAULT_DRAFT` (`K=2` vs `K=3`) strictly from the measured tok/s table across `code`/`chat`/`prose`!

**Expected result (after Tasks 1 + 2 + 3)**:
- At ~70% GPU hits:
  - Plain decode: **~25–27 tok/s** (`~37–40 ms/tok`).
  - MTP `K=2` / `K=3`: verify drops to **~36–46 ms** (M=3 / M=4), round time **~43–55 ms** for **2.3–3.0 tokens/round** → **~48–58 tok/s (`1.9–2.2×` plain!)**.
- **Important check**: Measure **1K AND 8K** warm Performance runs (plain vs winning K), plus `code`/`chat`/`prose` 1K comparison of `plain`, `mtp-k1`, `mtp-k2`, `mtp-k3`, `mtp-k4` (ref) at identical residency.

---

### Task 4 (P1 — Do ONLY If Needed After Tasks 1–3, Or As Next Speedup Wave): Selective Requantization of Dense `Q8_0 → Q6_K` (or `Q5_K`)

**Engineering analysis (bandwidth + VRAM + quality)**:
1. **Current cost of dense `Q8_0` trunk weights**: `1,897.9 MB` (8.50 bpw) across 40 layers.
   - Even at peak `170 GB/s` (after Task 1), reading `1,898 MB` has a **hard roofline floor of 11.2 ms** on BOTH plain M=1 and verify M=2..5.
   - More importantly on 8 GB RX 580, those `1,898 MB` consume **24% of total VRAM** — every 1.81 MiB saved yields **+1 resident MoE expert slab**!
2. **Selective requantization target (~1,350 MB of the 1,898 MB — ONLY large linear projections)**:
   - **Requantize**: `attn_qkv_gate` (~669 MB), `ssm_out` (~267 MB), `attn_q` (~178 MB), `attn_output` (~89 MB), `attn_k`/`attn_v` (~22 MB), `ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp` (~134 MB). Total = **~1,359 MB** (`Q8_0`).
   - **DO NOT requantize** (keep exact `Q8_0`/`F32`/`BF16`): `hc_down`, `hc_up`, `hc_down_inj` (4-stream residual mixers, amplified over 40 layers), `ssm_beta_alpha` (GDN decay scalars, 4 MB), `indexer_q/k` (sparse attention indexers), `router` (`F32`).
3. **Concrete gains**:
   - **To `Q6_K` (`6.56 bpw`)**:
     - `1,359 MB → 1,049 MB` (**−310 MB VRAM = +171 extra resident expert slabs**!).
     - Dense weight read drops **−310 MB** → **−1.8 ms GPU busy** on BOTH plain and verify, PLUS **−2 to −4 ms CPU misses** from +171 slabs!
     - **ZERO new shaders needed**: `gemv_q6_k.spv` (204.6 GB/s!), `gemm_q6_k.spv`, and `qwen4_gemv_m_q6_k_lds.spv` (174.3 GB/s!) ALREADY exist and are our fastest kernels!
     - Quality: `Q8_0 → Q6_K` on attention/FFN projections is virtually lossless (**ΔPPL < 0.01–0.02**, **KL < 0.002**, acceptance unchanged).
   - **To `Q5_K` (`5.50 bpw`)**:
     - `1,359 MB → 879 MB` (**−480 MB VRAM = +265 extra resident expert slabs**!).
     - Dense weight read drops **−480 MB** → **−2.8 ms GPU busy** + **−3 to −6 ms CPU misses**.
     - Needs a `qwen4_gemv_m_q5_k_lds.comp` (128-thread or 64-thread `SPEC_M` LDS kernel, modeled on `q6_k_lds`).
     - Quality: standard GGUF `Q5_K_M` level (**ΔPPL ~0.02–0.05**, **KL < 0.005**); must verify acceptance doesn't drop on `code`/`chat`/`prose`.
4. **Recommendation**:
   - **Implement Tasks 1–3 first** (zero quality change, biggest ms gains: −20 to −28 ms).
   - Then, if more margin above 2× is needed (or to lift BOTH plain and MTP together!), implement **load-time `Q8_0 → Q6_K`** first (behind an opt-in option, e.g. `dense_requant = .Q6_K` in `Qwen4_Vk_Hybrid_Options`, uploaded inside `qwen4_vk_hybrid_upload_trunk_weights` in `src/model/qwen4_vk_hybrid.odin:4140-4220` using a parallel CPU `quant.quantize_q6_k` pass over dequantized `Q8_0` rows — ~0.6 s load time on 8 cores, **reuses existing 174–205 GB/s Q6_K kernels!**).
   - Gate it with `test_qwen4_spec_quality_row` (teacher-forced PPL/KL) + acceptance rate comparison before enabling by default.

---

### Task 5 (P2 — Polish If Draft or GPU Experts Become Top Term After Tasks 1–3)

1. **Deduplicate resident GPU experts across `M` tokens in `qwen4_moe_plan_batch.comp` (if GPU hits reach 70–80%)**:
   - At 70–80% hit rate, `M=4..5` tokens frequently pick the same resident expert; right now `qwen4_moe_batched_gate_up_swiglu.comp` reads that expert's weights once per `(token, slot)` entry (~14 ms at 70% hit).
   - Grouping by `slab_index` in `qwen4_moe_plan_batch.comp` and running a 2–5 token batched expert kernel cuts resident expert weight reads by ~35–40% (~5 ms) — only worth doing if `gpu_exp` exceeds `cpu_exp` at 70%+ hit rate!
2. **Compact `Q4_0`/`Q4_K` 256-expert MTP bank (or `mtp_min_p` early-stop)**:
   - Currently `blk.40` caches 64/256 experts in 132 MiB VRAM (`2.76–2.94 ms/draft`, ~8.7 ms per K=3 round).
   - Adding a dynamic `mtp_min_p` threshold (e.g. `0.25–0.35`, stopping draft when top-1 probability drops) saves wasted draft tokens on low-acceptance `prose` without hurting `code`, and takes ~10 lines to tune once Tasks 1–3 are measured.
3. **Final Gates**:
   - Local: `mise run shaders && mise run check` + focused `src/vk` & `src/model` tests.
   - Colab (full `test` + `test-asan`): `bash scripts/colab/launch.sh all lfm3 --gpu=T4` (and `qwen4 --gpu=L4` if needed), **and STOP the runtime immediately after (`colab stop <session>`, verify with `colab sessions`)**.
