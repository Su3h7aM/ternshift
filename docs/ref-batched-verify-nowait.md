# Batched verify without GPU idle: reference findings for ternshift

W19-R research. No GPU run, no engine code changed. Sources read at: ternshift `11938e0`
(incl. `docs/mtp-slowdown-audit.md` W19-A, `docs/qwen4_mtp_spec.md`), llama.cpp local
`/home/su3h7am/Projects/llama.cpp` @ `808675694`, Strata local
`/home/su3h7am/Projects/Strata` @ `3c18849d1`, TensorFold local (Vulkan engine skim),
vLLM / SGLang / KTransformers / ik_llama.cpp via GitHub API (path + symbol level; full
clone only where noted), strata-gfx803 README via GitHub API.

Problem restated (W19-A, measured): Qwen4-35B-A3B UD-Q4_K_S, RX 580 8GB + Ryzen 5700X.
Verify M=1..5 = 59.5/100/122.8/145.5/176.2 ms vs 57 ms M=1 decode; commit replays
accepted tokens (15.6/29.8/42.2 ms at K=2/3/4); 81 blocking fences/token in verify,
41 in decode; per-layer host round trip (readback → host route → record → submit →
wait) ≈16 ms/token of GPU idle. Rule: GPU never waits — either working or released.

## 0. Headline: every reference builds ONE graph per window and submits it whole

llama.cpp: the whole model graph (all layers, all M tokens) is one `ggml_cgraph`;
`sched_compute_splits` (`ggml/src/ggml-backend.cpp:2295`) loops splits calling
`ggml_backend_graph_compute_async` (`:2317`, `:2329`) — never `synchronize` between
splits except to protect reused buffers (`:2297-2302`). The Vulkan backend records
all nodes into command buffers and only submits in batches to overlap host recording
with GPU execution (`ggml-vulkan.cpp:16567` "Submit after enough work has accumulated,
to overlap CPU cmdbuffer generation with GPU execution"; GCN cap `flops_cap =
500'000'000 * shader_core_count` at `:16580`, ~18 submits for 36 CUs — sized so a
submit batch never trips the driver timeout, not one fence per layer).
Strata: same shape, stronger — one captured CUDA/HIP graph per window width T
(`exec_[2][kVerifyLongT+1]`, `engine/include/strata/core/verify.hpp:800`), commit is
its own captured graph (`capture_commit` `src/core/verify.cpp:4388`, launched at
`:5893`ff). vLLM/SGLang: CUDA-graph runners per batch shape (SGLang
`FrozenKVMTPDraftWorker`/`eagle_draft_cuda_graph_runner.py`, eagle megakernel
`eagle_megakernel.py`).

**Ternshift change:** the verify window must become one recorded command buffer per
(layer-chunk, M) submitted without intermediate `cmd_wait_reuse`
(`src/vk/command.odin:344`), fences only at window end (+ one mid-window fence only
where the Polaris timeout budget forces it, cf. llama.cpp GCN flop cap above).
Pre-record per (layer, M) once — descriptors are static (W19-A Q3.4). Expected gain:
removes the doubled fence round trip in `qwen4_hybrid_batch_run_chunk`
(`src/model/qwen4_vk_hybrid_batch.odin:3395`, waits at `:3527/:3530` and `:3314` per W19-A):
81→~2 fences/window, ≈4–8 ms/verify (W19-A fix 5), and the same pre-record helps
plain decode's 41 fences.

## 1. llama.cpp Vulkan small-batch matmul: one weight read, N columns

### 1a. `mul_mat_vec` with `batch_n` (dense trunk, M=2..8)

Dispatch gate (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:8698`): `dst->ne[1] <=
ggml_vk_mul_mat_vec_max_cols(device)` where the cap is 8 (`mul_mat_vec_max_cols = 8`,
`ggml-vulkan-types.h:394`; 4 only with coopmat2 narrow tiles, `:1744-1745`).
Inside `ggml_vk_mul_mat_vec_q_f16` (`:7932`): when `ne11 > 1` it sets `batch_n`
(`:7965`), and then the weight stride is **0** (`:8105` `stride_batch_x = batch_n ?
0 : ...`) while B/D strides become per-column (`:8106-8107`). One dispatch, groups =
output rows (`:8120`ff). The shader (`vulkan-shaders/mul_mat_vec.comp:16` `load_b`,
`:77`ff `iter`) loads each activation vec4 once (`bv0/bv1`), dequantizes each weight
block once, and accumulates `temp[j][n]` for all NUM_COLS×NUM_ROWS in registers.
Types covered include Q8_0, IQ4_XS, Q4_K, Q5_K, Q6_K, BF16 (`:6599`ff
`ggml_vk_get_dequantize_mul_mat_vec`, pipeline picked by `num_cols-1` at `:6680-6683`;
Q8_1-quantized activations when integer dot is available, else F32/F16 path).
Above 8 cols it falls to tiled `mul_mat` (`:8704`) — never a per-token loop.

**Ternshift change:** this is exactly W19-A fix 2, but llama.cpp proves the missing
types are free: add `gemv_m_q8_0.comp`, `gemv_m_bf16.comp`, `gemv_m_iq4_xs.comp`
mirroring `lfm3_gemv_m_q{4,5,6}_k.comp` lane-split (bitwise = GEMV, already proven by
`lfm3_vk_gemv_m_parity_test.odin`), extend `qwen4_hybrid_batch_gemv_m_capable`
(`src/model/qwen4_vk_hybrid_batch.odin:1728`, currently returns false for `.F32,.BF16,.Q8_0,.IQ4_XS`
at `:1744`) and `qwen4_hybrid_batch_use_batched_mat` (`:1808`). Kills the per-token
loops in `qwen4_hybrid_batch_project` (`:1846`/`:1862`), premix, shared expert
(`record_shared :2864`), router (`record_route :2850`). Expected gain ≈10 ms per
extra verify token (W19-A 1a: (M−1)×1.95 GB @197 GB/s); ~40 ms at M=5. Note: ternshift
already has tiled `qwen4_gemm_{q8_0,bf16,iq4_xs}.comp` for prefill — the gap is only
the small-M GEMV-M variants.

### 1b. `mul_mat_vec_id` (routed experts, any bucket size)

Gate (`ggml-vulkan.cpp:9316`): `ids->ne[1] <= 8 && quantized(src0)` → vec-id path.
`ggml_vk_mul_mat_vec_id_q_f16` (`:9065`): one dispatch per `expert_i1` slice
(`:9297` loop, dispatch `:9300` with `{groups_x, nei0, groups_z}`), ids read in-shader
(`mul_mat_vec_base.glsl:56` `get_offsets`: `expert = data_ids[...]`; −1 id = skip,
zeroed result). Same shader family serves Q8_0/IQ4_XS/Q4_K/Q5_K/Q6_K (`:6686`ff,
`:9115-9120`). No gather/scatter copies, no host bucketing: the router writes ids,
the kernel indexes weights directly. Strata note: their exact-multi-column layout
keeps ncols>1 bitwise equal to ncols==1 (`engine/include/strata/kernels/native_mmvq.hpp:16-30`
`native_mmvq_set_multi_exact`) — same trick ternshift's GEMV lane split uses.

**Ternshift change:** W19-A fix 3. Extend `shaders/qwen4_moe_batched_gate_up_swiglu.comp`
+ `qwen4_moe_batched_down.comp` with a per-entry input-row index (token,slot)→row, and
drive verify through `qwen4_hybrid_record_gpu_experts_batched`
(`qwen4_vk_hybrid.odin:1594`, currently decode-only, chosen at `:1719`) instead of
`qwen4_hybrid_batch_record_gpu_bucket` (`src/model/qwen4_vk_hybrid_batch.odin:2573`, loop `:3157`):
one gate/up/SwiGLU + one down dispatch per layer over all resident (token,expert)
entries, no gather/scatter. Expected gain ≈5–12 ms per extra token, 20–45 ms at M=5
(W19-A 1b). The IQ4_XS gate/up gap disappears because the batched shader already
handles IQ4_XS in decode.

## 2. llama.cpp graph submission & scheduler: async splits, events, CPU overlap

- `llama_context::graph_compute` (`src/llama-context.cpp:3177`) calls
  `ggml_backend_sched_graph_compute_async` and returns; synchronization happens once
  at output readback (`:936-941` `synchronize()`, async tensor gets at
  `:2001/:2019/:2559` — logits/h_nextn copied async, host waits only before consuming).
- Scheduler (`ggml/src/ggml-backend.cpp:2554` `sched_graph_compute_async` →
  `ggml_backend_sched_compute_splits :2295`): splits run back-to-back async; cross-
  backend deps use events (`:2367` record after each split, `:2298` wait only when
  buffers are reused and split has no inputs); pipeline parallelism (`parallel=true`)
  keeps 4 rotating buffer copies (`GGML_SCHED_MAX_COPIES=4 :1183`, `cur_copy :1229`,
  events `[backend][copy] :1231`) so split N+1 records while split N still runs.
  Prefetch of next split's inputs overlaps current compute (`:2243`ff,
  `prefetch_events`). CPU threadpool is paused only while other backends wrap up
  (`llama-context.cpp:3182`), i.e. CPU experts compute *during* GPU splits.
- CPU/GPU MoE split is a **placement** decision, not a runtime route: `--n-cpu-moe N`
  keeps first N layers' experts on CPU (`common/arg.cpp:2754`), sched splits the
  graph there, CPU split computes while GPU splits run. The newer MoE cache
  (`src/llama-moe-cache.cpp:358`ff, `--moe-cache-cpu-share` `arg.cpp:2774`) goes
  further: misses split between upload-to-GPU and compute-on-CPU by a fractional
  share (`l.cpu_experts`/`cpu_map :359`, plan at `:914`), zero slots let the device
  skip CPU experts (`n_zero :486`) — no host round trip per layer in the graph
  itself; the cache copy callback (`llama-context.cpp:3195` `sched_copy_experts`)
  uploads only used experts, grouped consecutively (`:3262`).

**Ternshift change:** two steps. (a) Cheap: overlap by recording-ahead — while the
CPU tier runs layer L experts (`qwen4_moe_cpu_run_decode`/buckets), the host records
and submits layer L+1 dense into a *second* command buffer (ternshift decode already
records combine+next-dense in one submission, `qwen4_vk_hybrid.odin:2458-2522` per
W19-A; verify does not). Move verify onto that structure: one fence per layer via
events/timeline, CPU tier launched before the GPU wait. (b) Structural (the 16 ms):
GPU-side residency table + indirect dispatch so the host never readbacks routes per
layer (W19-A fix 6): slab table on device, `qwen4_moe_route.comp` writes ids+slots,
batched expert shader reads them; host reads back only the compact CPU-miss list
once per *window* (not per layer). Strata does exactly this with doorbells (§3).
Expected gain: most of the ≈16 ms/token host gap in both decode and verify; verify
also drops 81→41 fences even before step (b).

## 3. Strata (local @3c18849d1): the no-wait design ternshift should copy

Strata is the closest reference — same model family (Qwen4-35B-A3B), same hybrid
problem, and it runs on this exact card via strata-gfx803 (§5).

- **One captured graph per window width.** `Verifier::run(T,...)`
  (`engine/src/core/verify.cpp:4828`) launches a pre-captured graph; header contract
  (`include/strata/core/verify.hpp:3-20`): "T tokens go through all layers in ONE
  captured graph… dense weights read ONCE for T tokens and the union of the T tokens'
  missed experts on the CPU (1.75×/2.4×/3.05× for T=2/3/4)". Commit is a separate
  captured graph (`capture_commit :4388`, `commit_exec_`), async option:
  `set_commit_async` — "the next window follows it on the same stream and the drafter
  reads nothing it writes, so it overlaps the draft" (`verify.hpp`, commit section;
  `wait_commit()` only before host/state reads).
- **Doorbell, not fence-per-layer.** Per layer the GPU publishes token rows to mapped
  host memory (`doorbell_publish` `verify.cpp:3483`, `_res` variant `:3487` reading
  the device residency table), then **spins** on mapped flags (`wait_flag_ge`
  `:3683`, `wait_flag_ge_or :3700`) while the host CPU pool computes misses and
  stamps the plan (`m_flagA_/m_flagB_`). The host never blocks the GPU with a round
  trip; GPU work and CPU pool overlap *inside* the window. Zero-doorbell variant
  when all experts resident: plan comes from the device table alone (`:676`ff).
  Bounded wait + release path exists (`release_gpu_waits`, `#267`) — the "or
  released" half of ternshift's rule.
- **Commit without replay (mostly).** State contract (`verify.hpp:11-17`): window
  appends K/V+indexer for all T, GDN state untouched; `commit(n_keep)` advances GDN
  conv+recurrent by replaying only the kept tokens from stored window inputs,
  restores indexer tail from snapshot, PLE from snapshot. Replay is GDN-only over
  stored k/v/β/g — not a full forward.
- **Cost-model gating.** `include/strata/spec/controller.hpp`: chooses k∈{none,
  lookup, MTP} maximizing E[tokens]/T(step) with measured dense_ratio/distinct_ratio
  tables; keeps k=0 unless best beats plain decode by ≥5%. Strata-gfx803 measured
  MTP on RX 580: 24.8–28.8 tok/s vs 20–21 plain (§5) — i.e. verify there *is* ~flat.

**Ternshift change:** (a) pre-recorded per-(layer,M) command buffers approach (b)
in Vulkan terms, doorbells = host-mapped ring buffer: GPU writes route ids + miss
list to mapped memory, host CPU tier consumes and writes partials back to mapped
memory, next dispatch waits on a mapped sequence word (spin with bounded timeout →
release). Bounded spin is acceptable on Polaris only with the Strata-style release
valve (raise past ring on timeout). Vulkan has no cooperative spin guarantee —
prefer event/timeline-semaphore chaining where possible and keep spins short
(CPU tier itself is the wait). Expected gain: the single largest item — removes
≈16 ms/token host latency (decode) and its doubled verify twin; W19-A floor table
assumes this overlap.

## 4. Recurrent-state rollback: snapshots vs replay (llama.cpp, vLLM, SGLang)

Ternshift today: verify writes state in place; commit restores `snap_after_first`
(`src/model/qwen4_vk_hybrid_batch.odin:206`, saved `:3893`) then `qwen4_hybrid_replay_tokens`
(`:4293`, called `:4382/:4393`) replays accepted tokens through full `forward_token`
(~57 ms each — the 15.6/29.8/42.2 ms commit costs).

References offer two mechanisms, both cheaper than full replay:

1. **Per-position snapshots (llama.cpp).** `n_rs_seq` (`include/llama.h:382`,
   wired `src/llama-context.cpp:186`, auto-set to `draft.n_max` for MTP/EAGLE/DFlash
   in `common/common.h:418` `need_n_rs_seq()`): recurrent tensors widened to
   `1+n_rs_seq` planes (`src/llama-memory-recurrent.h:75`), per-seq rollback index
   `rs_idx` (`:78`), `s_copy()` (`llama-memory-recurrent.cpp:1604`ff) returns the
   snapshot plane offset for the ubatch; a ubatch of n≤n_rs_seq+1 tokens writes
   snapshots 0..n−1 (state after each token, `rs_max` `:99`). Commit after partial
   acceptance = set index + seq_rm past the prefix — **zero recompute**. KV side:
   `llama_kv_cache::seq_cp/seq_rm` (`src/llama-kv-cache.cpp:494`, `:549` full-buffer
   only) shares cells; rejected positions are simply overwritten next round.
   GDN ops read the right plane in-graph (snapshot gather is an input tensor, not a
   host copy).
2. **Replay-from-stored-inputs (llama.cpp `rs_replay` for GDN/Qwen4Exp; vLLM
   ReplaySSM; Strata commit).** `llama-context.cpp:193-199`: for QWEN35/QWEN35MOE/
   QWEN4EXP etc., instead of snapshots the GDN op keeps one state plane + the last
   ubatch's k/v/g/β inputs (`spk/spv/spgb` tensors,
   `llama-memory-recurrent.h:127`) and replays the accepted prefix inside the next
   graph (`llm_graph_input_rs::set_input_rep` `src/llama-graph.cpp:583`, rep cols
   `:588`; conv history window handling `:595`). vLLM: `use_replayssm`
   (`qwen_gdn_linear_attn.py:1108`, `GDN_MAX_BUFFER_LEN=32` `replayssm_config.py`)
   buffers inputs in a ring and replays skipped tokens in-kernel; spec decode uses
   the fused Triton path (`enable_fused_gdn_spec_decode :1101`). vLLM checkpoints
   for prefill/prefix-cache are a third mechanism (`mamba/checkpoint.py`
   `MambaPrefillCheckpointExporter`) — per-chunk state rows, not needed here.
   Speculative draft-side: llama.cpp MTP driver (`common/speculative.cpp:1925`)
   keeps verify h-rows on device (`dev_rows :1962`, `llama_set_embeddings_nextn_dev`)
   so drafting starts without host round trips; draft KV rollback is
   `llama_memory_seq_rm(mem_dft, seq, pos0, -1)` (`:2294-2301`).

**Ternshift change (pick 1, fall back to 2):** write GDN recurrent+conv state after
*each* window token into M planes (generalize the existing `snap_after_first` copy
`:2047` per W19-A to every token; 2 MiB/layer/slot copy on device, no host trip),
plus PLE conv per position; commit = select plane `accepted` + restore `res_hc`
from `h_rows[a]` (already read back, `qwen4_hybrid_batch_res_read_plan :432`).
KV/indexer cells past prefix need no rollback (overwritten). Deletes
`qwen4_hybrid_replay_tokens` from the commit path. Expected gain: commit
15.6/29.8/42.2 ms → ~1 ms at K=2/3/4 (W19-A fix 1). If VRAM for planes is too tight,
use mechanism 2: keep per-token k/v/β/g from the GDN trunk dispatch and re-advance
state from the post-token-0 image with a GDN-only kernel (~63 MB traffic, ≈0.6 ms)
— Strata/llama.cpp both prove this is enough.

## 5. strata-gfx803: proof on the same card (RX 580 8GB)

`github.com/vramcalculator/strata-gfx803` README (measured, i5-6600/16GB, RX 580):
Strata (HIP via gfx906 compat retargeted to gfx803) Qwen4-35B-A3B: **20.5–21.2 tok/s
plain decode, 24.8–28.8 tok/s with blk.40 MTP** (`--spec 3 --spec-min-p 0.5`);
llama.cpp Vulkan on same machine/file: 11.9–13.9 tok/s. Fixes needed were build-level
(ROCm accepting gfx803, arena pinning), not algorithmic. Takeaway for ternshift:
~21 tok/s (47 ms/token) plain and ~1.2–1.3× from MTP are achievable on Polaris with
the §3 design; ternshift's current 57 ms decode / 118–190 ms verify gap is structure,
not silicon. (Caveat: Strata there is HIP/CUDA-API, ternshift is Vulkan; the window/
doorbell/commit structure ports, kernel-for-kernel numbers do not.)

## 6. vLLM / SGLang MTP notes (CUDA-graph discipline)

- vLLM: MTP via `--speculative-config '{"method":"mtp",num_speculative_tokens:…}'`
  (`docs/features/speculative_decoding/mtp.md`); GDN spec decode = fused kernels +
  ReplaySSM rings (§4); whole step captured (compilation/CUDA graphs), no host sync
  in the step. Qwen3-Next-80B MTP configs exist in their eval suite — same hybrid
  family, irrelevant hardware (datacenter), relevant discipline only.
- SGLang: dedicated graph runners per role — `frozen_kv_mtp_cuda_graph_runner.py`
  (frozen target KV for the recurrent draft loop; static capture width bucketed via
  `get_batch_sizes_to_capture`), `eagle_draft_cuda_graph_runner.py`,
  `eagle_megakernel.py` (draft+extend fused into megakernel entries). Draft
  checkpointing for recurrent state is via tracked indices/ring copies
  (`draft_checkpoint.py` `refresh_track_indices`) — copy-on-accept, not replay.

**Ternshift change:** adopt SGLang's bucketing: capture/record verify graphs only for
M ∈ {2,3,4,5} (ternshift's draft policy cap), pad smaller windows up to the bucket —
Polaris has no capture API, so "capture" = pre-recorded command buffers with
push-constant M. Zero host sync between draft and verify except the argmax read.

## 7. KTransformers / ik_llama.cpp: CPU experts without GPU stalls

- **KTransformers kt-kernel** (`github.com/kvcache-ai/KTransformers`, `kt-kernel/`):
  CPU-GPU expert placement is static + optionally dynamic (`--kt-num-gpu-experts`,
  `--kt-expert-placement-strategy uniform|frequency|…`, `--kt-enable-dynamic-expert-update`);
  the overlap primitive is stream-ordered async submission:
  `cpuinfer.h:89` `submit_with_cuda_stream` enqueues CPU work via
  `cudaLaunchHostFunc` **on the GPU stream** (so it runs in stream order, after prior
  GPU work, without host sync), `sync_with_cuda_stream :116` waits with a pending
  allowance. API mirrors it: `submit_forward(...)` … `sync_forward(...)`
  (`kt-kernel/README.md:592-595`), plus `set_capture_batch_sizes([1,2,4,8,16])` for
  graph capture per batch size. Lesson: CPU expert work must be *enqueued in GPU
  stream order*, not launched from a host thread that fences.
- **ik_llama.cpp** (`github.com/ikawrakow/ik_llama.cpp`): llama.cpp fork whose MoE
  wins are CPU-threadpool + quant-kernel level (I-deepseek etc.); no separate
  no-wait architecture beyond llama.cpp's scheduler (§2). Not a distinct pattern for
  ternshift; skip.
- **llama.cpp MoE cache cpu_share** (§2, `llama-moe-cache.cpp:914`): fractional
  miss-split computed on CPU *inside the sched split* — the graph itself contains a
  CPU split; GPU splits before/after it already enqueued. This is the scheduler-level
  version of kt-kernel's stream-ordered host funcs.

**Ternshift change:** Vulkan analogue of `cudaLaunchHostFunc`: none — instead record
the CPU-tier dependency as a timeline semaphore signaled by the host *after* computing
misses into mapped memory, with the combine dispatch waiting on it; host computes
misses **while dense GPU work runs** (record first, submit dense, then compute CPU,
then submit combine — ternshift decode already chains combine+next-dense this way at
`qwen4_vk_hybrid.odin:2458`; verify must too). Expected gain: CPU-tier time (9.7–15 ms/token)
overlaps dense GPU time instead of serializing; combined with §2b this is most of the
remaining verify excess after fixes 1–3 (W19-A floor: M=4 ≈48 ms vs 145–168 today).

## 8. Ranked change list for ternshift (consolidated)

| # | Change | Where | Reference pattern | Expected gain |
|---|---|---|---|---|
| R1 | `gemv_m_{q8_0,bf16,iq4_xs}` shaders; extend `gemv_m_capable` | `shaders/lfm3_gemv_m_*.comp`, `src/model/qwen4_vk_hybrid_batch.odin:1728/:1744`, `:1808`, `:1846` | llama.cpp `mul_mat_vec` batch_n (§1a) | ~10 ms/extra token; ~40 ms @M=5 |
| R2 | Verify experts via batched shaders + per-entry row index | `qwen4_hybrid_batch_record_gpu_bucket :2573` → `qwen4_vk_hybrid.odin:1594` batched path; `shaders/qwen4_moe_batched_*.comp` | llama.cpp `mul_mat_vec_id` (§1b) | 5–12 ms/extra token; 20–45 ms @M=5 |
| R3 | Per-position GDN/PLE state planes; commit = select plane, no replay | GDN record in `src/model/qwen4_vk_hybrid_batch.odin:2047` area; delete replay at `:4293/:4382/:4393` | llama.cpp `n_rs_seq` snapshots / `rs_replay` (§4); Strata commit (§3) | commit 15.6–42.2 ms → ~1 ms |
| R4 | One pre-recorded command buffer per window; fences only at end | `qwen4_hybrid_batch_run_chunk :3395`; `src/vk/command.odin:344` | llama.cpp graph_compute async + GCN submit cap (§0,§2); Strata captured windows (§3) | 81→~2 fences; 4–8 ms/verify; helps decode too |
| R5 | Doorbell/mapped miss-list: GPU routes, host computes misses in parallel, combine waits on mapped flag/semaphore | `qwen4_hybrid_moe_begin :1942`, route plan; new mapped ring in `src/vk/` | Strata doorbells (§3); kt-kernel stream-ordered submit (§7) | most of ~16 ms/token host gap, decode+verify |
| R6 | CPU tier enqueued before GPU wait; next-layer dense recorded during CPU tier | verify path mirroring `qwen4_vk_hybrid.odin:2458-2522` | llama.cpp sched splits + pipeline copies (§2) | CPU tier overlaps dense; several ms/token |
| R7 | Land grouped CPU buckets for verify (distinct expert once/window) | W19-M `986eead` design; `qwen4_moe_cpu_run_decode` call sites | Strata union-of-misses cost (§3) | few ms @M≥3 |
| R8 | Cost-model draft gate (k chosen by measured accept/verify cost; k=0 default when losing) | `qwen4_spec.odin` gate | Strata `spec/controller.hpp` (§3) | stops K=3–4 losses now; enables auto-retune later |
| R9 | Faster CPU expert kernel (26→~40 GB/s) + more slabs | `src/model/qwen4_moe_cpu_fast.odin` | — (local roofline) | ~5 ms/token decode, ~M×5 ms verify |

Physical floor (unchanged): CPU-tier expert bytes scale ~linearly with M (208/token,
393 MB @26 GB/s). Fixes R1–R3+R4/R6 take M=4 verify from 145–168 ms toward the
~48–63 ms floor; R5 additionally lifts plain decode. Projected MTP gain at measured
acceptance (53/27/13/5%): ~1.2–1.4× (W19-A); 2× needs residency ≫35% or ~2 accepted
drafts/round. Strata-gfx803's measured 1.2–1.3× on the same card (§5) corroborates.

## Sources

- llama.cpp local @808675694: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (mul_mat_vec
  :7932/:8698, mul_mat_vec_id :9065/:9316, graph_compute :16489/:16567),
  `ggml-vulkan-types.h:394`, `vulkan-shaders/mul_mat_vec{,_base}.comp/.glsl`,
  `ggml/src/ggml-backend.cpp` (sched :2295/:2554, copies :1183),
  `src/llama-context.cpp` (:186 n_rs_seq, :193 rs_replay, :3177 graph_compute,
  :3195 sched_copy_experts), `src/llama-memory-recurrent.{h,cpp}` (:75/:99/:305/:1604),
  `src/llama-moe-cache.cpp` (:358/:486/:914), `src/llama-graph.cpp` (:583 rs_rep),
  `common/speculative.cpp` (:1925 draft-mtp, :2294 seq_rm), `common/common.h:418`,
  `common/arg.cpp:2754/:2774`.
- Strata local @3c18849d1: `engine/include/strata/core/verify.hpp` (:3-20 contract,
  :800 graphs), `engine/src/core/verify.cpp` (:3483 doorbell, :3683 wait_flag,
  :4388 capture_commit, :4828 run, :5893 commit),
  `engine/include/strata/kernels/native_mmvq.hpp:16`, `engine/include/strata/spec/controller.hpp`.
- strata-gfx803: https://github.com/vramcalculator/strata-gfx803 (README numbers).
- vLLM (GitHub API, main): `vllm/model_executor/layers/mamba/checkpoint.py`,
  `.../mamba/gdn/qwen_gdn_linear_attn.py` (:1101/:1108), `.../ops/replayssm_config.py`,
  `docs/features/speculative_decoding/mtp.md`.
- SGLang (GitHub API, main): `python/sglang/srt/speculative/frozen_kv_mtp_cuda_graph_runner.py`,
  `eagle_megakernel.py`, `draft_checkpoint.py`.
- KTransformers (GitHub API, main): `kt-kernel/cpu_backend/cpuinfer.h:89/:116`,
  `kt-kernel/README.md:592`, `doc/en/kt-kernel/experts-sched-Tutorial.md`.
  ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp (no distinct pattern found).
- TensorFold local (skim): `engines/vulkan_tf/` — Vulkan speculative (DFlash2/
  DSpark) exists but targets RDNA2+; patterns (indirect dispatch bucketed MoE,
  lockstep absorb/draft overlap) noted, nothing directly portable to Polaris GEMV-M.
  Low priority for ternshift.
