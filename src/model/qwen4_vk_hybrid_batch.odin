package model

import "../tracy"
import "core:math"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// Batched Qwen4 prefill, speculative verify and rollback for the hybrid
// Vulkan executor (QW4-I3).
//
// One chunk of up to `QWEN4_VK_HYBRID_BATCH_MAX_TOKENS` tokens runs the whole
// layer stack token-parallel:
//   - every dense projection is a GEMM over token-major activations, or the single-token GEMV
//     copied row by row when the batched pipeline is unavailable;
//   - layer 1 PLE uses the offset-sorted deduplicated fetch of
//     `qwen4_ple_batch.odin` plus `ple.bento`;
//   - the 30 GDN layers use `gdn_prefill` (three dispatches per layer over the
//     whole prompt) or `gdn_verify` for windows of at most `MAX_VERIFY` tokens.
//     The 10 QSA layers use `attn_qsa`;
//   - hyper-connection pre-mixes run fused dual per-stream RMSNorm
//     (`hc_rows` operation 6 with workgroup Y as token), down/up
//     GEMMs and one token-axis `hc` operation-5 stream mix dispatch
//     per mixer. `hc_fused` is used only for post-mix inject and
//     expand, never for pre-mix;
//   - MoE routes on the GPU when the Q8_0 tables fit and on the host otherwise.
//     It buckets by counting sort (`qwen4_batch_routes.odin`), runs VRAM-hit buckets as
//     grouped GEMMs on the GPU (single-token buckets through the same GEMM
//     with one token) plus the shared expert as a GEMM. A miss bucket large
//     enough for the active policy (at least
//     `QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES` entries without a dedicated
//     transfer queue, fewer with one) is staged into
//     the offload scratch slab and takes the same grouped GEMMs, so only the
//     small misses are left for `qwen4_moe_cpu_run_buckets` to stream on the
//     CPU beside the GPU submission. A GPU combine preserves each token's
//     route-slot order and writes the persistent layer output. Prefill can
//     promote experts, staging their weights for the GPU expert submission.
//
// `qwen4_vk_hybrid_verify_batch` uses the token-parallel trunk by default.
// Verification preserves M=1 arithmetic order in the MoE combine and
// shared-gate GEMV. The GDN decode shader uses a different reduction order.
// The M=1, M=3 and M=5 parity fixture allows 1e-5 absolute error in logits
// and residuals relative to sequential decode.
// If the GPU trunk is unavailable, verification falls back to per-token
// decode. Rollback restores the captured state byte for byte. A snapshot
// copies the recurrent matrices, GDN convolution histories and the PLE
// convolution history (device-to-device, plus a host mirror and the PLE
// token history). GPU commit restores the first recurrent image, advances
// GDN over saved projections, and selects the accepted PLE and residual rows.
// With a generic base snapshot the commit replays the accepted tokens.
// Continuation overwrites KV/indexer cells beyond the accepted prefix.

// QWEN4_VK_HYBRID_BATCH_MAX_TOKENS bounds every prefill chunk; the executor
// sizes its scratch for `qwen4_vk_hybrid_batch_chunk_tokens`, chosen by the
// VRAM budget. A larger chunk gives each routed expert more rows per
// grouped GEMM and streams each missed expert once for more tokens, at the
// cost of token-major scratch that grows linearly and comes out of the expert
// slabs. Measured on the RX 580 with GSQ-RCO at 2K: 512 → 2048 rows took
// prefill from 135.7 to 210 tok/s for 1.8% decode (hit rate 95.9 → 94.7%).
QWEN4_VK_HYBRID_BATCH_MAX_TOKENS :: 2048

// QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS keeps the scratch small when the VRAM
// budget is small, and leaves the VRAM to expert slabs.
QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS :: 512

qwen4_vk_hybrid_tight_vram :: proc(budget: u64) -> bool {
	return budget > 0 && budget < (5 << 30)
}

qwen4_vk_hybrid_batch_chunk_tokens :: proc(budget: u64 = 0) -> int {
	return QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS if qwen4_vk_hybrid_tight_vram(budget) else QWEN4_VK_HYBRID_BATCH_MAX_TOKENS
}

// qwen4_vk_hybrid_prefill_chunk is the largest batch a caller should hand to
// `qwen4_vk_hybrid_forward_batch` on this executor.
qwen4_vk_hybrid_prefill_chunk :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> int {
	if qwen4_vk_hybrid_tight_vram(executor.plan_budget_bytes) &&
	   len(executor.slabs) > 0 {
		switch os.get_env("TERNSHIFT_QWEN4_PREFILL_BORROW", context.temp_allocator) {
		case "1":    return 1024
		case "2048": return 2048
		}
	}
	return qwen4_vk_hybrid_resident_chunk(executor)
}

qwen4_vk_hybrid_resident_chunk :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> int {
	// Buffers were sized for this at load; a budget that moves must not change it.
	if executor.resident_tokens > 0 {
		return executor.resident_tokens
	}
	return qwen4_vk_hybrid_batch_chunk_tokens(executor.plan_budget_bytes)
}

// qwen4_vk_hybrid_batch_rows is how many rows the batch workspace holds now.
@(private)
qwen4_vk_hybrid_batch_rows :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> int {
	return executor.batch_tokens if executor.batch_tokens > 0 else qwen4_vk_hybrid_resident_chunk(executor)
}

// qwen4_vk_hybrid_batch_resize sizes the batch workspace for a forward of
// `tokens` rows. A long prompt needs the full one, about 500 MiB more than the
// small one, which holds a verify window or a short turn of an agent. The experts
// get the difference during decode, where long contexts leave them little VRAM.
@(private)
qwen4_vk_hybrid_batch_resize :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, tokens: int) -> Qwen4_Vk_Hybrid_Error {
	full := qwen4_vk_hybrid_resident_chunk(executor)
	rows := full if tokens > QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS else min(full, QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS)
	before := qwen4_vk_hybrid_batch_rows(executor)
	if rows == before || len(executor.sparse_slabs) == 0 || executor.slab_limit_pinned || !executor.trunk_bind.bound {
		return .None
	}
	qwen4_vk_hybrid_wait_pending(executor) or_return
	qwen4_vk_hybrid_drain_promotions(executor) or_return
	if executor.batch != nil {
		qwen4_vk_hybrid_batch_wait_pending(executor) or_return
		qwen4_vk_hybrid_batch_destroy(executor)
	}
	manager := &executor.residency
	planned := qwen4_vk_hybrid_batch_device_bytes_at(executor, before)
	executor.batch_tokens = rows
	manager.dense_bytes = manager.dense_bytes - min(manager.dense_bytes, planned) + qwen4_vk_hybrid_batch_device_bytes_at(executor, rows)
	manager.kv_ssm_bytes = qwen4_kv_plan_bytes(executor, executor.trunk_bind.max_seq)
	return qwen4_vram_fit(executor)
}

// The work of the first prefill chunk. At low priority the chunk starts small
// and grows while the submissions stay below their target. This work is 256 tokens
// of Qwen4-35B-A3B: the longest submission takes 3.8 ms (Q3_K_XXS) to 5.1 ms (FITQ2)
// on an RX 580, against a target of 16 ms.
@(private)
QWEN4_PREFILL_WORK_LOW :: u64(6) << 30
@(private)
QWEN4_PREFILL_WORK_HIGH :: (u64(1) << 34) * QWEN4_VK_HYBRID_BATCH_MAX_TOKENS / 512

// Initial row-cost budgets of one sliced QSA prefill submission. The cost of a
// row at `visible` positions is its attended positions plus the cost of its index
// pools (scoring and selection, see `qwen4_vk_hybrid_qsa_row_cost`). On the
// RX 580 one unit is about 16 ns, so these start near 24 ms (high priority)
// and 8 ms (low); measured submission times then scale them per prompt.
@(private)
QWEN4_QSA_SLICE_WORK_HIGH :: u64(1_500_000)
@(private)
QWEN4_QSA_SLICE_WORK_LOW :: u64(500_000)

// qwen4_vk_hybrid_qsa_row_cost is the relative QSA prefill cost of one row
// that sees `visible` positions. With `lane_score`, one pool costs about 1.6 ns
// on the RX 580: 0.9 for `qsa_score` and 0.7 for the selection.
@(private)
qwen4_vk_hybrid_qsa_row_cost :: proc(visible, kpool: int, lane_score := false) -> u64 {
	attended := min(visible, cpu.QWEN4_QSA_TOP_K + kpool)
	pools := visible > cpu.QWEN4_QSA_TOP_K ? visible / max(kpool, 1) : 0
	return u64(max(attended + (pools/8 if lane_score else 2*pools), 1))
}

// qwen4_vk_hybrid_qsa_slice_rows splits the position-dependent QSA ops of a
// chunk into token slices whose cost fits `work`, priced at the chunk's last
// (most expensive) row. It returns at least one row.
@(private)
qwen4_vk_hybrid_qsa_slice_rows :: proc(work: u64, pos, tokens, kpool: int, lane_score := false) -> int {
	cost := qwen4_vk_hybrid_qsa_row_cost(pos+tokens, kpool, lane_score)
	return clamp(int(work/cost), 1, max(tokens, 1))
}

// qwen4_vk_hybrid_qsa_slice_observe scales the QSA slice budget by the
// longest submission: down when it passed the policy target, up by a
// quarter (to twice the seed) when it used under half of it.
@(private)
qwen4_vk_hybrid_qsa_slice_observe :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, policy: vk.Submit_Policy, seed, max_gpu_ns: u64) {
	if max_gpu_ns == 0 || batch.qsa_slice_work == 0 {
		return
	}
	target := policy.target_ns * 9 / 10
	if max_gpu_ns > target {
		batch.qsa_slice_work = max(u64(1), batch.qsa_slice_work * target / max_gpu_ns * 9 / 10)
	} else if max_gpu_ns < target / 2 {
		batch.qsa_slice_work = min(batch.qsa_slice_work + batch.qsa_slice_work/4, 2*seed)
	}
}

// Adaptive submission-time guardrails for prefill at high priority. Fast
// submissions stay un-split at full throughput sizes; once a measured GPU
// timestamp exceeds the split ceiling (well below the 1 s watchdog and
// 2-10 s amdgpu ring timeout), slicing tightens automatically. Hysteresis
// keeps recovery from oscillating across layers.
@(private)
QWEN4_VK_HYBRID_ADAPTIVE_SPLIT_NS :: u64(150_000_000)
@(private)
QWEN4_VK_HYBRID_ADAPTIVE_RECOVER_NS :: u64(50_000_000)
@(private)
QWEN4_VK_HYBRID_GROUPED_MIN_MAX_TILES :: 1024
@(private)
QWEN4_VK_HYBRID_GROUPED_MIN_WAVE_ROWS :: 256

// Proactive submission caps apply from the very first chunk so high-fanout
// MoE layers, large GDN prefill chunks, and long-context QSA layers stay
// safely below the 1 s watchdog without waiting for a reactive overrun.
@(private)
QWEN4_VK_HYBRID_PROACTIVE_SPLIT_TOKENS :: 1024
@(private)
QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH :: 64
@(private)
QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_LOW :: 16
@(private)
QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_HIGH :: 4096
@(private)
QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_LOW :: 512
@(private)
QWEN4_QSA_PROACTIVE_SPLIT_POOLS :: 16384
@(private)
QWEN4_QSA_FALLBACK_RANK_SPLIT_POOLS :: 4096
@(private)
QWEN4_QSA_FALLBACK_RANK_MAX_ROWS :: 4
@(private)
QWEN4_QSA_LONG_CONTEXT_POS :: 65536

@(private)
qwen4_vk_hybrid_batch_should_split_dense :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	tokens: int,
	low_priority: bool,
) -> bool {
	return low_priority || batch.gdn_force_split || tokens >= QWEN4_VK_HYBRID_PROACTIVE_SPLIT_TOKENS
}

@(private)
qwen4_vk_hybrid_batch_grouped_wave_caps :: proc(
	low_priority: bool,
) -> (max_buckets: int, max_padded_rows: int) {
	if low_priority {
		return QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_LOW, QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_LOW
	}
	return QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH, QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_HIGH
}

@(private)
qwen4_vk_hybrid_batch_grouped_wave_fits :: proc(
	bucket_count, rows, padded_rows, gate_tiles, down_tiles: int,
	add_rows, add_padded_rows, add_gate_tiles, add_down_tiles: int,
	max_buckets, wave_cap, max_padded_rows, max_tiles: int,
) -> bool {
	return bucket_count < max_buckets &&
		rows + add_rows <= wave_cap &&
		padded_rows + add_padded_rows <= max_padded_rows &&
		gate_tiles + add_gate_tiles <= max_tiles &&
		down_tiles + add_down_tiles <= max_tiles
}

@(private)
qwen4_vk_hybrid_qsa_effective_slice_work :: proc(
	work, seed: u64,
	pos, tokens: int,
) -> u64 {
	if work == 0 {
		return seed
	}
	// If an earlier short-context chunk grew `qsa_slice_work` up to 2x seed,
	// clamp back to the seed budget when crossing into long-context regimes.
	if seed > 0 && pos + tokens > QWEN4_QSA_LONG_CONTEXT_POS && work > seed {
		return seed
	}
	return work
}

@(private)
qwen4_vk_hybrid_batch_grouped_limits :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	low_priority: bool,
) -> (wave_cap: int, max_tiles: int) {
	if low_priority {
		return QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_TILES_LOW*QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS,
			min(QWEN4_VK_HYBRID_GROUPED_MAX_TILES, 2048)
	}
	wave_cap = batch.max_tokens
	if batch.grouped_wave_rows > 0 {
		wave_cap = min(wave_cap, batch.grouped_wave_rows)
	}
	max_tiles = QWEN4_VK_HYBRID_GROUPED_MAX_TILES
	if batch.grouped_max_tiles > 0 {
		max_tiles = min(max_tiles, batch.grouped_max_tiles)
	}
	return wave_cap, max_tiles
}

@(private)
qwen4_vk_hybrid_batch_observe_dense_safety :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, max_gpu_ns: u64) {
	if max_gpu_ns == 0 {
		return
	}
	batch.dense_max_gpu_ns = max_gpu_ns
	if max_gpu_ns > QWEN4_VK_HYBRID_ADAPTIVE_SPLIT_NS {
		batch.gdn_force_split = true
	} else if max_gpu_ns < QWEN4_VK_HYBRID_ADAPTIVE_RECOVER_NS / 2 {
		// Recovery uses half the floor (25 ms) so re-merging ~3 split GDN ops
		// cannot immediately bounce back over the 150 ms ceiling.
		batch.gdn_force_split = false
	}
}

@(private)
qwen4_vk_hybrid_batch_observe_expert_safety :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, max_gpu_ns: u64) {
	if max_gpu_ns == 0 {
		return
	}
	batch.expert_max_gpu_ns = max_gpu_ns
	row_ceiling := max(batch.max_tokens, QWEN4_VK_HYBRID_GROUPED_MIN_WAVE_ROWS)
	if batch.grouped_max_tiles <= 0 {
		batch.grouped_max_tiles = QWEN4_VK_HYBRID_GROUPED_MAX_TILES
	}
	if batch.grouped_wave_rows <= 0 {
		batch.grouped_wave_rows = row_ceiling
	}
	if max_gpu_ns > QWEN4_VK_HYBRID_ADAPTIVE_SPLIT_NS {
		batch.grouped_max_tiles = max(batch.grouped_max_tiles / 2, QWEN4_VK_HYBRID_GROUPED_MIN_MAX_TILES)
		batch.grouped_wave_rows = max(batch.grouped_wave_rows / 2, QWEN4_VK_HYBRID_GROUPED_MIN_WAVE_ROWS)
	} else if max_gpu_ns < QWEN4_VK_HYBRID_ADAPTIVE_RECOVER_NS {
		batch.grouped_max_tiles = min(batch.grouped_max_tiles * 2, QWEN4_VK_HYBRID_GROUPED_MAX_TILES)
		batch.grouped_wave_rows = min(batch.grouped_wave_rows * 2, row_ceiling)
	}
}

// QWEN4_VK_HYBRID_BATCH_SCORE_TOKENS bounds the mapped logits buffer below
// common Vulkan storage-buffer range limits while retaining token-parallel
// prefill for all-position scoring.
QWEN4_VK_HYBRID_BATCH_SCORE_TOKENS :: 64

// QWEN4_VK_HYBRID_BATCH_MAX_VERIFY_DEFAULT is the initial speculative verify window.
QWEN4_VK_HYBRID_BATCH_MAX_VERIFY_DEFAULT :: 5

// QWEN4_VK_HYBRID_BATCH_MAX_VERIFY is the hard backing capacity for speculative
// verify windows (matches the 16-column small-GEMM/FITQ tile width; actual
// active windows start at `QWEN4_VK_HYBRID_BATCH_MAX_VERIFY_DEFAULT` and grow
// on demand only when the SpecGate predicts a throughput gain).
QWEN4_VK_HYBRID_BATCH_MAX_VERIFY :: 16

// QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX is the widest fixed-width GEMV kernel
// (`gemv_m_fixed[kernel][2..5]`). Windows above this use dynamic-width GEMV or
// small-GEMM kernels.
QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX :: 5

// QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX is the threshold where prefill and
// MoE switch to GEMM, grouped waves, split attention, and offload kernels.
// Kept equal to the original window of 5 so prefill and M<=5 keep their speed.
QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX :: 5

@(private)
QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS :: 8

// Offload thresholds for non-resident experts. When a dedicated SDMA transfer
// queue streams experts into multi-slot VRAM scratch concurrently with GPU
// compute, even small/medium buckets amortize the transfer; IQ kernels have
// smaller slabs and higher CPU dequant cost than K-quant/dense kernels.
// Without a dedicated transfer queue the PCIe copies serialize on the compute
// queue, so a miss is only streamed from this many rows and at most
// `offload_slots` buckets per layer. Smaller misses stay on the CPU, where
// they overlap with GPU compute for free.
QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES :: 32
QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_IQ_MIN_ENTRIES :: 6
QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES :: 8

// Prefill CPU/GPU balance: the feedback controller moves the CPU share by this
// many rows per thousand per layer, within these bounds. The seed lives beside
// the executor option it initializes (`QWEN4_VK_HYBRID_PREFILL_CPU_PERMILLE_SEED`).
@(private)
QWEN4_VK_HYBRID_BATCH_PREFILL_CPU_STEP :: 25
@(private)
QWEN4_VK_HYBRID_BATCH_PREFILL_CPU_MAX :: 500

// QWEN4_VK_HYBRID_BATCH_OFFLOAD_STAGING_BYTES bounds the host staging ring the
// offload tier keeps. Prefill streams through the ring without a hard 8-miss
// per-layer cap, retiring and refilling staging slots as SDMA copies finish.
QWEN4_VK_HYBRID_BATCH_OFFLOAD_STAGING_BYTES :: u64(24) << 20

// QWEN4_VK_HYBRID_BATCH_OFFLOAD_MAX_SLOTS caps the staging slots of one
// executor.
QWEN4_VK_HYBRID_BATCH_OFFLOAD_MAX_SLOTS :: 8

// Multi-slot device-local offload scratch enables SDMA to stream the next
// expert(s) into VRAM while compute executes the current scratch slot(s). A wave
// takes half of the slots: one or two experts do not fill the GPU.
QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_BYTES :: u64(24) << 20
QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS :: 16

@(private)
QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_STAGING :: 2
@(private)
QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_BUCKETS :: 12
@(private)
QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS :: 256
@(private)
QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS :: 64
@(private)
QWEN4_VK_HYBRID_BATCH_GEMM_SMALL_TOKENS :: 16
@(private)
QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_TILES_LOW :: 8
@(private)
QWEN4_VK_HYBRID_BATCH_IQ_GROUP_ROWS_LOW :: 32

// Qwen4_Vk_Hybrid_Batch_Gemv_M_Params extends the plain GEMV plan with the
// token count and the first activation row's offset in vec4 units.
@(private)
Qwen4_Vk_Hybrid_Batch_Gemv_M_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	m:                  u32,
	x_offset:           u32,
}

@(private)
Qwen4_Vk_Hybrid_Batch_Combine_Params :: struct #packed {
	width:      u32,
	tokens:     u32,
	top_k:      u32,
	has_cpu_partial: u32,
}

@(private)
Qwen4_Vk_Hybrid_Batch_Combine_Route :: struct #packed {
	weight:      f32,
	output_index: u32,
}

@(private)
Qwen4_Vk_Hybrid_Batch_Argmax_Params :: struct #packed {
	count:    u32,
	groups:   u32,
	stride:   u32,
	row:      u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params) == 24)
#assert(size_of(Qwen4_Vk_Hybrid_Batch_Combine_Params) == 16)
#assert(size_of(Qwen4_Vk_Hybrid_Batch_Combine_Route) == 8)
#assert(size_of(Qwen4_Vk_Hybrid_Batch_Argmax_Params) == 16)

// Qwen4_Vk_Hybrid_Verify_Result is one speculative verification batch: the
// greedy argmax token of every verified position. `logits` aliases the
// caller's `logits_out` slice when one was supplied and is nil otherwise.
Qwen4_Vk_Hybrid_Verify_Result :: struct {
	count:  int,
	tokens: [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]i32,
	values: [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]f32,
	logits: []f32,
}

// Qwen4_Vk_Hybrid_Snapshot is an exact rollback image of one bound state's
// sequential histories: the GDN recurrent matrices and convolution columns,
// the PLE convolution history and token history, and the position. KV and
// indexer cells need no copy: positions at or past the rollback point are
// overwritten by the replayed accepted tokens before any read, and a pooled
// indexer key is only read once its pool is complete, which the replay
// rebuilds. The device copies mirror the bind buffers byte for byte; the
// host arrays mirror the host state's slices so a rebind re-syncs the exact
// state too (they stay empty while the GPU trunk owns the state).
//
// A snapshot taken by `qwen4_vk_hybrid_snapshot_save` sits at the base
// position (`verified_count == 0`). `qwen4_vk_hybrid_verify_batch` can also
// fill one in place after token 0 of the verified window
// (`snap_after_first`): `pos` is then `base_pos + 1` and
// `verified_tokens[:verified_count]` are the window's input tokens, which
// covers every speculative outcome because token 0 of a verify window is
// never rejected. `qwen4_vk_hybrid_commit_or_rollback` uses that image to
// commit with no replay at all.
Qwen4_Vk_Hybrid_Snapshot :: struct {
	allocator:       mem.Allocator,
	executor:        ^Qwen4_Vk_Hybrid_Executor,
	state:           ^Qwen4_State,
	ready:           bool,
	valid:           bool,
	pos:             int,
	rope_pos_delta:  int,
	rope_pool:       Qwen4_Rope_Pool,
	ple_history:     [2]i32,
	verified_count:  int,
	verify_epoch:    u64,
	verified_tokens: [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]i32,
	recurrent:       vk.Buffer,
	conv:            vk.Buffer,
	ple_conv:        vk.Buffer,
	recurrent_sz:    u64,
	conv_sz:         u64,
	ple_conv_sz:     u64,
	host_rec:        []f32,
	host_conv:       []f32,
	host_ple:        []f32,
}

// Qwen4_Vk_Hybrid_Batch is the lazily built token-parallel workspace of one
// executor: GEMM/argmax pipelines, a private descriptor arena (the executor
// arena is sized at init, before any batch exists), token-major buffers for a
// 512-token chunk, and the host routing/bucket scratch.
QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS :: 4

@(private)
Qwen4_Vk_Hybrid_Batch :: struct {
	borrowed: bool,
	allocator:   mem.Allocator,
	state:       ^Qwen4_State,
	max_seq:     int,
	bind_rec:    vulkan.Buffer,
	bind_conv:   vulkan.Buffer,
	bind_k:      vulkan.Buffer,
	snap_rec_handle: vulkan.Buffer,
	ready:       bool,
	descriptors: vk.Descriptor_Arena,
	verify_state: Qwen4_Vk_Verify_State,
	verify_graph: Qwen4_Vk_Verify_Graph,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	gemm_pipes:  [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemm8_pipes: [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemm16_pipes: [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemm8_gate_up_pipes:  [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemm16_gate_up_pipes: [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemm_gate_up_pipes:   [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	// Grouped IQ expert GEMMs (`gemm.bento`): one dispatch per
	// projection and slab chunk covers every resident bucket of a wave.
	// `grouped_tiles` holds one tile table region per expert submit slot and
	// projection; `grouped_sets[chunk][projection][slot]` binds them.
	grouped_pipes: [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	// Tiles of at most 16 rows for the last rows of a bucket, with the same sets.
	grouped16_pipes: [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	grouped_tiles: vk.Buffer,
	grouped_sets:  [][3][2]vulkan.DescriptorSet,
	// Keeps the per-bucket expert GEMMs (tests compare the two paths).
	grouped_disabled: bool,
	// Isolation toggle (TERNSHIFT_GEMM_DENSE64=1): selects 64-row Dense64 GEMM
	// kernels instead of 128-row Dense kernels for dense projections.
	gemm_dense64: bool,
	gemv_m_pipes:    [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	gemv_m_fixed:    [Qwen4_Vk_Hybrid_Gemv][QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX + 1]vk.Compute_Pipeline,
	gemv_m_spec:     [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	gemv_m_q8_small: vk.Compute_Pipeline,
	// K-split F32 multi-column GEMV: one 256-thread workgroup per row, the
	// reduction spread over the four waves of the workgroup. Small row counts
	// do not fill the CUs with the 64-thread row blocks.
	gemv_split_f32_m: vk.Compute_Pipeline,
	argmax_pipe:  vk.Compute_Pipeline,
	// `gdn_prefill` shares the trunk pipeline's 10-binding layout,
	// so the per-layer `gdn_sets` bind to either.
	gdn_prefill_pipe: vk.Compute_Pipeline,
	// 256-thread gdn_prefill entry for MTP windows and prefill norm.
	gdn_prefill_wg256_pipe: vk.Compute_Pipeline,
	// Walks the state over a prefill batch in place of `gdn_prefill` operation 1, with
	// the same sets. Zero on a device without subgroups of 64.
	gdn_walk_pipe: vk.Compute_Pipeline,
	combine_pipe: vk.Compute_Pipeline,
	gemm_merge_pipe: vk.Compute_Pipeline,
	// Column-split GEMMs whose partial outputs `merge_gemms` still has to add.
	gemm_merges:      [2]Qwen4_Vk_Hybrid_Batch_Gemm_Merge,
	gemm_merge_count: int,
	combine_set:  vulkan.DescriptorSet,
	submit:         vk.Command_Resources,
	split_submits:  [QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS - 1]vk.Command_Resources,
	verify_experts: vk.Command_Resources,
	expert_submits: [2]vk.Command_Resources,
	expert_timing:  [2]vk.Submission_Sample,
	prefill_timing: vk.Submission_Sample,
	split_timings:  [QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS - 1]vk.Submission_Sample,
	prefill_budgets: [2]vk.Submit_Budget,
	// Row-cost budget of one sliced QSA submission (see
	// `qwen4_vk_hybrid_qsa_slice_rows`); zero until the first prefill.
	qsa_slice_work:  u64,
	fitq_batch:      ^Qwen4_Vk_Fitq_Batch,
	// Token-major activation graph.
	res_b:          vk.Buffer,
	normed_down_b:  vk.Buffer,
	normed_mix_b:   vk.Buffer,
	gate_b:         vk.Buffer,
	proj_low_b:     vk.Buffer,
	inject_b:       vk.Buffer,
	attn_mixed_b:   vk.Buffer,
	ffn_mixed_b:    vk.Buffer,
	moe_mixed_rot_b: vk.Buffer,
	layer_out_b:    vk.Buffer,
	gdn_conv_in_b:  vk.Buffer,
	gdn_beta_b:     vk.Buffer,
	gdn_out_b:      vk.Buffer,
	q_packed_b:     vk.Buffer,
	k_buf_b:        vk.Buffer,
	v_buf_b:        vk.Buffer,
	attn_out_b:     vk.Buffer,
	idx_q_b:        vk.Buffer,
	idx_k_b:        vk.Buffer,
	ple_key_b:      vk.Buffer,
	ple_val_b:      vk.Buffer,
	ple_gated_b:    vk.Buffer,
	ple_gates_b:    vk.Buffer,
	ple_norm_b:     vk.Buffer,
	head_b:         vk.Buffer,
	// Host-crossing slots.
	embd_b:        vk.Buffer,
	ple_emb_b:     vk.Buffer,
	ffn_read_b:    vk.Buffer,
	router_logits_b: vk.Buffer,
	router_ids_b: vk.Buffer,
	router_weights_b: vk.Buffer,
	res_read_b:    vk.Buffer,
	logits_b:      vk.Buffer,
	argmax_part_b: vk.Buffer,
	moe_in_b:      vk.Buffer,
	moe_gate_b:    vk.Buffer,
	moe_up_b:      vk.Buffer,
	moe_sw_b:      vk.Buffer,
	moe_bucket_b:  vk.Buffer,
	moe_out_b:     vk.Buffer,
	moe_layer_b:   vk.Buffer,
	combine_routes_b: vk.Buffer,
	combine_shared_b: vk.Buffer,
	sh_gate_b:     vk.Buffer,
	sh_up_b:       vk.Buffer,
	sh_sw_b:       vk.Buffer,
	ones_b:        vk.Buffer,
	score_b:       vk.Buffer,
	list_b:        vk.Buffer,
	// Descriptor sets. Mixer-indexed arrays are `layer*2+mixer` with the
	// head mixer at `layers*2`.
	hc_norm:        []vulkan.DescriptorSet,
	hc_mix:         []vulkan.DescriptorSet,
	hc_down_low:    []vulkan.DescriptorSet,
	hc_down_inj:    []vulkan.DescriptorSet,
	hc_up:          []vulkan.DescriptorSet,
	hc_post:        []vulkan.DescriptorSet,
	hc_fused_down:  []vulkan.DescriptorSet,
	hc_fused_up:    []vulkan.DescriptorSet,
	proj_qkv:       []vulkan.DescriptorSet,
	proj_beta:      []vulkan.DescriptorSet,
	proj_gdn_out:   []vulkan.DescriptorSet,
	proj_q:         []vulkan.DescriptorSet,
	proj_k:         []vulkan.DescriptorSet,
	proj_v:         []vulkan.DescriptorSet,
	proj_qsa_out:   []vulkan.DescriptorSet,
	proj_idx_q:     []vulkan.DescriptorSet,
	proj_idx_k:     []vulkan.DescriptorSet,
	proj_ple_key:   []vulkan.DescriptorSet,
	proj_ple_val:   []vulkan.DescriptorSet,
	proj_router:    []vulkan.DescriptorSet,
	router_set:     vulkan.DescriptorSet,
	proj_sh_gate:   []vulkan.DescriptorSet,
	proj_sh_up:     []vulkan.DescriptorSet,
	proj_sh_down:   []vulkan.DescriptorSet,
	sh_gate_up_set: []vulkan.DescriptorSet,
	shared_bias:       [][QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]vulkan.DescriptorSet,
	shared_bias_batch: []vulkan.DescriptorSet,
	gdn_sets:       []vulkan.DescriptorSet,
	qsa_set:        []vulkan.DescriptorSet,
	// kv_stage_b holds K and V of one layer during a large prefill when the
	// caches are in system memory. The attention reads it through qsa_stage_set.
	// Without it, the attention reads the caches in place.
	kv_stage_b:     vk.Buffer,
	qsa_stage_set:  []vulkan.DescriptorSet,
	ple_set:        []vulkan.DescriptorSet,
	slab_gate:      []vulkan.DescriptorSet,
	slab_up:        []vulkan.DescriptorSet,
	slab_down:      []vulkan.DescriptorSet,
	batched_sets:  []Qwen4_Vk_Hybrid_Batched_Sets,
	batched_slabs: []int,
	batched_slots: []int,
	// Offload tier (see `qwen4_vk_hybrid_batch_moe_split`): multi-slot
	// device-local scratch slabs for transient offload plus either an async
	// SDMA `Transfer_Stream` (when a dedicated transfer queue and timeline
	// semaphores exist) or a compute-queue host staging buffer fallback.
	offload_scratch:       vk.Buffer,
	offload_staging:       vk.Buffer,
	offload_stream:        vk.Transfer_Stream,
	// Indexed expert GEMMs (IQ formats): a bucket reads its token rows straight
	// from `ffn_mixed_b` through `row_ids_b` and writes its down rows straight
	// into `moe_out_b`, with no gather or scatter copy. `row_ids_b` holds this
	// layer's route entries' token indices, then an identity run of
	// `max_tokens` rows for the down projection.
	indexed_pipes:         [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	row_ids_b:             vk.Buffer,
	row_ids_identity:      int,
	offload_indexed:       [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]Qwen4_Vk_Hybrid_Batch_Expert_Sets,
	offload_indexed_ready: bool,
	offload_slots:         int,
	offload_scratch_slots: int,
	offload_prefetch:      Qwen4_Vk_Hybrid_Offload_Prefetch,
	// Feedback for the prefill CPU/GPU balance: exponential averages of the
	// per-layer CPU expert job and GPU expert phase wall times, and the split
	// counts of the last layer for diagnostics.
	prefill_cpu_ns_ewma:    u64,
	prefill_expert_ns_ewma: u64,
	prefill_cpu_policy_rows: i32,
	prefill_offload_rows:   i32,
	offload_gate:          [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]vulkan.DescriptorSet,
	offload_up:            [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]vulkan.DescriptorSet,
	offload_down:          [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]vulkan.DescriptorSet,
	output_gemm:    vulkan.DescriptorSet,
	output_gemv:    []vulkan.DescriptorSet,
	output_gemv_b:  []vulkan.DescriptorSet,
	argmax_set:     vulkan.DescriptorSet,
	expand_set:     vulkan.DescriptorSet,
	hc_silu_set:    vulkan.DescriptorSet,
	moe_swiglu_set: vulkan.DescriptorSet,
	sh_swiglu_set:  vulkan.DescriptorSet,
	hadamard_mixed_set: vulkan.DescriptorSet,
	hadamard_sw_set:    vulkan.DescriptorSet,
	argmax_groups:  int,
	// Host scratch.
	max_tokens:    int,
	routes:        Qwen4_Batch_Routes,
	ple_scratch:   Qwen4_Ple_Batch_Scratch,
	moe_cpu:       Qwen4_Moe_Cpu_Scratch,
	cpu_worker:    Qwen4_Vk_Hybrid_Batch_Cpu_Worker,
	scratch:       cpu.Scratch,
	has_ple:       bool,
	route_ids:     []i32,
	route_weights: []f32,
	ffn_host_ram:  []f32,
	route_logits:  []f32,
	cpu_partial:   []f32,
	verify_cpu_partials: []f32,
	ple_rows_flat: []i32,
	ple_hist_roll: [2]i32,
	promoted_slabs: [dynamic]int,
	// Adaptive submission-time guards driven by measured GPU timestamps.
	gdn_force_split:   bool,
	grouped_max_tiles: int,
	grouped_wave_rows: int,
	dense_max_gpu_ns:  u64,
	expert_max_gpu_ns: u64,
}

@(private)
Qwen4_Vk_Hybrid_Batch_Mixer :: struct {
	down_w:       ^vk.Buffer,
	up_w:         ^vk.Buffer,
	down_kernel:  Qwen4_Vk_Hybrid_Gemv,
	up_kernel:    Qwen4_Vk_Hybrid_Gemv,
	down_single:  vulkan.DescriptorSet,
	up_single:    vulkan.DescriptorSet,
	mixed_out:    ^vk.Buffer,
	set_index:    int,
	has_inject:   bool,
	down_dtype:   tensor.DType,
	down_cols:    int,
	down_rows:    int,
	hc_mixer:     Qwen4_Vk_Hybrid_Hc_Mixer,
	lora_layer:   int,
}

@(private)
qwen4_vk_hybrid_batch_ceil :: proc(value, unit: int) -> int {
	if value <= 0 {
		return 0
	}
	return (value+unit-1)/unit
}

@(private)
qwen4_vk_hybrid_batch_gemm_capable :: proc(kernel: Qwen4_Vk_Hybrid_Gemv, cols: int) -> bool {
	return qwen4_matrix_dtype(kernel) && cols > 0 && cols%max(32, tensor.dtype_block_elements(kernel)) == 0
}

@(private)
qwen4_vk_hybrid_batch_range :: proc(buffer: ^vk.Buffer, offset: u64, size: u64) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buffer, offset = offset, size = size}
}

@(private)
qwen4_vk_hybrid_batch_whole :: proc(buffer: ^vk.Buffer) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buffer, size = buffer.size}
}

// qwen4_vk_hybrid_batch_res_read_plan returns the source byte offset, byte
// count, and row count to copy from `res_b` into the small `.Readback`
// `res_read_b` buffer: verify needs every window row (up to MAX_VERIFY), while
// prefill only needs the final token's residual row.
@(private)
qwen4_vk_hybrid_batch_res_read_plan :: proc(
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	tokens_count, hidden: int,
) -> (src_offset_bytes: u64, copy_bytes: u64, rows: int) {
	if mode == .Verify {
		return 0, u64(tokens_count*hidden)*size_of(f32), tokens_count
	}
	return u64((tokens_count-1)*hidden)*size_of(f32), u64(hidden)*size_of(f32), 1
}

QWEN4_VK_HYBRID_QSA_OP2_TOKEN_TILE :: 8
QWEN4_VK_HYBRID_QSA_OP2_WIDE_TILE_MAX_Q :: 1024
QWEN4_VK_HYBRID_QSA_OP2_MIN_TILED_TOKENS :: 4
QWEN4_VK_HYBRID_QSA_OP2_QUERY_FLOATS :: 2048
QWEN4_VK_HYBRID_QSA_OP2_SHARED_BYTES :: u32(16 * 1024)
QWEN4_VK_HYBRID_QSA_OP2_POOLS_PER_WG :: 256
QWEN4_VK_HYBRID_QSA_OP2_TARGET_WGS :: 256
QWEN4_VK_HYBRID_QSA_DECODE_POOLS_PER_WG :: 4

@(private)
qwen4_vk_hybrid_qsa_op2_can_cache :: proc(caps: ^vk.Device_Caps, q_floats: int) -> bool {
	return caps != nil && q_floats > 0 && q_floats <= QWEN4_VK_HYBRID_QSA_OP2_QUERY_FLOATS &&
	       caps.max_compute_shared_memory_size >= QWEN4_VK_HYBRID_QSA_OP2_SHARED_BYTES &&
	       caps.max_compute_workgroup_invocations >= 64 && caps.max_compute_workgroup_size[0] >= 64
}

// qwen4_vk_hybrid_batch_qsa_op2_grid picks the `(groups_x, groups_y)` dispatch
// for attn_qsa operation 2 from device capabilities. When shared
// memory, workgroup limits, and `token_count >= 4` justify caching per-token
// indexer queries, each workgroup loops over a tile of pools across up to 8
// tokens (for `idx_heads * idx_dim <= 1024`, otherwise as many as fit in
// shared cache); otherwise it falls back to one `(pool, token)` workgroup.
@(private)
qwen4_vk_hybrid_batch_qsa_op2_grid :: proc(
	caps: ^vk.Device_Caps,
	pool_total, token_count, idx_heads, idx_dim: int,
) -> (groups_x: u32, groups_y: u32) {
	if pool_total <= 0 || token_count <= 0 {
		return 0, 0
	}
	fallback_x := u32(pool_total)
	fallback_y := u32(token_count)
	if caps == nil {
		return fallback_x, fallback_y
	}
	fallback_fits := (caps.max_compute_workgroup_count[0] == 0 || fallback_x <= caps.max_compute_workgroup_count[0]) &&
		(caps.max_compute_workgroup_count[1] == 0 || fallback_y <= caps.max_compute_workgroup_count[1])
	if token_count < QWEN4_VK_HYBRID_QSA_OP2_MIN_TILED_TOKENS && fallback_fits {
		return fallback_x, fallback_y
	}
	q_floats := idx_heads * idx_dim
	if !qwen4_vk_hybrid_qsa_op2_can_cache(caps, q_floats) {
		return fallback_x, fallback_y
	}
	token_tile := QWEN4_VK_HYBRID_QSA_OP2_TOKEN_TILE if q_floats <= QWEN4_VK_HYBRID_QSA_OP2_WIDE_TILE_MAX_Q else max(QWEN4_VK_HYBRID_QSA_OP2_QUERY_FLOATS / q_floats, 1)
	gy := (token_count + token_tile - 1) / token_tile
	pools_per_wg := QWEN4_VK_HYBRID_QSA_OP2_POOLS_PER_WG
	if gy < 8 {
		target_x := max(1, (QWEN4_VK_HYBRID_QSA_OP2_TARGET_WGS + gy - 1) / gy)
		pools_per_wg = clamp(pool_total / target_x, 1, QWEN4_VK_HYBRID_QSA_OP2_POOLS_PER_WG)
	}
	gx := (pool_total + pools_per_wg - 1) / pools_per_wg
	if caps.max_compute_workgroup_count[0] > 0 && u32(gx) > caps.max_compute_workgroup_count[0] {
		return fallback_x, fallback_y
	}
	if caps.max_compute_workgroup_count[1] > 0 && u32(gy) > caps.max_compute_workgroup_count[1] {
		return fallback_x, fallback_y
	}
	return u32(gx), u32(gy)
}

// qwen4_vk_qsa_lane_score reports whether `qsa_score.bento` handles the indexer.
@(private)
qwen4_vk_qsa_lane_score :: proc(idx_heads, idx_dim: int) -> bool {
	return idx_heads == 4 && idx_dim == 128
}

// qwen4_vk_qsa_lane_score_grid is its dispatch: 64 pools and `row_tile` rows in a workgroup.
@(private)
qwen4_vk_qsa_lane_score_grid :: proc(pool_total, rows: int, row_tile := 4) -> (groups_x, groups_y: u32) {
	return u32((pool_total+63)/64), u32((rows+row_tile-1)/row_tile)
}

@(private)
qwen4_vk_hybrid_qsa_decode_op2_groups :: proc(caps: ^vk.Device_Caps, pool_total, idx_heads, idx_dim: int) -> u32 {
	pools_per_wg := QWEN4_VK_HYBRID_QSA_DECODE_POOLS_PER_WG
	if pool_total >= QWEN4_VK_HYBRID_QSA_OP2_TARGET_WGS*pools_per_wg &&
	   qwen4_vk_hybrid_qsa_op2_can_cache(caps, idx_heads*idx_dim) {
		groups := u32((pool_total+pools_per_wg-1)/pools_per_wg)
		if caps.max_compute_workgroup_count[0] == 0 || groups <= caps.max_compute_workgroup_count[0] {
			return groups
		}
	}
	groups, _ := qwen4_vk_hybrid_batch_qsa_op2_grid(caps, pool_total, 1, idx_heads, idx_dim)
	return groups
}

// qwen4_vk_hybrid_batch_qsa_operation_flags selects the cache and interleaved
// Q|gate layouts used by `qwen4_qsa_batch.comp`.
@(private)
qwen4_vk_hybrid_batch_qsa_operation_flags :: proc(operation: u32, idx_dim: int) -> u32 {
	flags := operation | QWEN4_VK_HYBRID_QSA_FLAGS
	if qwen4_vk_hybrid_qsa_index_bytes(idx_dim) == size_of(u16) {
		flags |= QWEN4_VK_HYBRID_QSA_INDEX_F16_FLAG
	}
	return flags
}

// qwen4_vk_hybrid_batch_qsa_idx_copy computes the single contiguous copy that
// appends `tokens` indexer-key rows from `idx_k_b` into `bind.idx_raw`.
@(private)
qwen4_vk_hybrid_batch_qsa_idx_copy :: proc(
	attn_slot: int,
	idx_raw_stride: u64,
	pos, tokens, idx_dim: int,
) -> (dst_offset: u64, copy_bytes: u64) {
	dst_offset = u64(attn_slot)*idx_raw_stride + u64(pos*idx_dim)*size_of(f32)
	copy_bytes = u64(tokens*idx_dim)*size_of(f32)
	return dst_offset, copy_bytes
}

// qwen4_vk_hybrid_batch_hc_norm_dispatch returns the fused dual-RMSNorm
// (`qwen4_hc.comp` operation 6) dispatch geometry over `(streams, tokens)`.
@(private)
qwen4_vk_hybrid_batch_hc_norm_dispatch :: proc(
	streams, tokens: int,
) -> (operation: u32, groups_x: u32, groups_y: u32) {
	return 6, u32(streams), u32(tokens)
}

// qwen4_vk_hybrid_batch_destroy releases the lazy batch workspace. It is
// called from the executor destroy path and is a no-op without one.
qwen4_vk_hybrid_batch_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	if executor == nil || executor.batch == nil {
		return
	}
	batch := executor.batch
	qwen4_vk_hybrid_batch_cpu_worker_destroy(batch)
	allocator := batch.allocator
	if executor.ctx.device != nil {
		vk.destroy_command_resources(&executor.ctx, &batch.submit)
		for &slot in batch.split_submits {
			vk.destroy_command_resources(&executor.ctx, &slot)
		}
		vk.destroy_command_resources(&executor.ctx, &batch.verify_experts)
		vk.destroy_timestamp_queries(&executor.ctx, &batch.prefill_timing.queries)
		for &sample in batch.split_timings {
			vk.destroy_timestamp_queries(&executor.ctx, &sample.queries)
		}
		qwen4_vk_verify_graph_destroy(executor, loc)
		for &slot, index in batch.expert_submits {
			vk.destroy_command_resources(&executor.ctx, &slot)
			vk.destroy_timestamp_queries(&executor.ctx, &batch.expert_timing[index].queries)
		}
		vk.transfer_stream_destroy(&executor.ctx, &batch.offload_stream)
		vk.descriptor_arena_destroy(&executor.ctx, &batch.descriptors)
		qwen4_vk_hybrid_verify_state_destroy(executor, &batch.verify_state)
		qwen4_vk_fitq_batch_destroy(&executor.ctx, batch.fitq_batch)
		batch.fitq_batch = nil
		// Only owning buffers are destroyed here: the phase-aliased buffers
		// share their owner's handle (see alloc_buffers) and must not be
		// freed twice.
		buffers := [?]^vk.Buffer{
			&batch.res_b, &batch.normed_down_b, &batch.normed_mix_b, &batch.gate_b,
			&batch.proj_low_b, &batch.inject_b, &batch.attn_mixed_b, &batch.ffn_mixed_b,
			&batch.moe_mixed_rot_b,
			&batch.gdn_conv_in_b, &batch.gdn_beta_b, &batch.gdn_out_b, &batch.res_read_b,
			&batch.k_buf_b, &batch.v_buf_b, &batch.idx_q_b, &batch.idx_k_b,
			&batch.ple_gates_b, &batch.ple_emb_b, &batch.ffn_read_b, &batch.logits_b,
			&batch.argmax_part_b, &batch.moe_out_b, &batch.moe_gate_b, &batch.moe_up_b,
			&batch.moe_sw_b, &batch.ones_b, &batch.score_b, &batch.offload_scratch,
			&batch.offload_staging,
			&batch.router_logits_b, &batch.router_ids_b, &batch.router_weights_b,
			&batch.list_b, &batch.combine_routes_b, &batch.combine_shared_b, &batch.row_ids_b, &batch.grouped_tiles,
			&batch.kv_stage_b,
		}
		for &buffer in buffers {
			if buffer.handle == 0 || (batch.borrowed && buffer.kind == .Device_Local) {
				continue
			}
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, buffer.size)
			vk.destroy_buffer(&executor.ctx, buffer)
		}
		for &pipeline in batch.gemv_m_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &widths in batch.gemv_m_fixed {
			for &pipeline in widths {
				vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
			}
		}
		for &pipeline in batch.gemv_m_spec {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gemv_m_q8_small)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gemv_split_f32_m)
		for &pipeline in batch.gemm_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.gemm8_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.gemm16_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.gemm8_gate_up_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.gemm16_gate_up_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.gemm_gate_up_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.grouped16_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.grouped_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in batch.indexed_pipes {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&executor.ctx, &batch.argmax_pipe)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gdn_prefill_pipe)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gdn_prefill_wg256_pipe)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gdn_walk_pipe)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.combine_pipe)
		vk.destroy_compute_pipeline(&executor.ctx, &batch.gemm_merge_pipe)
	}
	qwen4_batch_routes_destroy(&batch.routes, loc)
	qwen4_ple_batch_destroy(&batch.ple_scratch, loc)
	qwen4_moe_cpu_scratch_destroy(&batch.moe_cpu, loc)
	cpu.scratch_destroy(&batch.scratch)
	delete(batch.ffn_host_ram, allocator, loc)
	delete(batch.route_ids, allocator, loc)
	delete(batch.route_weights, allocator, loc)
	delete(batch.route_logits, allocator, loc)
	delete(batch.batched_sets, allocator, loc)
	delete(batch.grouped_sets, allocator, loc)
	delete(batch.batched_slabs, allocator, loc)
	delete(batch.batched_slots, allocator, loc)
	delete(batch.cpu_partial, allocator, loc)
	delete(batch.verify_cpu_partials, allocator, loc)
	delete(batch.ple_rows_flat, allocator, loc)
	delete(batch.promoted_slabs)
	delete(batch.hc_norm, allocator, loc)
	delete(batch.hc_mix, allocator, loc)
	delete(batch.hc_down_low, allocator, loc)
	delete(batch.hc_down_inj, allocator, loc)
	delete(batch.hc_up, allocator, loc)
	delete(batch.hc_post, allocator, loc)
	delete(batch.hc_fused_down, allocator, loc)
	delete(batch.hc_fused_up, allocator, loc)
	delete(batch.proj_qkv, allocator, loc)
	delete(batch.proj_beta, allocator, loc)
	delete(batch.proj_gdn_out, allocator, loc)
	delete(batch.proj_q, allocator, loc)
	delete(batch.proj_k, allocator, loc)
	delete(batch.proj_v, allocator, loc)
	delete(batch.proj_qsa_out, allocator, loc)
	delete(batch.proj_idx_q, allocator, loc)
	delete(batch.proj_idx_k, allocator, loc)
	delete(batch.proj_ple_key, allocator, loc)
	delete(batch.proj_ple_val, allocator, loc)
	delete(batch.proj_router, allocator, loc)
	delete(batch.proj_sh_gate, allocator, loc)
	delete(batch.proj_sh_up, allocator, loc)
	delete(batch.proj_sh_down, allocator, loc)
	delete(batch.sh_gate_up_set, allocator, loc)
	delete(batch.shared_bias, allocator, loc)
	delete(batch.shared_bias_batch, allocator, loc)
	delete(batch.gdn_sets, allocator, loc)
	delete(batch.qsa_set, allocator, loc)
	delete(batch.qsa_stage_set, allocator, loc)
	delete(batch.ple_set, allocator, loc)
	delete(batch.slab_gate, allocator, loc)
	delete(batch.slab_up, allocator, loc)
	delete(batch.slab_down, allocator, loc)
	delete(batch.output_gemv, allocator, loc)
	delete(batch.output_gemv_b, allocator, loc)
	free(batch, allocator, loc)
	executor.batch = nil
	qwen4_vk_hybrid_borrow_restore(executor)
}

// Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params mirrors the push constants of
// `gdn.bento` for decode and prefill.
Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params :: struct #packed {
	base:         Qwen4_Vk_Hybrid_Gdn_Params,
	operation:    u32,
	window_start: u32,
}
#assert(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params) == 40)

// qwen4_vk_hybrid_batch_warm_pipelines compiles every batch (prefill and
// verify) pipeline once at executor load and drops it again, so the shared
// pipeline cache holds them and the first prefill does not stall on shader
// compilation (about 2.5 s on RADV for the GEMM family). Failures are ignored:
// the real load in `qwen4_vk_hybrid_batch_ensure` reports them.
@(private)
qwen4_vk_hybrid_batch_warm_pipelines :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	scratch: Qwen4_Vk_Hybrid_Batch
	last_result := executor.ctx.last_result
	last_vk_error := executor.last_vk_error
	_ = qwen4_vk_hybrid_batch_load_pipelines(executor, &scratch)
	executor.ctx.last_result = last_result
	executor.last_vk_error = last_vk_error
	for &pipeline in scratch.gemv_m_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &widths in scratch.gemv_m_fixed {
		for &pipeline in widths {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
	}
	for &pipeline in scratch.gemv_m_spec {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gemv_m_q8_small)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gemv_split_f32_m)
	for &pipeline in scratch.gemm_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.gemm8_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.gemm16_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.gemm8_gate_up_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.gemm16_gate_up_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.gemm_gate_up_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.grouped16_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.grouped_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	for &pipeline in scratch.indexed_pipes {
		vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
	}
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.argmax_pipe)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gdn_prefill_pipe)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gdn_prefill_wg256_pipe)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gdn_walk_pipe)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.combine_pipe)
	vk.destroy_compute_pipeline(&executor.ctx, &scratch.gemm_merge_pipe)
}

@(private)
qwen4_vk_hybrid_batch_gemm_row_tile :: proc(dense64: bool) -> int {
	return dense64 ? 64 : 128
}

@(private)
qwen4_vk_hybrid_batch_gemm_family :: proc(dense64: bool) -> string {
	return dense64 ? "gemm64" : "gemm"
}

@(private)
qwen4_vk_hybrid_batch_gemm_is_dense64_pipe :: proc(dense64: bool, profile_name: string) -> bool {
	return dense64 && strings.has_prefix(profile_name, "gemm64_")
}

@(private)
Qwen4_Vk_Hybrid_Gemm_Variant :: enum {
	Base,
	Small8,
	Small16,
}

@(private)
qwen4_vk_hybrid_batch_gemm_dispatch_plan :: proc(
	rows, cols, tokens: int,
	dense64: bool,
	has_gemm8, has_gemm16: bool,
) -> (variant: Qwen4_Vk_Hybrid_Gemm_Variant, groups_x, groups_y: u32) {
	if cols%256 == 0 && tokens >= 6 && tokens <= vk.GEMM_SMALL_MAX_TOKENS && (tokens <= 8 ? has_gemm8 : has_gemm16) {
		x, y, _ := vk.gemm_small_plan(rows, cols, tokens, false)
		return tokens <= 8 ? .Small8 : .Small16, x, y
	}
	return .Base,
		u32(qwen4_vk_hybrid_batch_ceil(rows, qwen4_vk_hybrid_batch_gemm_row_tile(dense64))),
		u32(qwen4_vk_hybrid_batch_ceil(tokens, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS))
}

@(private)
qwen4_vk_hybrid_batch_load_pipelines :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Error {
	dense64_env, dense64_ok := os.lookup_env("TERNSHIFT_GEMM_DENSE64", context.temp_allocator)
	batch.gemm_dense64 = dense64_ok && dense64_env == "1"
	gemm_family := qwen4_vk_hybrid_batch_gemm_family(batch.gemm_dense64)
	if batch.gemm_dense64 {
		vk.trace_logf(&executor.ctx, "ternshift: [gpu-trace] TERNSHIFT_GEMM_DENSE64=1 (using 64-row Dense64 GEMM kernels)")
	}
	entries := [7]Qwen4_Vk_Hybrid_Gemv{
		.F32, .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS,
	}
	for kernel in entries {
		name := qwen4_matrix_shader(gemm_family, kernel)
		if err := qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm_pipes[int(kernel)], name, 3, size_of(vk.Gemm_Params)); err != .None {
			return err
		}
	}
	grid_sizes := #partial [tensor.DType]u32{
		.IQ4_XS = 16, .IQ4_NL = 16, .IQ3_XXS = 256, .IQ3_S = 512, .IQ2_XXS = 512,
		.IQ2_XS = 1024, .IQ2_S = 2048, .IQ1_S = 1024, .IQ1_M = 1024,
	}
	for kernel in QWEN4_PROJECTION_DTYPES {
		if !qwen4_vk_hybrid_model_uses_kernel(executor.weights, kernel) {
			continue
		}
		grid_words := grid_sizes[kernel]
		index := int(kernel)
		last_result := executor.ctx.last_result
		last_vk_error := executor.last_vk_error
		if batch.gemm_pipes[index].pipeline == 0 && qwen4_vk_hybrid_batch_iq_tiled_supported(&executor.ctx.caps, grid_words, routed = batch.gemm_dense64) {
			_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm_pipes[index], qwen4_matrix_shader(gemm_family, kernel), 3, size_of(vk.Gemm_Params))
		}
		if kernel != .Q8_0 && qwen4_vk_hybrid_batch_iq_tiled_supported(&executor.ctx.caps, grid_words, routed = true) {
			_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.indexed_pipes[index], qwen4_matrix_shader("gemm_indexed", kernel), 4, size_of(vk.Gemm_Params))
			_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.grouped_pipes[index], qwen4_matrix_shader("gemm_grouped", kernel), 5, size_of(vk.Gemm_Params))
		}
		executor.ctx.last_result = last_result
		executor.last_vk_error = last_vk_error
	}
	for kernel in QWEN4_PROJECTION_DTYPES {
		index := int(kernel)
		if batch.gemm_pipes[index].pipeline == 0 && !qwen4_vk_hybrid_model_uses_kernel(executor.weights, kernel) {
			continue
		}
		grid_bytes := grid_sizes[kernel] * size_of(u32)
		last_result := executor.ctx.last_result
		last_vk_error := executor.last_vk_error
		if executor.ctx.caps.max_compute_workgroup_invocations >= 256 &&
		   executor.ctx.caps.max_compute_workgroup_size[0] >= 256 {
			if executor.ctx.caps.max_compute_shared_memory_size >= 8*64*16+grid_bytes {
				_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm8_pipes[index], qwen4_matrix_shader("gemm8", kernel), 3, size_of(vk.Gemm_Params))
			}
			if executor.ctx.caps.max_compute_shared_memory_size >= 16*64*16+grid_bytes {
				_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm16_pipes[index], qwen4_matrix_shader("gemm16", kernel), 3, size_of(vk.Gemm_Params))
				if batch.grouped_pipes[index].pipeline != 0 {
					_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.grouped16_pipes[index], qwen4_matrix_shader("gemm_grouped16", kernel), 5, size_of(vk.Gemm_Params))
				}
			}
		}
		executor.ctx.last_result = last_result
		executor.last_vk_error = last_vk_error
	}
	shared_gate_up_used: [QWEN4_VK_HYBRID_GEMV_COUNT]bool
	if executor.weights.cfg.embedding_length%256 == 0 {
		for &layer_data, layer in executor.layers {
			block := &executor.weights.blocks[layer]
			if layer_data.shared_gpu &&
			   layer_data.gate_kernel == layer_data.up_kernel &&
			   block.ffn_gate_shexp.dtype == block.ffn_up_shexp.dtype {
				shared_gate_up_used[int(layer_data.gate_kernel)] = true
			}
		}
	}
	if executor.ctx.caps.max_compute_workgroup_invocations >= 256 &&
	   executor.ctx.caps.max_compute_workgroup_size[0] >= 256 {
		last_result := executor.ctx.last_result
		last_vk_error := executor.last_vk_error
		for kernel in QWEN4_PROJECTION_DTYPES {
			index := int(kernel)
			if !shared_gate_up_used[index] {
				continue
			}
			grid_bytes := grid_sizes[kernel] * size_of(u32)
			if executor.ctx.caps.max_compute_shared_memory_size >= 8*64*16+grid_bytes {
				_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm8_gate_up_pipes[index], qwen4_matrix_shader("gemm8_gate_up", kernel), 4, size_of(vk.Gemm_Params))
			}
			if executor.ctx.caps.max_compute_shared_memory_size >= 16*64*16+grid_bytes {
				_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm16_gate_up_pipes[index], qwen4_matrix_shader("gemm16_gate_up", kernel), 4, size_of(vk.Gemm_Params))
			}
			if executor.ctx.caps.max_compute_shared_memory_size >= 3*64*17*8+grid_bytes {
				_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm_gate_up_pipes[index], qwen4_matrix_shader("gemm_gate_up", kernel), 4, size_of(vk.Gemm_Params))
			}
		}
		executor.ctx.last_result = last_result
		executor.last_vk_error = last_vk_error
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.argmax_pipe,
		"argmax_partial.spv",
		2,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Argmax_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(executor, &batch.gemm_merge_pipe, "gemm_merge.spv", 3, size_of(vk.Gemm_Params)); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.combine_pipe,
		"moe_combine_batch.spv",
		6,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Combine_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.gdn_prefill_pipe,
		"gdn_prefill.spv",
		10,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.gdn_prefill_wg256_pipe,
		"gdn_prefill_wg256.spv",
		10,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params)),
	); err != .None {
		return err
	}
	last_result, last_vk_error := executor.ctx.last_result, executor.last_vk_error
	_ = qwen4_vk_hybrid_create_pipeline(executor, &batch.gdn_walk_pipe, "gdn_walk.spv", 10, u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params)))
	executor.ctx.last_result, executor.last_vk_error = last_result, last_vk_error
	qwen4_vk_hybrid_batch_load_gemv_m_pipelines(executor, batch)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_iq_tiled_supported :: proc(caps: ^vk.Device_Caps, grid_words: u32, routed := false) -> bool {
	weight_rows := routed ? 64 : 128
	tile_bytes := (weight_rows + QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS) * 17 * size_of([2]f32)
	return caps.max_compute_workgroup_invocations >= 256 &&
	       caps.max_compute_workgroup_size[0] >= 256 &&
	       caps.max_compute_shared_memory_size >= u32(tile_bytes) + grid_words * size_of(u32)
}

// The K-quants are faster with activations staged in LDS. On an RX 580 the
// other formats are faster with the 4-row kernel: 12288x2048 with M=3 takes
// 139 and not 213 us in Q8_0, and 182 and not 216 us in IQ3_XXS.
@(private)
qwen4_vk_hybrid_batch_uses_lds_gemv_m :: proc(kernel: Qwen4_Vk_Hybrid_Gemv) -> bool {
	return kernel == .Q4_K || kernel == .Q5_K || kernel == .Q6_K
}

@(private)
qwen4_vk_hybrid_batch_load_gemv_m_pipelines :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) {
	last_vk_error := executor.last_vk_error
	for names, kernel in VK_GEMV_M_SHADERS {
		if names.variable == "" || executor.pipelines.gemv[int(kernel)].pipeline == 0 {
			continue
		}
		_ = qwen4_vk_hybrid_create_pipeline(
			executor, &batch.gemv_m_pipes[kernel], names.variable, 3,
			u32(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params)),
		)
		for width in 2 ..= QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX {
			// K-quant formats use their LDS-staged fixed-width kernel (16-row grid
			// when K is a multiple of 256); other formats keep the 4-row kernel.
			use_lds := qwen4_vk_hybrid_batch_uses_lds_gemv_m(kernel) && VK_GEMV_M_LDS[kernel][width - 2] != ""
			name := use_lds ? VK_GEMV_M_LDS[kernel][width - 2] : names.fixed[width - 2]
			_ = qwen4_vk_hybrid_create_pipeline(
				executor, &batch.gemv_m_fixed[kernel][width], name, 3,
				u32(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params)),
			)
		}
	}
	spec_names := #partial [Qwen4_Vk_Hybrid_Gemv]string{
		.F32  = "gemv_m_f32.spv",
		.BF16 = "gemv_m_bf16_lds.spv",
		.Q8_0 = "gemv_m_q8_0_lds.spv",
		.Q6_K = "gemv_m_q6_k_lds.spv",
	}
	for name, kernel in spec_names {
		if name == "" {
			continue
		}
		_ = qwen4_vk_hybrid_create_pipeline(
			executor,
			&batch.gemv_m_spec[kernel],
			name,
			3,
			u32(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params)),
		)
	}
	_ = qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.gemv_m_q8_small,
		"gemv_m_q8_0_small.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params)),
	)
	_ = qwen4_vk_hybrid_create_pipeline(
		executor,
		&batch.gemv_split_f32_m,
		"gemv_split_f32_m.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params)),
	)
	executor.last_vk_error = last_vk_error
}

@(private)
qwen4_vk_hybrid_batch_create_pool :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Error {
	layers := len(executor.layers)
	rec_layers := 0
	for &block in executor.weights.blocks {
		if block.kind == .Recurrent {
			rec_layers += 1
		}
	}
	set_count := u64(layers*2+1) +
		u64(layers) + u64(len(executor.slabs))*3 + u64(len(executor.batched_sets))*2 + u64(layers)*50 + 4096
	if set_count == 0 || set_count > u64(max(u32))/16 {
		return .Invalid_Argument
	}
	arena, arena_err := vk.descriptor_arena_create(&executor.ctx, u32(set_count), u32(set_count*16))
	if arena_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, arena_err)
	}
	batch.descriptors = arena
	return .None
}

// qwen4_vk_hybrid_batch_alias_buffer points `dst` at `owner`'s allocation
// with `dst`'s own logical element count: descriptor ranges and copies use
// the logical size, the allocation is the owner's, and destroy frees it
// once through the owner (aliases are never in a destroy list).
@(private)
qwen4_vk_hybrid_batch_alias_buffer :: proc(dst, owner: ^vk.Buffer, elems: int) {
	dst^ = owner^
	dst.size = u64(elems)*size_of(f32)
}

@(private)
Qwen4_Vk_Hybrid_Buffer_Spec :: struct {
	buffer: ^vk.Buffer,
	kind:   vk.Buffer_Kind,
	elems:  int,
}

// QWEN4_VK_QSA_SCORE_WORDS bounds the pool scores of a prefill slice (48 MiB): 300
// rows at 160K tokens, more than one submission takes. The scores of a whole
// 2048-row chunk would use 312 MiB there.
@(private)
QWEN4_VK_QSA_SCORE_WORDS :: 12 << 20
@(private)
QWEN4_VK_QSA_MIN_SCORE_ROWS :: 64

@(private)
qwen4_vk_hybrid_batch_qsa_words :: proc(cfg: ^Qwen4_Config, capacity, tokens: int) -> (scores, list: int) {
	scores, list = qwen4_vk_qsa_scratch_words(cfg, capacity, tokens)
	// Prefill scores one slice of rows at a time and selects from it at once.
	pools := max(qwen4_state_pool_count(cfg, capacity), 1)
	scores = min(scores, max(QWEN4_VK_QSA_SCORE_WORDS, QWEN4_VK_QSA_MIN_SCORE_ROWS*pools))
	splits := qwen4_vk_hybrid_qsa_decode_splits(min(capacity, cpu.QWEN4_QSA_TOP_K + max(qwen4_state_compress_ratio(cfg), 1)))
	scores = max(scores, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY * splits * cfg.head_count * (cfg.key_length + 2))
	return
}

@(private)
qwen4_vk_hybrid_batch_specs :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	capacity: int,
	gpu_router: bool,
	max_tok: int,
) -> [35]Qwen4_Vk_Hybrid_Buffer_Spec {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	streams := cfg.hc_count
	hidden := streams*width
	low := cfg.hc_low_rank
	qk_dim := cfg.head_count*cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank*cfg.ssm_state_size
	conv_channels := 2*qk_dim+2*v_dim
	kv_dim := cfg.head_count_kv*cfg.key_length
	q_dim := cfg.head_count*cfg.key_length
	idx_q_dim := cfg.indexer_head_count*cfg.indexer_key_length
	// Sized for the physical capacity: QSA scores every visible pool before
	// selecting top-k, so the scratch must cover the whole bound capacity.
	score_words, list_words := qwen4_vk_hybrid_batch_qsa_words(cfg, capacity, max_tok)
	ple_in := max(2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length, 1)
	dev := vk.Buffer_Kind.Device_Local
	host := vk.Buffer_Kind.Host_Visible
	readback := vk.Buffer_Kind.Readback
	// Only owning buffers are allocated. Every other token-major buffer is a
	// phase alias sharing an owner's handle at its own logical size:
	// the phases within one layer submission, and across
	// the dense/MoE/head submissions, never hold two aliased logical buffers
	// live at once, and a barrier or a waited submission always separates a
	// write into an alias from the next phase's reads of the same memory.
	// Owners are sized for the largest logical buffer they carry.
	moe_ff := max(cfg.expert_ff_len, cfg.shared_ff_len)
	moe_out_elems := width*cfg.expert_used_count*max_tok
	shared_kind := dev
	for &layer in executor.layers {
		if !layer.shared_gpu {
			shared_kind = host
			break
		}
	}
	route_elems := max_tok*cfg.expert_used_count
	specs := [35]Qwen4_Vk_Hybrid_Buffer_Spec{
		{&batch.res_b, dev, hidden*max_tok},
		{&batch.normed_down_b, dev, hidden*max_tok},
		{&batch.normed_mix_b, dev, hidden*max_tok},
		{&batch.gate_b, dev, hidden*max_tok},
		// A FITQ window keeps the partial sums of its mixers here.
		{&batch.proj_low_b, dev, max(low*vk.gemm_split_tokens(low, max_tok), vk.fitq_dense_hc_partial_words(low)*min(max_tok, vk.FITQ_DENSE_MAX_WINDOW))},
		{&batch.inject_b, dev, streams*vk.gemm_split_tokens(streams, max_tok)},
		{&batch.attn_mixed_b, dev, width*max_tok},
		{&batch.ffn_mixed_b, dev, width*max_tok},
		{&batch.gdn_conv_in_b, dev, max(conv_channels, 2*q_dim)*max_tok},
		{&batch.gdn_beta_b, dev, 2*cfg.ssm_time_step_rank*max_tok},
		{&batch.gdn_out_b, dev, max(v_dim, q_dim)*max_tok},
		{&batch.k_buf_b, dev, kv_dim*max_tok},
		{&batch.v_buf_b, dev, kv_dim*max_tok},
		{&batch.idx_q_b, dev, idx_q_dim*max_tok},
		{&batch.idx_k_b, dev, cfg.indexer_key_length*max_tok+4*(max_tok+1)},
		{&batch.ple_gates_b, dev, streams*max_tok},
		{&batch.moe_out_b, dev, moe_out_elems},
		{&batch.moe_gate_b, dev, moe_ff*max_tok},
		{&batch.moe_up_b, dev, moe_ff*max_tok},
		{&batch.moe_sw_b, dev, moe_ff*max_tok},
		{&batch.score_b, dev, score_words},
		{&batch.list_b, dev, list_words},
		{&batch.ffn_read_b, readback, width*max_tok},
		{&batch.res_read_b, readback, hidden*QWEN4_VK_HYBRID_BATCH_MAX_VERIFY},
		{&batch.ple_emb_b, host, ple_in*max_tok},
		{&batch.logits_b, readback, cfg.vocab_size*QWEN4_VK_HYBRID_BATCH_SCORE_TOKENS},
		{&batch.argmax_part_b, readback, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY*qwen4_vk_hybrid_batch_ceil(cfg.vocab_size, 1024)*2},
		{&batch.ones_b, host, low*max_tok},
		{&batch.combine_routes_b, host, max_tok*cfg.expert_used_count*2},
		{&batch.combine_shared_b, shared_kind, max_tok*width},
		{&batch.row_ids_b, .Host_Visible, route_elems+max_tok},
		{}, {}, {}, {},
	}
	if gpu_router {
		specs[31] = {&batch.router_logits_b, dev, cfg.expert_count*vk.gemm_split_tokens(cfg.expert_count, max_tok)}
		specs[32] = {&batch.router_ids_b, readback, route_elems}
		specs[33] = {&batch.router_weights_b, readback, route_elems}
	}
	if executor.hadamard_enabled {
		specs[34] = {&batch.moe_mixed_rot_b, dev, width*max_tok}
	}
	return specs
}

@(private)
qwen4_vk_hybrid_batch_device_bytes_at :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, tokens: int) -> u64 {
	batch: Qwen4_Vk_Hybrid_Batch
	total := u64(8 << 20)
	for spec in qwen4_vk_hybrid_batch_specs(executor, &batch, executor.kv_initial_rows, true, tokens) {
		if spec.kind == .Device_Local || spec.kind == .Device_Mapped {
			total = saturating_add(total, u64(spec.elems)*size_of(f32))
		}
	}
	slots := qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride, executor.plan_budget_bytes)
	return saturating_add(total, u64(slots)*executor.slab_stride)
}

Qwen4_Borrow_Windows :: struct {
	tokens: int,
	buffers: [36]vk.Buffer,
}

qwen4_borrow_carve :: proc(
	chunks: []vk.Buffer, slabs: []Qwen4_Vk_Hybrid_Slab, sizes: [36]u64,
	residual_row_bytes: u64 = 0, residual_limit: u64 = 0,
) -> (windows: Qwen4_Borrow_Windows, head: int, ok: bool) {
	remaining := sizes
	head = len(slabs)
	for {
		largest := 0
		for size, index in remaining {
			if size > remaining[largest] {
				largest = index
			}
		}
		size := remaining[largest]
		if size == 0 {
			return windows, head, true
		}
		remaining[largest] = 0
		for chunk := len(chunks)-1; chunk >= 0; chunk -= 1 {
			owner := chunks[chunk]
			end := owner.size
			for window in windows.buffers {
				if window.size > 0 && window.handle == owner.handle {
					end = min(end, window.base)
				}
			}
			if largest == 0 && residual_limit != 0 {
				end = min(end, residual_limit)
			}
			if size > end {
				continue
			}
			base := (end-size) &~ u64(255)
			if largest == 0 && residual_row_bytes != 0 {
				base -= base%residual_row_bytes
				for base%256 != 0 {
					if base < residual_row_bytes {
						base = 0
						break
					}
					base -= residual_row_bytes
				}
			}
			windows.buffers[largest] = vk.Buffer{handle = owner.handle, kind = .Device_Local, base = base, size = size}
			for head > 0 {
				slab := slabs[head-1]
				if slab.chunk < chunk || (slab.chunk == chunk && head < len(slabs) &&
				   slabs[head].chunk == chunk && slabs[head].offset <= base) {
					break
				}
				head -= 1
			}
			break
		}
		if windows.buffers[largest].size == 0 {
			return {}, 0, false
		}
	}
}

qwen4_vk_hybrid_drain_borrow_refill :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, max_refills := 12,
) -> (count: int, err: Qwen4_Vk_Hybrid_Error) {
	manager := &executor.residency
	ring := &executor.promotion_ring
	if executor.borrow_active || ring.timeline == 0 {
		return 0, .None
	}
	for count < max_refills && vk.transfer_ring_available(ring) > 0 {
		layer, expert, ok := residency_borrow_refill_next(manager)
		if !ok {
			break
		}
		slab := residency_open_slab(manager, int(layer), int(expert))
		if slab < 0 {
			continue
		}
		entry := manager.borrow_refill[manager.borrow_refill_cursor-1]
		residency_place_expert(manager, slab, int(layer), int(expert), entry.prefill_hits)
		residency_reserve_upload(manager, slab)
		qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
		if !manager.slabs[slab].occupant {
			break
		}
		count += 1
	}
	return count, .None
}

qwen4_vk_hybrid_borrow_restore :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	if !executor.borrow_active {
		return
	}
	manager := &executor.residency
	residency_set_slab_limit(manager, min(executor.borrow_saved_slabs, residency_total_for_budget(manager, manager.vram_budget_bytes)))
	residency_borrow_refill_prepare(manager)
	executor.borrow_active = false
	executor.borrow_saved_slabs = 0
	executor.borrow_head_slabs = 0
	executor.borrow_windows = {}
}

qwen4_vk_hybrid_slab_borrow_release :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil || !executor.borrow_active {
		return .None
	}
	qwen4_vk_hybrid_batch_wait_pending(executor) or_return
	qwen4_vk_hybrid_drain_promotions(executor) or_return
	qwen4_vk_hybrid_batch_destroy(executor)
	return .None
}

qwen4_vk_hybrid_slab_borrow_acquire :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, chunk_tokens: int,
) -> (acquired: bool, err: Qwen4_Vk_Hybrid_Error) {
	if executor.borrow_active {
		return true, .None
	}
	// The windows would land on slabs that may have no memory behind them.
	if len(executor.sparse_slabs) > 0 {
		return false, .None
	}
	bind := &executor.trunk_bind
	probe: Qwen4_Vk_Hybrid_Batch
	specs := qwen4_vk_hybrid_batch_specs(executor, &probe, bind.max_seq, qwen4_router_on_gpu(executor.router_mode), chunk_tokens)
	sizes: [36]u64
	for spec, index in specs {
		if spec.buffer != nil && spec.kind == .Device_Local {
			sizes[index] = u64(spec.elems)*size_of(f32)
		}
	}
	sizes[len(specs)] = u64(qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride, executor.plan_budget_bytes))*executor.slab_stride
	row_bytes := sizes[0]/u64(chunk_tokens)
	windows, head, fits := qwen4_borrow_carve(
		executor.slab_pool, executor.slabs, sizes, row_bytes, u64(executor.ctx.caps.max_storage_buffer_range),
	)
	if !fits {
		return false, .None
	}
	qwen4_vk_hybrid_wait_pending(executor) or_return
	qwen4_vk_hybrid_drain_promotions(executor) or_return
	manager := &executor.residency
	saved := manager.total_slabs
	head = min(saved, head)
	manager.borrow_refill_len = 0
	manager.record_shrink = true
	if executor.residency_profile != nil {
		manager.borrow_profile = executor.residency_profile.scores
	}
	residency_set_slab_limit(manager, head, for_borrow = true)
	manager.borrow_profile = nil
	manager.record_shrink = false
	if manager.total_slabs > head {
		residency_set_slab_limit(manager, saved)
		residency_borrow_refill_prepare(manager)
		return false, .None
	}
	qwen4_vk_hybrid_batch_destroy(executor)
	executor.borrow_active = true
	executor.borrow_saved_slabs = saved
	executor.borrow_head_slabs = head
	executor.borrow_windows = windows
	executor.borrow_windows.tokens = chunk_tokens
	if build_err := qwen4_vk_hybrid_batch_ensure(executor, bind.state, borrowed = true); build_err != .None {
		qwen4_vk_hybrid_borrow_restore(executor)
		return false, build_err
	}
	return true, .None
}

@(private)
qwen4_vk_hybrid_batch_alloc_buffers :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	state: ^Qwen4_State,
) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Compute)
	cfg := &executor.weights.cfg
	max_tok := executor.borrow_windows.tokens if batch.borrowed else qwen4_vk_hybrid_batch_rows(executor)
	batch.max_tokens = max_tok
	batch.has_ple = len(cfg.ple.layers) > 0
	width := cfg.embedding_length
	hidden := cfg.hc_count*width
	q_dim := cfg.head_count*cfg.key_length
	dev := vk.Buffer_Kind.Device_Local
	specs := qwen4_vk_hybrid_batch_specs(executor, batch, executor.trunk_bind.max_seq, qwen4_router_on_gpu(executor.router_mode), max_tok)
	for spec, index in specs {
		if spec.buffer == nil {
			continue
		}
		if spec.elems <= 0 {
			return .Invalid_Argument
		}
		if batch.borrowed && spec.kind == .Device_Local {
			spec.buffer^ = executor.borrow_windows.buffers[index]
		} else if err := qwen4_vk_hybrid_create_buffer(executor, spec.buffer, u64(spec.elems)*size_of(f32), spec.kind); err != .None {
			return err
		}
	}
	// Phase aliases: PLE scratch rides the pre-mix scratch (the PLE block
	// finishes before the attention pre-mix in the same submission), and the
	// width row cycles through attn_mixed (PLE value, attention mix, core
	// output, MoE bucket/gather/shared-down, head row, previous layer output)
	// in submission order. QSA rows ride the recurrent-only GDN buffers
	// (`q_packed_b` on `gdn_conv_in_b` and `attn_out_b` on `gdn_out_b`,
	// disjoint so interleaved QSA op 4 reads Q|gate from `q_packed_b` while
	// writing `attn_out_b`), and the shared-expert rows ride the routed-expert
	// rows.
	qwen4_vk_hybrid_batch_alias_buffer(&batch.ple_key_b, &batch.normed_down_b, hidden*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.ple_gated_b, &batch.normed_mix_b, hidden*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.ple_norm_b, &batch.gate_b, hidden*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.ple_val_b, &batch.attn_mixed_b, width*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.layer_out_b, &batch.attn_mixed_b, width*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.moe_bucket_b, &batch.attn_mixed_b, width*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.head_b, &batch.attn_mixed_b, width*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.moe_layer_b, &batch.attn_mixed_b, width*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.moe_in_b, &batch.attn_mixed_b, width*max_tok)
	batch.row_ids_identity = max_tok*cfg.expert_used_count
	row_ids := slice.from_ptr((^u32)(batch.row_ids_b.mapped), batch.row_ids_identity+max_tok)
	for &value, index in row_ids[batch.row_ids_identity:] {
		value = u32(index)
	}
	qwen4_vk_hybrid_batch_alias_buffer(&batch.q_packed_b, &batch.gdn_conv_in_b, 2*q_dim*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.attn_out_b, &batch.gdn_out_b, q_dim*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.sh_gate_b, &batch.moe_gate_b, cfg.shared_ff_len*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.sh_up_b, &batch.moe_up_b, cfg.shared_ff_len*max_tok)
	qwen4_vk_hybrid_batch_alias_buffer(&batch.sh_sw_b, &batch.moe_sw_b, cfg.shared_ff_len*max_tok)
	// Layer zero consumes the embedding before the FFN readback reuses its
	// storage. Routing then copies the activations out before the CPU partial
	// occupies the slot until the next combine.
	qwen4_vk_hybrid_batch_alias_buffer(&batch.embd_b, &batch.ffn_read_b, width*max_tok)
	ones := slice.from_ptr((^f32)(batch.ones_b.mapped), int(batch.ones_b.size)/size_of(f32))
	for &value in ones {
		value = 1.0
	}
	// The offload tier needs a real slab to copy an expert into, so it exists
	// only when the executor has slabs at all; the slot count follows the
	// staging budget and the executor's slab stride.
	if (len(executor.slabs) > 0 || executor.fitq_vk != nil) && executor.slab_stride > 0 {
		slots := int(QWEN4_VK_HYBRID_BATCH_OFFLOAD_STAGING_BYTES/executor.slab_stride)
		slots = clamp(slots, 1, QWEN4_VK_HYBRID_BATCH_OFFLOAD_MAX_SLOTS)
		scratch_slots := qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride, executor.plan_budget_bytes)
		if batch.borrowed {
			batch.offload_scratch = executor.borrow_windows.buffers[len(specs)]
		} else if err := qwen4_vk_hybrid_create_buffer(executor, &batch.offload_scratch, u64(scratch_slots)*executor.slab_stride, dev); err != .None {
			scratch_slots = 1
			if fallback_err := qwen4_vk_hybrid_create_buffer(executor, &batch.offload_scratch, executor.slab_stride, dev); fallback_err != .None {
				return fallback_err
			}
		}
		stream_slots := clamp(max(slots, 2), 1, vk.TRANSFER_STREAM_MAX_SLOTS)
		if executor.ctx.has_dedicated_transfer && executor.ctx.caps.timeline_semaphore {
			stream_err := vk.transfer_stream_init(&executor.ctx, &batch.offload_stream, executor.slab_stride, stream_slots)
			if stream_err == .Device_Lost {
				return qwen4_vk_hybrid_vk_failure(executor, stream_err)
			}
		}
		if !vk.transfer_stream_active(&batch.offload_stream) {
			if err := qwen4_vk_hybrid_create_buffer(executor, &batch.offload_staging, u64(max(slots, 2))*executor.slab_stride, vk.Buffer_Kind.Staging); err != .None {
				return err
			}
		}
		batch.offload_slots = slots
		batch.offload_scratch_slots = scratch_slots
	}

	if _, stage_bytes := qwen4_kv_stage_layout(executor, executor.trunk_bind.max_seq); stage_bytes > 0 && !batch.borrowed {
		vk_error := executor.last_vk_error
		if err := qwen4_vk_hybrid_create_buffer(executor, &batch.kv_stage_b, stage_bytes, dev); err != .None {
			executor.last_vk_error = vk_error
		}
	}

	batch.argmax_groups = qwen4_vk_hybrid_batch_ceil(cfg.vocab_size, 1024)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_alloc_set_array :: proc(
	dst: ^[]vulkan.DescriptorSet,
	count: int,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> bool {
	values, alloc_err := make([]vulkan.DescriptorSet, count, allocator, loc)
	if alloc_err != nil {
		return false
	}
	dst^ = values
	return true
}

@(private)
qwen4_vk_hybrid_batch_alloc_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	allocator := batch.allocator
	layers := len(executor.layers)
	mixers := layers*2+1
	shared_bias, shared_bias_err := make([][QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]vulkan.DescriptorSet, layers, allocator, loc)
	if shared_bias_err != nil {
		return .Out_Of_Memory
	}
	batch.shared_bias = shared_bias
	sets_ok := true
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_norm, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_mix, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_down_low, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_down_inj, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_up, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_post, layers*2, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_fused_down, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.hc_fused_up, mixers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_qkv, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_beta, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_gdn_out, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_q, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_k, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_v, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_qsa_out, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_idx_q, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_idx_k, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_ple_key, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_ple_val, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_sh_gate, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_sh_up, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_sh_down, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.sh_gate_up_set, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.gdn_sets, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.qsa_set, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.qsa_stage_set, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.ple_set, layers, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.slab_gate, len(executor.slabs), allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.slab_up, len(executor.slabs), allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.slab_down, len(executor.slabs), allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.output_gemv, batch.max_tokens, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.output_gemv_b, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY, allocator, loc)
	sets_ok = sets_ok && qwen4_vk_hybrid_batch_alloc_set_array(&batch.shared_bias_batch, layers, allocator, loc)
	if !sets_ok {
		return .Out_Of_Memory
	}
	if qwen4_router_on_gpu(executor.router_mode) {
		if !qwen4_vk_hybrid_batch_alloc_set_array(&batch.proj_router, layers, allocator, loc) {
			return .Out_Of_Memory
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_make_gemm_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	weight: ^vk.Buffer,
	weight_offset: u64,
	act: ^vk.Buffer,
	out: ^vk.Buffer,
) -> (vulkan.DescriptorSet, Qwen4_Vk_Hybrid_Error) {
	pipe_kernel := kernel
	if batch.gemm_pipes[int(pipe_kernel)].pipeline == 0 {
		pipe_kernel = .Q8_0
	}
	ranges := [3]vk.Buffer_Range{
		qwen4_vk_hybrid_batch_range(weight, weight_offset, weight.size-weight_offset),
		qwen4_vk_hybrid_batch_whole(act),
		qwen4_vk_hybrid_batch_whole(out),
	}
	return qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.gemm_pipes[int(pipe_kernel)], ranges[:])
}

// Qwen4_Vk_Hybrid_Batch_Expert_Sets is one resident expert's gate/up/down
// descriptor triple: the three GEMM sets that read an expert's weights from a
// slab (or from the offload scratch slab) and write the bucket's rows.
@(private)
Qwen4_Vk_Hybrid_Batch_Expert_Sets :: struct {
	gate, up, down: vulkan.DescriptorSet,
}

// qwen4_vk_hybrid_batch_make_expert_sets binds `buffer` at `offset` with the
// slab layout `qwen4_vk_hybrid_upload_expert` writes: gate, then up, then down
// at `executor.{gate,up,down}_capacity`.
// QWEN4_VK_HYBRID_GROUPED_MAX_TILES is the backing tile-table capacity for one
// projection in one grouped submission; adaptive runtime caps stay <= this.
@(private)
QWEN4_VK_HYBRID_GROUPED_MAX_TILES :: 8192

// QWEN4_VK_HYBRID_GROUPED_TILE_BYTES stores a 128-row tile descriptor.
// Each descriptor feeds two workgroups of 64 matrix rows in `gemm.bento`.
@(private)
QWEN4_VK_HYBRID_GROUPED_TILE_BYTES :: 32

// qwen4_vk_hybrid_batch_grouped_region is the byte offset of the tile
// table for `projection` (0 gate, 1 up, 2 down) of expert submit `slot`.
@(private)
qwen4_vk_hybrid_batch_grouped_region :: proc(slot, projection: int) -> u64 {
	return u64(slot*3+projection)*QWEN4_VK_HYBRID_GROUPED_MAX_TILES*QWEN4_VK_HYBRID_GROUPED_TILE_BYTES
}

// qwen4_vk_hybrid_batch_create_grouped_sets allocates the tile tables and
// binds one set per slab chunk, projection and submit slot. It leaves the
// grouped path off when no grouped pipeline loaded.
@(private)
qwen4_vk_hybrid_batch_create_grouped_sets :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Compute)
	layout: ^vk.Compute_Pipeline
	for &pipeline in batch.grouped_pipes {
		if pipeline.pipeline != 0 {
			layout = &pipeline
			break
		}
	}
	if layout == nil || len(executor.slab_pool) == 0 {
		return .None
	}
	// Sets are rebound on every call (the batch buffers they name may have
	// been reallocated); the tile tables and the set array are made once.
	if batch.grouped_tiles.handle == 0 {
		tile_bytes := qwen4_vk_hybrid_batch_grouped_region(2, 0)
		qwen4_vk_hybrid_create_buffer(executor, &batch.grouped_tiles, tile_bytes, .Host_Visible, {.STORAGE_BUFFER}) or_return
	}
	chunks := len(executor.slab_pool)
	if qwen4_vk_hybrid_batch_sdma_active(batch) &&
	   batch.offload_scratch_slots >= 4 && batch.offload_scratch.size <= u64(executor.ctx.caps.max_storage_buffer_range) {
		chunks += 1
	}
	if len(batch.grouped_sets) != chunks {
		delete(batch.grouped_sets, batch.allocator)
		sets, sets_err := make([][3][2]vulkan.DescriptorSet, chunks, batch.allocator)
		if sets_err != nil {
			return .Out_Of_Memory
		}
		batch.grouped_sets = sets
	}
	region := u64(QWEN4_VK_HYBRID_GROUPED_MAX_TILES*QWEN4_VK_HYBRID_GROUPED_TILE_BYTES)
	for &chunk_sets, chunk in batch.grouped_sets {
		weights := &batch.offload_scratch
		if chunk < len(executor.slab_pool) {
			weights = &executor.slab_pool[chunk]
		}
		for projection in 0 ..< 3 {
			routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
			act := projection == 2 ? &batch.moe_sw_b : routed_in
			out := projection == 0 ? &batch.moe_gate_b : (projection == 1 ? &batch.moe_up_b : &batch.moe_out_b)
			for slot in 0 ..< 2 {
				ranges := [5]vk.Buffer_Range{
					qwen4_vk_hybrid_batch_whole(weights),
					qwen4_vk_hybrid_batch_whole(act),
					qwen4_vk_hybrid_batch_whole(out),
					qwen4_vk_hybrid_batch_range(&batch.grouped_tiles, qwen4_vk_hybrid_batch_grouped_region(slot, projection), region),
					qwen4_vk_hybrid_batch_whole(&batch.row_ids_b),
				}
				set, err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, layout, ranges[:])
				if err != .None {
					return err
				}
				chunk_sets[projection][slot] = set
			}
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_make_expert_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layout: ^Qwen4_Slab_Layout,
	buffer: ^vk.Buffer,
	offset: u64,
	gate_kernel, up_kernel, down_kernel: Qwen4_Vk_Hybrid_Gemv,
) -> (sets: Qwen4_Vk_Hybrid_Batch_Expert_Sets, err: Qwen4_Vk_Hybrid_Error) {
	gate_ranges := [3]vk.Buffer_Range{
		qwen4_vk_hybrid_batch_range(buffer, offset, layout.gate_capacity),
		qwen4_vk_hybrid_batch_whole(&batch.moe_in_b),
		qwen4_vk_hybrid_batch_whole(&batch.moe_gate_b),
	}
	sets.gate, err = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.gemm_pipes[int(gate_kernel)], gate_ranges[:])
	if err != .None {
		return sets, err
	}
	up_ranges := [3]vk.Buffer_Range{
		qwen4_vk_hybrid_batch_range(buffer, offset+layout.up_offset, layout.up_capacity),
		qwen4_vk_hybrid_batch_whole(&batch.moe_in_b),
		qwen4_vk_hybrid_batch_whole(&batch.moe_up_b),
	}
	sets.up, err = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.gemm_pipes[int(up_kernel)], up_ranges[:])
	if err != .None {
		return sets, err
	}
	down_ranges := [3]vk.Buffer_Range{
		qwen4_vk_hybrid_batch_range(buffer, offset+layout.down_offset, layout.down_capacity),
		qwen4_vk_hybrid_batch_whole(&batch.moe_sw_b),
		qwen4_vk_hybrid_batch_whole(&batch.moe_bucket_b),
	}
	sets.down, err = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.gemm_pipes[int(down_kernel)], down_ranges[:])
	return sets, err
}

@(private)
qwen4_vk_hybrid_batch_create_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	state: ^Qwen4_State,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	tb := &executor.trunk_buffers
	layers := len(executor.layers)
	width := cfg.embedding_length
	low := cfg.hc_low_rank
	max_tok := batch.max_tokens
	if bind.recurrent.handle == 0 || bind.conv.handle == 0 {
		return .Unsupported_Weights
	}
	// Global sets.
	{
		ranges := [3]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
			qwen4_vk_hybrid_batch_whole(&batch.ones_b),
			qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
		}
		set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.swiglu, ranges[:])
		if set_err != .None {
			return set_err
		}
		batch.hc_silu_set = set
	}
	{
		ranges := [3]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.moe_gate_b),
			qwen4_vk_hybrid_batch_whole(&batch.moe_up_b),
			qwen4_vk_hybrid_batch_whole(&batch.moe_sw_b),
		}
		set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.swiglu, ranges[:])
		if set_err != .None {
			return set_err
		}
		batch.moe_swiglu_set = set
	}
	{
		ranges := [3]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.sh_gate_b),
			qwen4_vk_hybrid_batch_whole(&batch.sh_up_b),
			qwen4_vk_hybrid_batch_whole(&batch.sh_sw_b),
		}
		set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.swiglu, ranges[:])
		if set_err != .None {
			return set_err
		}
		batch.sh_swiglu_set = set
	}
	{
		ranges := [9]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.res_b),
			qwen4_vk_hybrid_batch_whole(&executor.head_norm),
			qwen4_vk_hybrid_batch_whole(&executor.head_down),
			qwen4_vk_hybrid_batch_whole(&executor.head_up),
			qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
			qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
			qwen4_vk_hybrid_batch_whole(&batch.head_b),
			qwen4_vk_hybrid_batch_whole(&batch.inject_b),
			qwen4_vk_hybrid_batch_whole(&batch.embd_b),
		}
		set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_fused, ranges[:])
		if set_err != .None {
			return set_err
		}
		batch.expand_set = set
	}
	// Output sets.
	if executor.output_weight.handle != 0 {
		set, set_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, executor.output_kernel, &executor.output_weight, 0, &batch.head_b, &batch.logits_b)
		if set_err != .None {
			return set_err
		}
		batch.output_gemm = set
		for token in 0 ..< max_tok {
			ranges := [3]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&executor.output_weight),
				qwen4_vk_hybrid_batch_range(&batch.head_b, u64(token*width)*size_of(f32), u64(width)*size_of(f32)),
				qwen4_vk_hybrid_batch_whole(&tb.logits_buf),
			}
			gemv_set, gemv_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.gemv[int(executor.output_kernel)], ranges[:])
			if gemv_err != .None {
				return gemv_err
			}
			batch.output_gemv[token] = gemv_set
		}
		for token in 0 ..< QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
			ranges := [3]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&executor.output_weight),
				qwen4_vk_hybrid_batch_range(&batch.head_b, u64(token*width)*size_of(f32), u64(width)*size_of(f32)),
				qwen4_vk_hybrid_batch_whole(&batch.logits_b),
			}
			gemv_set, gemv_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.gemv[int(executor.output_kernel)], ranges[:])
			if gemv_err != .None {
				return gemv_err
			}
			batch.output_gemv_b[token] = gemv_set
		}
	}
	if batch.argmax_pipe.pipeline != 0 && batch.logits_b.handle != 0 && batch.argmax_part_b.handle != 0 {
		arg_ranges := [2]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.logits_b),
			qwen4_vk_hybrid_batch_whole(&batch.argmax_part_b),
		}
		arg_set, arg_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.argmax_pipe, arg_ranges[:])
		if arg_err != .None {
			return arg_err
		}
		batch.argmax_set = arg_set
	}
	// Slab GEMM sets (one layout pipeline per matrix kind from block 0; every
	// GEMM pipeline declares the same three bindings). The offload scratch
	// slab binds them the same way over its own allocation.
	if len(executor.slabs) > 0 && len(executor.layers) > 0 {
		block0 := &executor.weights.blocks[0]
		gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block0.ffn_gate_exps.dtype)
		up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(block0.ffn_up_exps.dtype)
		down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block0.ffn_down_exps.dtype)
		if batch.gemm_pipes[int(gate_kernel)].pipeline == 0 {
			gate_kernel = .Q8_0
		}
		if batch.gemm_pipes[int(up_kernel)].pipeline == 0 {
			up_kernel = .Q8_0
		}
		if batch.gemm_pipes[int(down_kernel)].pipeline == 0 {
			down_kernel = .Q8_0
		}
		_ = gate_ok
		_ = up_ok
		_ = down_ok
		for &slab, slab_index in executor.slabs {
			layout := qwen4_slab_layout_for(&executor.residency, slab_index)
			slab_sets, slab_sets_err := qwen4_vk_hybrid_batch_make_expert_sets(
				executor, batch, &layout, &executor.slab_pool[slab.chunk], slab.offset,
				gate_kernel, up_kernel, down_kernel,
			)
			if slab_sets_err != .None {
				return slab_sets_err
			}
			batch.slab_gate[slab_index] = slab_sets.gate
			batch.slab_up[slab_index] = slab_sets.up
			batch.slab_down[slab_index] = slab_sets.down
		}
		if batch.offload_slots > 0 && batch.offload_scratch_slots > 0 {
			for scratch_slot in 0 ..< batch.offload_scratch_slots {
				offload_sets, offload_err := qwen4_vk_hybrid_batch_make_expert_sets(
					executor, batch, &executor.scratch_layout, &batch.offload_scratch, u64(scratch_slot)*executor.slab_stride,
					gate_kernel, up_kernel, down_kernel,
				)
				if offload_err != .None {
					return offload_err
				}
				batch.offload_gate[scratch_slot] = offload_sets.gate
				batch.offload_up[scratch_slot] = offload_sets.up
				batch.offload_down[scratch_slot] = offload_sets.down
			}
			qwen4_vk_hybrid_batch_make_offload_indexed_sets(executor, batch) or_return
		}
		qwen4_vk_hybrid_batch_create_grouped_sets(executor, batch) or_return
	}
	idx_dim := cfg.indexer_key_length
	// Windows into the physical caches: the bound capacity, not the state's
	// logical ceiling (which may be far larger than what is allocated).
	capacity := bind.max_seq
	pools := max(qwen4_state_pool_count(cfg, capacity), 1)
	k_layer := u64(capacity)*qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_k)
	v_layer := u64(capacity)*qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_v)
	idx_bytes := qwen4_vk_hybrid_qsa_index_bytes(idx_dim)
	idx_raw_layer := u64(capacity*idx_dim)*idx_bytes
	idx_pool_layer := u64(pools*idx_dim)*idx_bytes
	if qwen4_router_on_gpu(executor.router_mode) {
		ranges := [3]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.router_logits_b),
			qwen4_vk_hybrid_batch_whole(&batch.router_ids_b),
			qwen4_vk_hybrid_batch_whole(&batch.router_weights_b),
		}
		set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.route, ranges[:])
		if set_err != .None {
			return set_err
		}
		batch.router_set = set
	}
	for layer in 0 ..< layers {
		block := &executor.weights.blocks[layer]
		layer_data := &executor.layers[layer]
		tw := &layer_data.trunk_weights
		ts := &layer_data.trunk_sets
		mixers: [2]struct {
			norm_s:  ^vk.Buffer,
			norm:    ^vk.Buffer,
			down_w:  ^vk.Buffer,
			up_w:    ^vk.Buffer,
			down_k:  Qwen4_Vk_Hybrid_Gemv,
			up_k:    Qwen4_Vk_Hybrid_Gemv,
			down_v:  Tensor_View,
			mixed:   ^vk.Buffer,
			post_in: ^vk.Buffer,
		} = {
			{&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm_Scaled)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)], layer_data.hc_attn_down_kernel, layer_data.hc_attn_up_kernel, block.hc_attn_down_inject, &batch.attn_mixed_b, &batch.layer_out_b},
			{&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm_Scaled)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)], &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)], layer_data.hc_ffn_down_kernel, layer_data.hc_ffn_up_kernel, block.hc_ffn_down_inject, &batch.ffn_mixed_b, &batch.moe_layer_b},
		}
		for mixer, mixer_index in mixers {
			set_index := layer*2+mixer_index
			row_bytes := qwen4_vk_hybrid_weight_row_bytes(mixer.down_v.dtype, mixer.down_v.cols)
			if executor.fitq_vk == nil {
				low_set, low_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, mixer.down_k, mixer.down_w, 0, &batch.normed_down_b, &batch.proj_low_b)
				if low_err != .None {
					return low_err
				}
				batch.hc_down_low[set_index] = low_set
			}
			inj_offset := u64(0) if executor.fitq_vk != nil else u64(low)*row_bytes
			if (executor.fitq_vk != nil && mixer.down_w.size > 0) || (inj_offset > 0 && inj_offset < mixer.down_w.size) {
				inj_set, inj_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, mixer.down_k, mixer.down_w, inj_offset, &batch.normed_down_b, &batch.inject_b)
				if inj_err != .None {
					return inj_err
				}
				batch.hc_down_inj[set_index] = inj_set
			}
			if executor.fitq_vk == nil {
				up_set, up_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, mixer.up_k, mixer.up_w, 0, &batch.proj_low_b, &batch.gate_b)
				if up_err != .None {
					return up_err
				}
				batch.hc_up[set_index] = up_set
			}
			up_or_dummy := mixer.down_w if executor.fitq_vk != nil else mixer.up_w
			norm_ranges := [9]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(mixer.norm_s),
				qwen4_vk_hybrid_batch_whole(mixer.norm),
				qwen4_vk_hybrid_batch_whole(up_or_dummy),
				qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
				qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
				qwen4_vk_hybrid_batch_whole(mixer.mixed),
				qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
				qwen4_vk_hybrid_batch_whole(mixer.mixed),
			}
			norm_set, norm_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc, norm_ranges[:])
			if norm_err != .None {
				return norm_err
			}
			batch.hc_norm[set_index] = norm_set
			post_ranges := [9]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(mixer.norm),
				qwen4_vk_hybrid_batch_whole(mixer.down_w),
				qwen4_vk_hybrid_batch_whole(up_or_dummy),
				qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
				qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
				qwen4_vk_hybrid_batch_whole(mixer.mixed),
				qwen4_vk_hybrid_batch_whole(&batch.inject_b),
				qwen4_vk_hybrid_batch_whole(mixer.post_in),
			}
			post_set, post_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_fused, post_ranges[:])
			if post_err != .None {
				return post_err
			}
			batch.hc_post[set_index] = post_set
			if executor.fitq_vk == nil && qwen4_vk_hybrid_hc_premix_available(executor, mixer.down_k, mixer.up_k) {
				down_ranges := [6]vk.Buffer_Range{
					qwen4_vk_hybrid_batch_whole(&batch.res_b),
					qwen4_vk_hybrid_batch_whole(mixer.norm_s),
					qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
					qwen4_vk_hybrid_batch_whole(mixer.down_w),
					qwen4_vk_hybrid_batch_whole(&batch.inject_b),
					qwen4_vk_hybrid_batch_whole(mixer.post_in),
				}
				fdown_set, fdown_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_premix_down[mixer.down_k], down_ranges[:])
				if fdown_err != .None {
					return fdown_err
				}
				batch.hc_fused_down[set_index] = fdown_set
				up_ranges := [7]vk.Buffer_Range{
					qwen4_vk_hybrid_batch_whole(&batch.res_b),
					qwen4_vk_hybrid_batch_whole(mixer.norm),
					qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
					qwen4_vk_hybrid_batch_whole(mixer.up_w),
					qwen4_vk_hybrid_batch_whole(&batch.inject_b),
					qwen4_vk_hybrid_batch_whole(mixer.mixed),
					qwen4_vk_hybrid_batch_whole(mixer.post_in),
				}
				fup_set, fup_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_premix_up[mixer.up_k], up_ranges[:])
				if fup_err != .None {
					return fup_err
				}
				batch.hc_fused_up[set_index] = fup_set
			}
			mix_ranges := [9]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(mixer.norm),
				qwen4_vk_hybrid_batch_whole(mixer.down_w),
				qwen4_vk_hybrid_batch_whole(&batch.gate_b),
				qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
				qwen4_vk_hybrid_batch_whole(&batch.ones_b),
				qwen4_vk_hybrid_batch_whole(mixer.mixed),
				qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
				qwen4_vk_hybrid_batch_whole(mixer.mixed),
			}
			mix_set, mix_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc, mix_ranges[:])
			if mix_err != .None {
				return mix_err
			}
			batch.hc_mix[set_index] = mix_set
		}
		// Per-kind projection GEMM sets.
		proj_specs: [11]struct {
			stores: []vulkan.DescriptorSet,
			kernel: Qwen4_Vk_Hybrid_Gemv,
			weight: ^vk.Buffer,
			act:    ^vk.Buffer,
			out:    ^vk.Buffer,
		} = {
			{batch.proj_qkv, layer_data.gdn_qkv_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate)], &batch.attn_mixed_b, &batch.gdn_conv_in_b},
			{batch.proj_beta, layer_data.gdn_beta_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)], &batch.attn_mixed_b, &batch.gdn_beta_b},
			{batch.proj_gdn_out, layer_data.gdn_out_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)], &batch.gdn_out_b, &batch.layer_out_b},
			{batch.proj_q, layer_data.qsa_q_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q)], &batch.attn_mixed_b, &batch.q_packed_b},
			{batch.proj_k, layer_data.qsa_k_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K)], &batch.attn_mixed_b, &batch.k_buf_b},
			{batch.proj_v, layer_data.qsa_v_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V)], &batch.attn_mixed_b, &batch.v_buf_b},
			{batch.proj_qsa_out, layer_data.qsa_out_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output)], &batch.attn_out_b, &batch.layer_out_b},
			{batch.proj_idx_q, layer_data.qsa_idx_q_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q)], &batch.attn_mixed_b, &batch.idx_q_b},
			{batch.proj_idx_k, layer_data.qsa_idx_k_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K)], &batch.attn_mixed_b, &batch.idx_k_b},
			{batch.proj_ple_key, layer_data.ple_key_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key)], &batch.ple_emb_b, &batch.ple_key_b},
			{batch.proj_ple_val, layer_data.ple_val_kernel, &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value)], &batch.ple_emb_b, &batch.ple_val_b},
		}
		_ = ts
		for spec in proj_specs {
			if spec.stores == nil || spec.weight.handle == 0 {
				continue
			}
			set, set_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, spec.kernel, spec.weight, 0, spec.act, spec.out)
			if set_err != .None {
				return set_err
			}
			spec.stores[layer] = set
		}
		if qwen4_router_on_gpu(executor.router_mode) {
			router := &layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Router)]
			router_kernel := qwen4_vk_hybrid_router_kernel(executor, layer)
			set, set_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, router_kernel, router, 0, &batch.ffn_mixed_b, &batch.router_logits_b)
			if set_err != .None {
				return set_err
			}
			batch.proj_router[layer] = set
		}
		if layer_data.shared_gpu {
			for &bias_set, token in batch.shared_bias[layer] {
				row_bytes := u64(width)*size_of(f32)
				ranges := [3]vk.Buffer_Range{
					qwen4_vk_hybrid_batch_whole(&layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)]),
					qwen4_vk_hybrid_batch_range(&batch.ffn_mixed_b, u64(token)*row_bytes, row_bytes),
					qwen4_vk_hybrid_batch_whole(&batch.logits_b),
				}
				set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.gemv[int(Qwen4_Vk_Hybrid_Gemv.F32)], ranges[:])
				if set_err != .None {
					return set_err
				}
				bias_set = set
			}
			bias_batch_set, bias_batch_err := qwen4_vk_hybrid_batch_make_gemm_set(
				executor, batch, .F32, &layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)], 0,
				&batch.ffn_mixed_b, &batch.logits_b,
			)
			if bias_batch_err != .None {
				return bias_batch_err
			}
			batch.shared_bias_batch[layer] = bias_batch_set
		}
		if layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)].handle != 0 {
			sh_specs: [2]struct {
				stores: []vulkan.DescriptorSet,
				kernel: Qwen4_Vk_Hybrid_Gemv,
				weight: ^vk.Buffer,
				out:    ^vk.Buffer,
			} = {
				{batch.proj_sh_gate, layer_data.gate_kernel, &layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)], &batch.sh_gate_b},
				{batch.proj_sh_up, layer_data.up_kernel, &layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)], &batch.sh_up_b},
			}
			for spec in sh_specs {
				set, set_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, spec.kernel, spec.weight, 0, &batch.ffn_mixed_b, spec.out)
				if set_err != .None {
					return set_err
				}
				spec.stores[layer] = set
			}
			down_set, down_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, layer_data.down_kernel, &layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)], 0, &batch.sh_sw_b, &batch.combine_shared_b)
			if down_err != .None {
				return down_err
			}
			batch.proj_sh_down[layer] = down_set
			if block.ffn_gate_shexp.dtype == block.ffn_up_shexp.dtype &&
			   layer_data.gate_kernel == layer_data.up_kernel &&
			   width%256 == 0 {
				k := int(layer_data.gate_kernel)
				gate_up_pipe: ^vk.Compute_Pipeline
				if batch.gemm_gate_up_pipes[k].pipeline != 0 {
					gate_up_pipe = &batch.gemm_gate_up_pipes[k]
				} else if batch.gemm16_gate_up_pipes[k].pipeline != 0 {
					gate_up_pipe = &batch.gemm16_gate_up_pipes[k]
				} else if batch.gemm8_gate_up_pipes[k].pipeline != 0 {
					gate_up_pipe = &batch.gemm8_gate_up_pipes[k]
				}
				if gate_up_pipe != nil {
					gu_ranges := [4]vk.Buffer_Range{
						qwen4_vk_hybrid_batch_whole(&layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)]),
						qwen4_vk_hybrid_batch_whole(&layer_data.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)]),
						qwen4_vk_hybrid_batch_whole(&batch.ffn_mixed_b),
						qwen4_vk_hybrid_batch_whole(&batch.sh_sw_b),
					}
					gu_set, gu_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, gate_up_pipe, gu_ranges[:])
					if gu_err != .None {
						return gu_err
					}
					batch.sh_gate_up_set[layer] = gu_set
				}
			}
		}
		switch block.kind {
		case .Recurrent:
			ranges := qwen4_vk_hybrid_gdn_ranges(
				executor, batch, layer,
				qwen4_vk_hybrid_batch_whole(&batch.gdn_conv_in_b),
				qwen4_vk_hybrid_batch_whole(&batch.gdn_beta_b),
			)
			set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.gdn, ranges[:])
			if set_err != .None {
				return set_err
			}
			batch.gdn_sets[layer] = set
		case .Full_Attention, .Mtp:
			slot := u64(layer_data.attn_slot)
			ranges := [16]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.q_packed_b),
				qwen4_vk_hybrid_batch_whole(&batch.k_buf_b),
				qwen4_vk_hybrid_batch_whole(&batch.v_buf_b),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q_Norm)]),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K_Norm)]),
				qwen4_vk_hybrid_batch_range(&bind.k_cache, slot*bind.k_stride, k_layer),
				qwen4_vk_hybrid_batch_range(&bind.v_cache, slot*bind.v_stride, v_layer),
				qwen4_vk_hybrid_batch_whole(&batch.idx_q_b),
				qwen4_vk_hybrid_batch_range(&bind.idx_raw, slot*bind.idx_raw_stride, idx_raw_layer),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Iq_Norm)]),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Ik_Norm)]),
				qwen4_vk_hybrid_batch_range(&bind.idx_pool, slot*bind.idx_pool_stride, idx_pool_layer),
				qwen4_vk_hybrid_batch_whole(&batch.score_b),
				qwen4_vk_hybrid_batch_whole(&batch.list_b),
				qwen4_vk_hybrid_batch_whole(&batch.attn_out_b),
				qwen4_vk_hybrid_batch_whole(&batch.idx_k_b),
			}
			set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.qsa, ranges[:])
			if set_err != .None {
				return set_err
			}
			batch.qsa_set[layer] = set
			if batch.kv_stage_b.handle != 0 {
				v_offset, _ := qwen4_kv_stage_layout(executor, capacity)
				ranges[5] = qwen4_vk_hybrid_batch_range(&batch.kv_stage_b, 0, k_layer)
				ranges[6] = qwen4_vk_hybrid_batch_range(&batch.kv_stage_b, v_offset, v_layer)
				batch.qsa_stage_set[layer] = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.qsa, ranges[:]) or_return
			}
		}
		if block.has_ple {
			ranges := [13]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(&batch.ple_key_b),
				qwen4_vk_hybrid_batch_whole(&batch.ple_val_b),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Key)]),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Query)]),
				qwen4_vk_hybrid_batch_whole(&batch.ple_gated_b),
				qwen4_vk_hybrid_batch_whole(&batch.ple_gates_b),
				qwen4_vk_hybrid_batch_whole(&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Conv)]),
				qwen4_vk_hybrid_batch_whole(&bind.ple_conv_weight),
				qwen4_vk_hybrid_batch_whole(&bind.ple_conv),
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(&batch.ple_norm_b),
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
			}
			set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.ple, ranges[:])
			if set_err != .None {
				return set_err
			}
			batch.ple_set[layer] = set
		}
	}
	// Head mixer sets.
	if executor.head_down.handle != 0 && executor.head_up.handle != 0 {
		set_index := layers*2
		row_bytes := qwen4_vk_hybrid_weight_row_bytes(executor.weights.output_hc_down.dtype, executor.weights.output_hc_down.cols)
		_ = row_bytes
		low_set, low_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, executor.head_down_kernel, &executor.head_down, 0, &batch.normed_down_b, &batch.proj_low_b)
		if low_err != .None {
			return low_err
		}
		batch.hc_down_low[set_index] = low_set
		up_set, up_err := qwen4_vk_hybrid_batch_make_gemm_set(executor, batch, executor.head_up_kernel, &executor.head_up, 0, &batch.proj_low_b, &batch.gate_b)
		if up_err != .None {
			return up_err
		}
		batch.hc_up[set_index] = up_set
		norm_ranges := [9]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.res_b),
			qwen4_vk_hybrid_batch_whole(&executor.head_norm_scaled),
			qwen4_vk_hybrid_batch_whole(&executor.head_norm),
			qwen4_vk_hybrid_batch_whole(&executor.head_up),
			qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
			qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
			qwen4_vk_hybrid_batch_whole(&batch.head_b),
			qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
			qwen4_vk_hybrid_batch_whole(&batch.head_b),
		}
		norm_set, norm_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc, norm_ranges[:])
		if norm_err != .None {
			return norm_err
		}
		batch.hc_norm[set_index] = norm_set
		if qwen4_vk_hybrid_hc_premix_available(executor, executor.head_down_kernel, executor.head_up_kernel) {
			down_ranges := [6]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(&executor.head_norm_scaled),
				qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
				qwen4_vk_hybrid_batch_whole(&executor.head_down),
				qwen4_vk_hybrid_batch_whole(&batch.inject_b),
				qwen4_vk_hybrid_batch_whole(&batch.head_b),
			}
			fdown_set, fdown_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_premix_down[executor.head_down_kernel], down_ranges[:])
			if fdown_err != .None {
				return fdown_err
			}
			batch.hc_fused_down[set_index] = fdown_set
			up_ranges := [7]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.res_b),
				qwen4_vk_hybrid_batch_whole(&executor.head_norm),
				qwen4_vk_hybrid_batch_whole(&batch.normed_down_b),
				qwen4_vk_hybrid_batch_whole(&executor.head_up),
				qwen4_vk_hybrid_batch_whole(&batch.inject_b),
				qwen4_vk_hybrid_batch_whole(&batch.head_b),
				qwen4_vk_hybrid_batch_whole(&batch.head_b),
			}
			fup_set, fup_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc_premix_up[executor.head_up_kernel], up_ranges[:])
			if fup_err != .None {
				return fup_err
			}
			batch.hc_fused_up[set_index] = fup_set
		}
		mix_ranges := [9]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.res_b),
			qwen4_vk_hybrid_batch_whole(&executor.head_norm),
			qwen4_vk_hybrid_batch_whole(&executor.head_down),
			qwen4_vk_hybrid_batch_whole(&batch.gate_b),
			qwen4_vk_hybrid_batch_whole(&batch.normed_mix_b),
			qwen4_vk_hybrid_batch_whole(&batch.ones_b),
			qwen4_vk_hybrid_batch_whole(&batch.head_b),
			qwen4_vk_hybrid_batch_whole(&batch.proj_low_b),
			qwen4_vk_hybrid_batch_whole(&batch.head_b),
		}
		mix_set, mix_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hc, mix_ranges[:])
		if mix_err != .None {
			return mix_err
		}
		batch.hc_mix[set_index] = mix_set
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_ensure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	loc := #caller_location,
	borrowed := false,
) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil || state == nil {
		return .Invalid_Argument
	}
	if !borrowed {
		qwen4_vk_hybrid_slab_borrow_release(executor) or_return
	}
	bind := &executor.trunk_bind
	// The workspace is sized for the physical KV capacity, not the logical
	// ceiling: a growth that replaces the caches (and with it the scratch
	// windows) rebuilds it, exactly like a fresh bind.
	if executor.batch != nil && executor.batch.ready && executor.batch.state == state &&
	   executor.batch.max_seq == bind.max_seq && executor.batch.bind_rec == bind.recurrent.handle &&
	   executor.batch.bind_conv == bind.conv.handle && executor.batch.bind_k == bind.k_cache.handle {
		return .None
	}
	if borrowed && executor.batch != nil {
		qwen4_vk_hybrid_slab_borrow_release(executor) or_return
	}
	qwen4_vk_hybrid_batch_destroy(executor, loc)
	batch := new(Qwen4_Vk_Hybrid_Batch, executor.allocator, loc)
	if batch == nil {
		return .Out_Of_Memory
	}
	batch.allocator = executor.allocator
	batch.borrowed = executor.borrow_active
	batch.state = state
	batch.max_seq = bind.max_seq
	executor.batch = batch
	built_err: Qwen4_Vk_Hybrid_Error
	defer if built_err != .None {
		qwen4_vk_hybrid_batch_destroy(executor, loc)
	}
	if built_err = qwen4_vk_hybrid_batch_load_pipelines(executor, batch); built_err != .None {
		return built_err
	}
	if built_err = qwen4_vk_hybrid_batch_alloc_buffers(executor, batch, state); built_err != .None {
		return built_err
	}
	if executor.fitq_vk != nil {
		if built_err = qwen4_vk_fitq_batch_alloc_dense(executor, batch, batch.max_tokens); built_err != .None {
			return built_err
		}
	}
	cfg := &executor.weights.cfg
	max_tok := batch.max_tokens
	if !qwen4_batch_routes_init(&batch.routes, max_tok, cfg.expert_count, cfg.expert_used_count, executor.allocator, loc) {
		return .Out_Of_Memory
	}
	if batch.has_ple {
		ple_rows := max_tok*2*cfg.ple.heads_per_ngram
		if ple_err := qwen4_ple_batch_init(&batch.ple_scratch, ple_rows, executor.allocator, loc); ple_err != .None {
			return .Out_Of_Memory
		}
		rows, rows_err := make([]i32, ple_rows, executor.allocator, loc)
		if rows_err != nil {
			return .Out_Of_Memory
		}
		batch.ple_rows_flat = rows
	}
	threads := len(executor.moe_cpu.workers)
	if threads <= 0 {
		threads = QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS
	}
	if !qwen4_moe_cpu_scratch_init(
		&batch.moe_cpu,
		cfg.embedding_length,
		cfg.expert_ff_len,
		cfg.expert_count,
		max_tok,
		threads,
		cfg.expert_count,
		cfg.trunk_block_count,
		executor.allocator,
		loc,
		cfg.expert_used_count,
		enable_hadamard = executor.hadamard_enabled,
	) {
		return .Out_Of_Memory
	}
	scratch_cols := max(cfg.hc_count*cfg.embedding_length, max(cfg.expert_ff_len, cfg.shared_ff_len))
	scratch_rows := 1
	if executor.router_mode == .Q8_0_Host {
		scratch_rows = max_tok
	}
	if scratch_err := cpu.scratch_init(&batch.scratch, scratch_cols, scratch_rows, executor.allocator, loc); scratch_err != nil {
		return .Out_Of_Memory
	}
	host_arrays: [4]struct {
		dst:   ^[]f32,
		count: int,
	} = {
		{&batch.route_logits, max_tok*cfg.expert_count},
		{&batch.cpu_partial, max_tok*cfg.embedding_length},
		{&batch.verify_cpu_partials, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY*cfg.expert_used_count*cfg.embedding_length},
		{&batch.ffn_host_ram, max_tok*cfg.embedding_length},
	}
	for entry in host_arrays {
		values, alloc_err := make([]f32, entry.count, executor.allocator, loc)
		if alloc_err != nil {
			return .Out_Of_Memory
		}
		entry.dst^ = values
	}
	route_ids, route_ids_err := make([]i32, max_tok*cfg.expert_used_count, executor.allocator, loc)
	if route_ids_err != nil {
		return .Out_Of_Memory
	}
	batch.route_ids = route_ids
	route_weights, route_weights_err := make([]f32, max_tok*cfg.expert_used_count, executor.allocator, loc)
	if route_weights_err != nil {
		return .Out_Of_Memory
	}
	batch.route_weights = route_weights
	if built_err = qwen4_vk_hybrid_batch_create_pool(executor, batch); built_err != .None {
		return built_err
	}
	if built_err = qwen4_vk_hybrid_batch_alloc_sets(executor, batch, loc); built_err != .None {
		return built_err
	}
	if built_err = qwen4_vk_hybrid_batch_create_sets(executor, batch, state); built_err != .None {
		return built_err
	}
	combine_ranges := [6]vk.Buffer_Range{
		qwen4_vk_hybrid_batch_whole(&batch.moe_out_b),
		qwen4_vk_hybrid_batch_whole(&batch.combine_routes_b),
		qwen4_vk_hybrid_batch_whole(&batch.combine_shared_b),
		qwen4_vk_hybrid_batch_whole(&batch.logits_b),
		qwen4_vk_hybrid_batch_whole(&batch.ffn_read_b),
		qwen4_vk_hybrid_batch_whole(&batch.moe_layer_b),
	}
	combine_set, combine_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &batch.combine_pipe, combine_ranges[:])
	if combine_err != .None {
		return combine_err
	}
	batch.combine_set = combine_set
	batch.verify_experts.phase = .Experts
	for &slot in batch.expert_submits {
		slot.phase = .Prefill_Experts
	}
	if executor.batched_experts {
		batched_sets, sets_err := make([]Qwen4_Vk_Hybrid_Batched_Sets, len(executor.batched_sets), batch.allocator, loc)
		if sets_err != nil {
			return .Out_Of_Memory
		}
		batch.batched_sets = batched_sets
		max_entries := len(executor.batched_entries)
		batched_slabs, slabs_err := make([]int, max_entries, batch.allocator, loc)
		if slabs_err != nil {
			return .Out_Of_Memory
		}
		batch.batched_slabs = batched_slabs
		batched_slots, slots_err := make([]int, max_entries, batch.allocator, loc)
		if slots_err != nil {
			return .Out_Of_Memory
		}
		batch.batched_slots = batched_slots
		routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
		qwen4_vk_hybrid_bind_batched_sets(
			executor, &batch.descriptors, batch.batched_sets, routed_in, &batch.moe_out_b,
		) or_return
	}
	if executor.hadamard_enabled && !executor.pipelines.hadamard.push_descriptors {
		in_signs := qwen4_vk_hybrid_hadamard_sign_buffer(executor, cfg.embedding_length)
		if in_signs == nil {
			return .Unsupported_Weights
		}
		mixed_ranges := [3]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_whole(&batch.ffn_mixed_b),
			qwen4_vk_hybrid_batch_whole(&batch.moe_mixed_rot_b),
			qwen4_vk_hybrid_batch_whole(in_signs),
		}
		mixed_set, mixed_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hadamard, mixed_ranges[:])
		if mixed_err != .None {
			return mixed_err
		}
		batch.hadamard_mixed_set = mixed_set
		if qwen4_hadamard_any_down(&cfg.hadamard) {
			down_signs := qwen4_vk_hybrid_hadamard_sign_buffer(executor, cfg.expert_ff_len)
			if down_signs == nil {
				return .Unsupported_Weights
			}
			sw_ranges := [3]vk.Buffer_Range{
				qwen4_vk_hybrid_batch_whole(&batch.moe_sw_b),
				qwen4_vk_hybrid_batch_whole(&batch.moe_sw_b),
				qwen4_vk_hybrid_batch_whole(down_signs),
			}
			sw_set, sw_err := qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &executor.pipelines.hadamard, sw_ranges[:])
			if sw_err != .None {
				return sw_err
			}
			batch.hadamard_sw_set = sw_set
		}
	}
	if executor.ctx.compute_timestamp_bits > 0 {
		last_result := executor.ctx.last_result
		batch.prefill_timing.queries, _ = vk.create_timestamp_queries(&executor.ctx, 2)
		for &sample in batch.split_timings {
			sample.queries, _ = vk.create_timestamp_queries(&executor.ctx, 2)
		}
		for &sample in batch.expert_timing {
			sample.queries, _ = vk.create_timestamp_queries(&executor.ctx, 2)
		}
		executor.ctx.last_result = last_result
	}
	batch.bind_rec = bind.recurrent.handle
	batch.bind_conv = bind.conv.handle
	batch.bind_k = bind.k_cache.handle
	batch.ready = true
	return .None
}

@(private)
Qwen4_Vk_Hybrid_Batch_Gemm_Merge :: struct {
	set:    vulkan.DescriptorSet,
	params: vk.Gemm_Params,
}

// qwen4_vk_hybrid_batch_merge_gemms adds the partial outputs of the column-split
// GEMMs recorded since the last call. The caller still ends with a barrier.
@(private)
qwen4_vk_hybrid_batch_merge_gemms :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, command: ^vk.Command) {
	if batch.gemm_merge_count == 0 {
		return
	}
	pipeline := &batch.gemm_merge_pipe
	vk.cmd_barrier_compute(command)
	vk.cmd_bind_pipeline(command, pipeline)
	for &merge in batch.gemm_merges[:batch.gemm_merge_count] {
		qwen4_vk_hybrid_bind_set(command, pipeline, merge.set)
		vk.cmd_push_constants(command, pipeline, &merge.params, size_of(merge.params))
		vk.cmd_dispatch(command, (merge.params.rows*merge.params.tokens+vk.GEMM_MERGE_VALUES-1)/vk.GEMM_MERGE_VALUES)
	}
	batch.gemm_merge_count = 0
}

// `split_out` is the output buffer of a GEMM that can split its columns: the caller
// must then call `qwen4_vk_hybrid_batch_merge_gemms` before anything reads it.
@(private)
qwen4_vk_hybrid_batch_dispatch_gemm :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	rows, cols, tokens: int,
	split_out: ^vk.Buffer = nil,
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || set == 0 {
		return .Invalid_Argument
	}
	k := int(kernel)
	use_dense64 := qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(batch.gemm_dense64, batch.gemm_pipes[k].profile_name)
	variant, groups_x, groups_y := qwen4_vk_hybrid_batch_gemm_dispatch_plan(
		rows, cols, tokens, use_dense64,
		batch.gemm8_pipes[k].pipeline != 0,
		batch.gemm16_pipes[k].pipeline != 0,
	)
	pipeline := &batch.gemm_pipes[k]
	switch variant {
	case .Base:
	case .Small8:
		pipeline = &batch.gemm8_pipes[k]
	case .Small16:
		pipeline = &batch.gemm16_pipes[k]
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	params := vk.Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	qwen4_trace_matrix(command, kernel, rows, cols, tokens)
	splits := u32(1)
	if split_out != nil && variant == .Base && tokens > vk.GEMM_SMALL_MAX_TOKENS && batch.gemm_merge_count < len(batch.gemm_merges) {
		splits = vk.gemm_splits(int(groups_x*groups_y), cols, int(split_out.size/u64(rows*tokens*size_of(f32))))
	}
	vk.cmd_dispatch(command, groups_x, groups_y, splits)
	if splits > 1 {
		params.row_id_base = splits
		batch.gemm_merges[batch.gemm_merge_count] = {set, params}
		batch.gemm_merge_count += 1
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_is_iq_gemm_kernel :: proc(kernel: Qwen4_Vk_Hybrid_Gemv) -> bool {
	#partial switch kernel {
	case .IQ1_S, .IQ1_M, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S:
		return true
	}
	return false
}

@(private)
qwen4_vk_hybrid_batch_gemv_m_capable :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	cols, tokens: int,
) -> bool {
	if batch == nil || tokens < 1 || tokens > QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS ||
	   batch.gemv_m_pipes[kernel].pipeline == 0 {
		return false
	}
	#partial switch kernel {
	case .F32:
		return tokens > 1 && cols > 0 && cols%4 == 0
	case .BF16:
		return tokens > 1 && cols > 0 && cols%8 == 0
	case .Q4_K, .Q5_K:
		return tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX &&
		       qwen4_vk_hybrid_batch_gemm_capable(kernel, cols)
	case .Q6_K:
		return tokens <= QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS && qwen4_vk_hybrid_batch_gemm_capable(kernel, cols)
	}
	return tokens > 1 && qwen4_vk_hybrid_batch_gemm_capable(kernel, cols)
}

@(private)
qwen4_vk_hybrid_batch_router_on_gpu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	tokens: int,
) -> bool {
	if executor.router_mode == .Q8_0_GPU {
		return true
	}
	if executor.router_mode != .F32_GPU || tokens == 1 {
		return executor.router_mode == .F32_GPU
	}
	width := executor.weights.cfg.embedding_length
	for _, layer in executor.weights.blocks {
		kernel := qwen4_vk_hybrid_router_kernel(executor, layer)
		if !qwen4_vk_hybrid_batch_use_batched_mat(batch, kernel, width, tokens) {
			return false
		}
	}
	return true
}

@(private)
qwen4_vk_hybrid_batch_gdn_prefill_capable :: proc(cfg: ^Qwen4_Config) -> bool {
	return cfg.ssm_state_size == 128 && cfg.ssm_conv_kernel == 4 &&
		cfg.head_count > 0 && cfg.ssm_time_step_rank > 0 &&
		cfg.ssm_time_step_rank % cfg.head_count == 0
}

@(private)
qwen4_vk_hybrid_batch_bind_gdn_snapshot :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	target: ^vk.Buffer,
) -> Qwen4_Vk_Hybrid_Error {
	if batch == nil || target == nil || target.handle == 0 || batch.snap_rec_handle == target.handle {
		return .None
	}
	for &slot in batch.verify_graph.layers {
		slot.route_cached = false
	}
	range := [1]vk.Buffer_Range{qwen4_vk_hybrid_batch_whole(target)}
	for set in batch.gdn_sets {
		if set == 0 {
			continue
		}
		if err := vk.update_descriptor_ranges(&executor.ctx, set, range[:], 9); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	batch.snap_rec_handle = target.handle
	return .None
}

@(private)
qwen4_vk_hybrid_batch_dispatch_gemv_m :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	rows, cols, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || cols <= 0 || tokens <= 0 || set == 0 {
		return .Invalid_Argument
	}
	plan, grid, plan_ok := qwen4_vk_hybrid_gemv_plan(kernel, rows, cols, 0, executor.ctx.caps.max_compute_workgroup_count, subgroup_size = executor.ctx.caps.subgroup_size)
	if !plan_ok || !qwen4_vk_hybrid_batch_gemv_m_capable(batch, kernel, cols, tokens) {
		return .Unsupported_Weights
	}
	pipeline := &batch.gemv_m_pipes[kernel]
	lds := qwen4_vk_hybrid_batch_uses_lds_gemv_m(kernel) && VK_GEMV_M_LDS[kernel][0] != ""
	if kernel == .F32 && tokens >= 2 && tokens <= 8 &&
		(cols >= 2048 || (cols >= 1024 && rows <= 64)) && batch.gemv_split_f32_m.pipeline != 0 {
		split_grid, grid_err := vk.gemv_plan_for_device(&executor.ctx, plan.n, 1)
		if grid_err == .None {
			grid = split_grid
			pipeline = &batch.gemv_split_f32_m
		}
	} else if lds && cols%256 == 0 && tokens <= QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX && batch.gemv_m_fixed[kernel][tokens].pipeline != 0 {
		spec_grid, grid_err := vk.gemv_plan_for_device(&executor.ctx, plan.n, VK_GEMV_M_LDS_ROWS)
		if grid_err == .None {
			grid = spec_grid
			pipeline = &batch.gemv_m_fixed[kernel][tokens]
		}
	} else if !lds && tokens <= QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX && batch.gemv_m_fixed[kernel][tokens].pipeline != 0 {
		pipeline = &batch.gemv_m_fixed[kernel][tokens]
	} else if tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX {
		spec_pipeline := &batch.gemv_m_spec[kernel]
		rows_per_group: u32
		if kernel == .F32 {
			rows_per_group = grid.rows_per_workgroup
		} else if cols%256 == 0 {
			// Q8_0 and BF16 keep the generic shared-strip layout: their
			// Rows1/Rows4/Rows16 variants measured 4-38 GB/s on the RX 580.
			if kernel == .Q6_K {
				rows_per_group = 16
			}
		}
		if rows_per_group != 0 && spec_pipeline.pipeline != 0 {
			spec_grid, grid_err := vk.gemv_plan_for_device(&executor.ctx, plan.n, rows_per_group)
			if grid_err == .None {
				grid = spec_grid
				pipeline = spec_pipeline
			}
		}
	}
	params := Qwen4_Vk_Hybrid_Batch_Gemv_M_Params{
		n                  = plan.n,
		k                  = plan.k,
		output_offset      = plan.output_offset,
		lanes_per_row_log2 = plan.lanes_per_row_log2,
		m                  = u32(tokens),
		x_offset           = 0,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_matrix(command, kernel, rows, cols, tokens)
	vk.cmd_dispatch_gemv(command, grid)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_use_batched_mat :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	cols, tokens: int,
) -> bool {
	return qwen4_vk_hybrid_batch_gemv_m_capable(batch, kernel, cols, tokens) ||
	       (batch != nil && batch.gemm_pipes[int(kernel)].pipeline != 0 &&
	        tokens > QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX && qwen4_vk_hybrid_batch_gemm_capable(kernel, cols))
}

@(private)
qwen4_vk_hybrid_batch_offload_scratch_slots :: proc(slab_stride: u64, budget: u64 = 0) -> int {
	if slab_stride == 0 {
		return 0
	}
	_ = budget
	return clamp(int(QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_BYTES/slab_stride), 1, QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS)
}

@(private)
qwen4_vk_hybrid_batch_offload_staging_buf :: proc(batch: ^Qwen4_Vk_Hybrid_Batch) -> ^vk.Buffer {
	if vk.transfer_stream_active(&batch.offload_stream) {
		return &batch.offload_stream.staging
	}
	return &batch.offload_staging
}

@(private)
qwen4_vk_hybrid_batch_sdma_active :: proc(batch: ^Qwen4_Vk_Hybrid_Batch) -> bool {
	return batch != nil && vk.transfer_stream_active(&batch.offload_stream) &&
	       batch.offload_stream.dedicated && batch.offload_scratch_slots > 0
}

@(private)
qwen4_vk_hybrid_batch_offload_min_entries :: proc(
	gate, up, down: Qwen4_Vk_Hybrid_Gemv,
	sdma_active: bool,
	prefill: bool,
) -> int {
	if !prefill || !sdma_active {
		return QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES
	}
	iq := qwen4_vk_hybrid_batch_is_iq_gemm_kernel(gate) ||
	      qwen4_vk_hybrid_batch_is_iq_gemm_kernel(up) ||
	      qwen4_vk_hybrid_batch_is_iq_gemm_kernel(down) ||
	      gate == .IQ4_XS || up == .IQ4_XS || down == .IQ4_XS
	return iq ? QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_IQ_MIN_ENTRIES : QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES
}

@(private)
qwen4_vk_hybrid_batch_offload_capable :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	gate, up, down: Qwen4_Vk_Hybrid_Gemv,
	width, ff: int,
) -> bool {
	return batch != nil && batch.offload_slots > 0 &&
	       (qwen4_vk_hybrid_batch_expert_gemm_capable(batch.gemm_pipes[:], gate, up, down, width, ff) ||
	        (batch.offload_indexed_ready &&
	         qwen4_vk_hybrid_batch_expert_gemm_capable(batch.indexed_pipes[:], gate, up, down, width, ff)))
}

@(private)
qwen4_vk_hybrid_batch_expert_gemm_capable :: proc(
	pipes: []vk.Compute_Pipeline,
	gate, up, down: Qwen4_Vk_Hybrid_Gemv,
	width, ff: int,
) -> bool {
	kernels := [3]Qwen4_Vk_Hybrid_Gemv{gate, up, down}
	columns := [3]int{width, width, ff}
	for kernel, index in kernels {
		if pipes[int(kernel)].pipeline == 0 ||
		   !qwen4_vk_hybrid_batch_gemm_capable(kernel, columns[index]) {
			return false
		}
	}
	return true
}

@(private)
qwen4_vk_hybrid_batch_resident_gemm_min :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
) -> int {
	if qwen4_vk_hybrid_batch_sdma_active(batch) {
		if _, grouped_min := qwen4_vk_hybrid_batch_grouped_kernels(executor, batch, layer); grouped_min > 0 {
			return QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX+1
		}
	}
	block := &executor.weights.blocks[layer]
	cfg := &executor.weights.cfg
	gate, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if gate_ok && up_ok && down_ok &&
	   qwen4_vk_hybrid_batch_expert_gemm_capable(batch.gemm_pipes[:], gate, up, down, cfg.embedding_length, cfg.expert_ff_len) {
		return QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX+1
	}
	return 0
}

@(private)
qwen4_vk_hybrid_batch_group_resident_bucket :: proc(bucket: Qwen4_Route_Bucket, resident_gemm_min: int) -> bool {
	return !bucket.promoted && (resident_gemm_min == 0 || int(bucket.count) < resident_gemm_min)
}

// Use single-token projections when the fixed-width verify pipeline is missing.
@(private)
qwen4_vk_hybrid_batch_prefer_per_token :: proc(kernel: Qwen4_Vk_Hybrid_Gemv, tokens: int, batch: ^Qwen4_Vk_Hybrid_Batch = nil) -> bool {
	if kernel == .IQ4_XS && (batch == nil || batch.mode != .Verify) {
		return tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX
	}
	if batch != nil && 2 <= tokens && tokens <= QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX &&
	   batch.gemv_m_fixed[kernel][tokens].pipeline != 0 {
		return false
	}
	#partial switch kernel {
	case .IQ4_XS, .Q8_0:
		return tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX
	}
	return false
}

@(private)
qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	rows, cols, tokens: int,
	split_out: ^vk.Buffer = nil,
) -> Qwen4_Vk_Hybrid_Error {
	if qwen4_vk_hybrid_batch_gemv_m_capable(batch, kernel, cols, tokens) {
		return qwen4_vk_hybrid_batch_dispatch_gemv_m(executor, batch, command, kernel, set, rows, cols, tokens)
	}
	return qwen4_vk_hybrid_batch_dispatch_gemm(executor, batch, command, kernel, set, rows, cols, tokens, split_out)
}

// qwen4_vk_hybrid_batch_project writes `rows x cols` GEMM/GEMV rows for every
// token from `batch_act` to `batch_out` (both token-major, stride `cols` and
// `rows`), using the GEMM pipeline when the dtype supports it and otherwise
// the existing single-token GEMV set with per-token row copies through the
// single-token scratch buffers.
@(private)
qwen4_vk_hybrid_batch_project :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	gemm_set: vulkan.DescriptorSet,
	single_set: vulkan.DescriptorSet,
	single_act: ^vk.Buffer,
	single_out: ^vk.Buffer,
	batch_act: ^vk.Buffer,
	batch_out: ^vk.Buffer,
	rows, cols, tokens: int,
	lora_layer := -1,
	lora_target := Qwen4_LoRA_Target.Attn_Q,
	force_per_token := false,
) -> Qwen4_Vk_Hybrid_Error {
	if qwen4_vk_fitq_batch_project(executor, batch, command, lora_layer, lora_target, batch_act, batch_out, tokens) or_return {
		return .None
	}
	if !force_per_token &&
	   qwen4_vk_hybrid_batch_use_batched_mat(batch, kernel, cols, tokens) &&
	   !qwen4_vk_hybrid_batch_prefer_per_token(kernel, tokens, batch) {
		if err := qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, kernel, gemm_set, rows, cols, tokens); err != .None {
			return err
		}
	} else {
		for token in 0 ..< tokens {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_rows")
			qwen4_vk_hybrid_cmd_copy_raw(command, batch_act, u64(token*cols)*size_of(f32), single_act, 0, u64(cols)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, kernel, single_set, rows, cols, 0); err != .None {
				return err
			}
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_rows")
			qwen4_vk_hybrid_cmd_copy_raw(command, single_out, 0, batch_out, u64(token*rows)*size_of(f32), u64(rows)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
	}
	if lora_layer >= 0 {
		if err := qwen4_vk_hybrid_apply_lora(
			executor, command, lora_layer, lora_target,
			batch_act, 0, cols, batch_out, 0, rows, tokens,
		); err != .None {
			return err
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_dispatch_hc_op :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	operation: u32,
	streams: int,
	low_rank: int,
	groups_x: u32,
	groups_y: u32 = 1,
) {
	cfg := &executor.weights.cfg
	pipeline := qwen4_vk_hybrid_hc_pipeline(executor, operation)
	params := Qwen4_Vk_Hybrid_Hc_Params{
		operation = operation,
		streams   = u32(streams),
		width     = u32(cfg.embedding_length),
		low_rank  = u32(low_rank),
		eps       = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_hc(command, cfg, int(operation), low_rank, int(groups_y))
	vk.cmd_dispatch(command, groups_x, groups_y)
}

@(private)
qwen4_vk_hybrid_batch_dispatch_hc_fused :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	mode: u32,
	tokens: int,
) {
	cfg := &executor.weights.cfg
	pipeline := &executor.pipelines.hc_fused
	params := Qwen4_Vk_Hybrid_Hc_Fused_Params{
		mode     = mode,
		streams  = u32(cfg.hc_count),
		width    = u32(cfg.embedding_length),
		low_rank = u32(cfg.hc_low_rank),
		eps      = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_hc_fused(command, cfg, int(mode), tokens)
	// Small windows saturate better over the width; large batches reuse the
	// width grid only once over all tokens.
	groups_y := u32(1)
	if tokens <= 64 {
		groups_y = (params.width+255)/256
	}
	vk.cmd_dispatch(command, u32(tokens), groups_y)
}

@(private)
qwen4_vk_hybrid_batch_dispatch_swiglu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	count: int,
) {
	pipeline := &executor.pipelines.swiglu
	params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(count)}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_describe_dispatch(command, cols = u32(count), bytes = u64(count)*12)
	vk.cmd_dispatch(command, u32(qwen4_vk_hybrid_batch_ceil(count, 64)))
}

@(private)
qwen4_vk_hybrid_batch_apply_hc_down_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	mixer: Qwen4_Vk_Hybrid_Batch_Mixer,
	state: Qwen4_Vk_Hybrid_Hc_LoRA_State,
	tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !state.down && !state.inject && !state.fused_down {
		return .None
	}
	cfg := &executor.weights.cfg
	hidden := cfg.hc_count*cfg.embedding_length
	streams := cfg.hc_count
	low := cfg.hc_low_rank
	if mixer.hc_mixer == .Head {
		if err := qwen4_vk_lora_apply_output_hc(
			&executor.lora, command, .Down,
			&batch.normed_down_b, 0, hidden,
			&batch.proj_low_b, 0, low, tokens,
		); err != .None {
			return .Invalid_Argument
		}
		return .None
	}
	down_target := Qwen4_LoRA_Target.Hc_Attn_Down
	inject_target := Qwen4_LoRA_Target.Hc_Attn_Inject
	fused_target := Qwen4_LoRA_Target.Hc_Attn_Down_Inject
	if mixer.hc_mixer == .Ffn {
		down_target = .Hc_Ffn_Down
		inject_target = .Hc_Ffn_Inject
		fused_target = .Hc_Ffn_Down_Inject
	}
	if state.fused_down {
		if err := qwen4_vk_lora_apply_rows(
			&executor.lora, command, mixer.lora_layer, fused_target, 0, low,
			&batch.normed_down_b, 0, hidden,
			&batch.proj_low_b, 0, low, tokens,
		); err != .None {
			return .Invalid_Argument
		}
		if mixer.has_inject && streams > 0 {
			if err := qwen4_vk_lora_apply_rows(
				&executor.lora, command, mixer.lora_layer, fused_target, low, streams,
				&batch.normed_down_b, 0, hidden,
				&batch.inject_b, 0, streams, tokens,
			); err != .None {
				return .Invalid_Argument
			}
		}
		return .None
	}
	if state.down {
		if err := qwen4_vk_lora_apply(
			&executor.lora, command, mixer.lora_layer, down_target,
			&batch.normed_down_b, 0, hidden,
			&batch.proj_low_b, 0, low, tokens,
		); err != .None {
			return .Invalid_Argument
		}
	}
	if state.inject && mixer.has_inject {
		if err := qwen4_vk_lora_apply(
			&executor.lora, command, mixer.lora_layer, inject_target,
			&batch.normed_down_b, 0, hidden,
			&batch.inject_b, 0, streams, tokens,
		); err != .None {
			return .Invalid_Argument
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_apply_hc_up_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	mixer: Qwen4_Vk_Hybrid_Batch_Mixer,
	state: Qwen4_Vk_Hybrid_Hc_LoRA_State,
	tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !state.up {
		return .None
	}
	cfg := &executor.weights.cfg
	hidden := cfg.hc_count*cfg.embedding_length
	low := cfg.hc_low_rank
	if mixer.hc_mixer == .Head {
		if err := qwen4_vk_lora_apply_output_hc(
			&executor.lora, command, .Up,
			&batch.proj_low_b, 0, low,
			&batch.gate_b, 0, hidden, tokens,
		); err != .None {
			return .Invalid_Argument
		}
		return .None
	}
	target := Qwen4_LoRA_Target.Hc_Attn_Up
	if mixer.hc_mixer == .Ffn {
		target = .Hc_Ffn_Up
	}
	if err := qwen4_vk_lora_apply(
		&executor.lora, command, mixer.lora_layer, target,
		&batch.proj_low_b, 0, low,
		&batch.gate_b, 0, hidden, tokens,
	); err != .None {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_fused_premix_active :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	mixer: Qwen4_Vk_Hybrid_Batch_Mixer,
	tokens: int,
) -> bool {
	if qwen4_vk_fitq_window(executor, tokens) {
		return mixer.hc_mixer != .Head
	}
	if tokens < 2 || tokens > 4 {
		return false
	}
	if mixer.set_index < 0 || mixer.set_index >= len(batch.hc_fused_down) || mixer.set_index >= len(batch.hc_fused_up) {
		return false
	}
	if batch.hc_fused_down[mixer.set_index] == 0 || batch.hc_fused_up[mixer.set_index] == 0 {
		return false
	}
	if executor.pipelines.hc_premix_down_m[tokens-2][mixer.down_kernel].pipeline == 0 ||
	   executor.pipelines.hc_premix_up_m[tokens-2][mixer.up_kernel].pipeline == 0 {
		return false
	}
	return !qwen4_vk_hybrid_hc_lora_state(executor, mixer.hc_mixer, mixer.lora_layer).active
}

@(private)
qwen4_vk_hybrid_batch_record_premix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	mixer: Qwen4_Vk_Hybrid_Batch_Mixer,
	tokens: int,
	inject := false,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	streams := cfg.hc_count
	width := cfg.embedding_length
	hidden := streams*width
	low := cfg.hc_low_rank
	tb := &executor.trunk_buffers
	if mixer.hc_mixer != .Head && qwen4_vk_fitq_window(executor, tokens) {
		fl := &executor.fitq_vk.layers[mixer.lora_layer]
		down_ref, up_ref := fl.hc_attn_down, fl.hc_attn_up
		if mixer.hc_mixer == .Ffn {
			down_ref, up_ref = fl.hc_ffn_down, fl.hc_ffn_up
		}
		qwen4_vk_fitq_record_hc_premix(executor, command, mixer.lora_layer, mixer.hc_mixer, down_ref, up_ref, inject, batch, tokens) or_return
		vk.cmd_barrier_compute(command)
		return .None
	}
	if qwen4_vk_hybrid_batch_fused_premix_active(executor, batch, mixer, tokens) {
		down_rows := mixer.down_rows
		down_params, _, down_ok := qwen4_vk_hybrid_gemv_plan(
			mixer.down_kernel, down_rows, hidden, 0,
			executor.ctx.caps.max_compute_workgroup_count,
			executor.gemv_lanes_dense[mixer.down_kernel]-1,
			executor.ctx.caps.subgroup_size,
		)
		if !down_ok {
			return .Unsupported_Weights
		}
		down_pipe := &executor.pipelines.hc_premix_down_m[tokens-2][mixer.down_kernel]
		down_log2 := down_params.lanes_per_row_log2
		if tokens >= 3 && mixer.down_kernel == .Q8_0 && down_log2 > 5 {
			down_log2 -= 1
		}
		down := Qwen4_Vk_Hybrid_Hc_Premix_Down_Params{
			inject     = u32(inject && mixer.has_inject),
			width      = u32(width),
			low_rank   = u32(low),
			rows       = u32(down_rows),
			lanes_log2 = down_log2,
		}
		vk.cmd_bind_pipeline(command, down_pipe)
		qwen4_vk_hybrid_bind_set(command, down_pipe, batch.hc_fused_down[mixer.set_index])
		vk.cmd_push_constants(command, down_pipe, &down, u32(size_of(down)))
		qwen4_trace_matrix(command, mixer.down_kernel, down_rows, hidden, tokens)
		rows_per_wg := (u32(256) >> (down_log2 & 31))*4
		down_groups := u32((down_rows+15)/16) if mixer.down_kernel == .F32 else (u32(down_rows)+rows_per_wg-1)/rows_per_wg
		vk.cmd_dispatch(command, u32(streams), down_groups)
		vk.cmd_barrier_compute(command)

		up_params, up_plan, up_ok := qwen4_vk_hybrid_gemv_plan(
			mixer.up_kernel, hidden, low, 0,
			executor.ctx.caps.max_compute_workgroup_count,
			executor.gemv_lanes_dense[mixer.up_kernel]-1,
			executor.ctx.caps.subgroup_size,
		)
		if !up_ok {
			return .Unsupported_Weights
		}
		_ = up_plan
		up_log2 := u32(6) if mixer.up_kernel == .F32 else (up_params.lanes_per_row_log2 & 31)
		if mixer.up_kernel == .Q8_0 && up_log2 > 2 {
			up_log2 -= 1
		}
		channels_per_wg := 64 >> up_log2
		groups := (width+int(channels_per_wg)-1)/int(channels_per_wg)
		if groups <= 0 || (executor.ctx.caps.max_compute_workgroup_count[0] != 0 &&
		   u32(groups) > executor.ctx.caps.max_compute_workgroup_count[0]) {
			return .Unsupported_Weights
		}
		up_pipe := &executor.pipelines.hc_premix_up_m[tokens-2][mixer.up_kernel]
		up := Qwen4_Vk_Hybrid_Hc_Premix_Up_Params{
			inject     = u32(inject && mixer.has_inject),
			width      = u32(width),
			low_rank   = u32(low),
			lanes_log2 = up_log2,
			logits     = u32(mixer.has_inject && down_rows > low),
			eps        = cfg.rms_epsilon,
		}
		vk.cmd_bind_pipeline(command, up_pipe)
		qwen4_vk_hybrid_bind_set(command, up_pipe, batch.hc_fused_up[mixer.set_index])
		vk.cmd_push_constants(command, up_pipe, &up, u32(size_of(up)))
		qwen4_trace_matrix(command, mixer.up_kernel, hidden, low, tokens)
		vk.cmd_dispatch(command, u32(groups), 1)
		vk.cmd_barrier_compute(command)
		return .None
	}
	lora_state := qwen4_vk_hybrid_hc_lora_state(executor, mixer.hc_mixer, mixer.lora_layer)
	// A batched GEMV-M sums in a different order from the single-token GEMV
	// used during decode. With an active HC LoRA delta that small difference
	// is amplified through the stream mixer, so keep verify/prefill on the
	// single-token projections to match decode.
	hc_per_token := lora_state.active && tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX
	// Fused dual per-stream RMSNorm over all tokens (`gl_WorkGroupID.x` = stream,
	// `gl_WorkGroupID.y` = token): reads the single-token scaled and plain norm
	// weights directly and writes `normed_down_b` and `normed_mix_b` in one pass.
	norm_op, norm_x, norm_y := qwen4_vk_hybrid_batch_hc_norm_dispatch(streams, tokens)
	qwen4_vk_hybrid_batch_dispatch_hc_op(executor, command, batch.hc_norm[mixer.set_index], norm_op, streams, low, norm_x, norm_y)
	vk.cmd_barrier_compute(command)
	// Down/injection projections from the scaled normed row.
	down_rows := mixer.down_rows
	batch.gemm_merge_count = 0 // a recording that failed may have left some
	down_target, up_target := Qwen4_LoRA_Target.Hc_Attn_Down, Qwen4_LoRA_Target.Hc_Attn_Up
	if mixer.hc_mixer == .Ffn {
		down_target, up_target = .Hc_Ffn_Down, .Hc_Ffn_Up
	}
	low_done := qwen4_vk_fitq_batch_project(
		executor, batch, command, mixer.lora_layer, down_target, &batch.normed_down_b, &batch.proj_low_b, tokens,
	) or_return
	if low_done || (!hc_per_token &&
	   qwen4_vk_hybrid_batch_use_batched_mat(batch, mixer.down_kernel, hidden, tokens) &&
	   !qwen4_vk_hybrid_batch_prefer_per_token(mixer.down_kernel, tokens, batch)) {
		if !low_done {
			qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, mixer.down_kernel, batch.hc_down_low[mixer.set_index], low, hidden, tokens, &batch.proj_low_b) or_return
		}
		if mixer.has_inject {
			if err := qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, mixer.down_kernel, batch.hc_down_inj[mixer.set_index], streams, hidden, tokens, &batch.inject_b); err != .None {
				return err
			}
		}
		qwen4_vk_hybrid_batch_merge_gemms(batch, command)
	} else {
		for token in 0 ..< tokens {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.hyper_connection")
			qwen4_vk_hybrid_cmd_copy_raw(command, &batch.normed_down_b, u64(token*hidden)*size_of(f32), &tb.normed_down, 0, u64(hidden)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, mixer.down_kernel, mixer.down_single, down_rows, hidden, 0); err != .None {
				return err
			}
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.hyper_connection")
			qwen4_vk_hybrid_cmd_copy_raw(command, &tb.proj, 0, &batch.proj_low_b, u64(token*low)*size_of(f32), u64(low)*size_of(f32))
			if mixer.has_inject {
				vk.copy_scope("copy.hyper_connection")
				qwen4_vk_hybrid_cmd_copy_raw(command, &tb.proj, u64(low)*size_of(f32), &batch.inject_b, u64(token*streams)*size_of(f32), u64(streams)*size_of(f32))
			}
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
	}
	if err := qwen4_vk_hybrid_batch_apply_hc_down_lora(
		executor, batch, command, mixer, lora_state, tokens,
	); err != .None {
		return err
	}
	vk.cmd_barrier_compute(command)
	// Low-rank SiLU in place over the whole chunk: the ones row makes the
	// SwiGLU kernel exactly silu.
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.hc_silu_set, tokens*low)
	vk.cmd_barrier_compute(command)
	// Up projection to the per-stream gate logits.
	up_done := qwen4_vk_fitq_batch_project(
		executor, batch, command, mixer.lora_layer, up_target, &batch.proj_low_b, &batch.gate_b, tokens,
	) or_return
	if !up_done {
		qwen4_vk_hybrid_batch_project(
			executor, batch, command, mixer.up_kernel, batch.hc_up[mixer.set_index],
			mixer.up_single, &tb.proj, &tb.gate, &batch.proj_low_b, &batch.gate_b,
			hidden, low, tokens, force_per_token = hc_per_token,
		) or_return
	}
	if err := qwen4_vk_hybrid_batch_apply_hc_up_lora(
		executor, batch, command, mixer, lora_state, tokens,
	); err != .None {
		return err
	}
	vk.cmd_barrier_compute(command)
	// Stream mix over the whole chunk: one `qwen4_hc` operation-5 dispatch
	// per mixer, token = gl_WorkGroupID.y over the ones-projection rows.
	mix_groups := u32(qwen4_vk_hybrid_batch_ceil(width, 64))
	qwen4_vk_hybrid_batch_dispatch_hc_op(
		executor, command,
		batch.hc_mix[mixer.set_index],
		5, streams, 1, mix_groups, u32(tokens),
	)
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_record_gdn :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	split_dense: bool = false,
	trunk_submitted: ^bool = nil,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	ts := &layer_data.trunk_sets
	tb := &executor.trunk_buffers
	qk_dim := cfg.head_count*cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank*cfg.ssm_state_size
	width := cfg.embedding_length
	// The two projections are independent: the first one needs no barrier after it.
	if err := qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.gdn_beta_kernel,
		batch.proj_beta[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)],
		&tb.attn_mixed, &tb.gdn_beta_alpha, &batch.attn_mixed_b, &batch.gdn_beta_b,
		2*cfg.ssm_time_step_rank, width, tokens, layer, .Ssm_Beta_Alpha,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.gdn_qkv_kernel,
		batch.proj_qkv[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate)],
		&tb.attn_mixed, &tb.gdn_conv_input, &batch.attn_mixed_b, &batch.gdn_conv_in_b,
		2*qk_dim+2*v_dim, width, tokens, layer, .Attn_Qkv_Gate,
	); err != .None {
		return err
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	if qwen4_vk_hybrid_batch_gdn_prefill_capable(cfg) && batch.gdn_prefill_pipe.pipeline != 0 {
		wide := batch.gdn_prefill_wg256_pipe.pipeline != 0
		use_wide_state := wide && tokens <= 4
		pipeline := use_wide_state ? &batch.gdn_prefill_wg256_pipe : &batch.gdn_prefill_pipe
		conv_groups := use_wide_state ? (u32(cfg.head_count)+1)/2+(u32(cfg.ssm_time_step_rank)+1)/2 : u32(cfg.head_count+cfg.ssm_time_step_rank)
		n_qk := u32(cfg.head_count)
		n_v := u32(cfg.ssm_time_step_rank)
		rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
		state_offset := u32(layer_data.rec_slot*rec_elems)
		if snap != nil && tokens > 1 {
			bind := &executor.trunk_bind
			conv_elems := (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
			if tokens > 2 {
				history := &batch.verify_state
				offset := u64(layer_data.rec_slot)*history.layer_stride
				tail := u64(tokens-2)
				qwen4_vk_hybrid_cmd_copy_begin(command)
				vk.copy_scope("copy.gdn_history")
				qwen4_vk_hybrid_cmd_copy_raw(command, &batch.gdn_conv_in_b, history.input_row, &history.gdn_inputs, offset, tail*history.input_row)
				vk.copy_scope("copy.gdn_history")
				qwen4_vk_hybrid_cmd_copy_raw(command, &batch.gdn_beta_b, history.beta_row, &history.gdn_inputs, offset+history.beta_offset, tail*history.beta_row)
				qwen4_vk_hybrid_cmd_copy_end(command, false)
			}
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
			if snap.conv_sz > 0 && snap.recurrent.size >= snap.recurrent_sz + snap.conv_sz {
				// Inline post-t==0 conv_state snapshot into the tail of
				// snap.recurrent; record_head copies the whole tail into
				// snap.conv in one transfer once all layers finish.
				conv_snap_offset := u32((snap.recurrent_sz + u64(layer_data.rec_slot)*bind.conv_stride) / size_of(f32))
				conv_params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
						kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(tokens),
						snapshot_enabled = 2, state_offset = state_offset, eps = cfg.rms_epsilon,
					},
					operation = 0, window_start = conv_snap_offset,
				}
				vk.cmd_push_constants(command, pipeline, &conv_params, u32(size_of(conv_params)))
				qwen4_trace_gdn(command, cfg, 0, tokens)
				vk.cmd_dispatch(command, conv_groups, 1)
				vk.cmd_barrier_compute(command)
			} else {
				conv0 := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
						kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = 1,
						state_offset = state_offset, eps = cfg.rms_epsilon,
					},
					operation = 0, window_start = 0,
				}
				vk.cmd_push_constants(command, pipeline, &conv0, u32(size_of(conv0)))
				qwen4_trace_gdn(command, cfg, 0, 1)
				vk.cmd_dispatch(command, conv_groups, 1)
				qwen4_vk_hybrid_cmd_copy_begin(command)
				vk.copy_scope("copy.state_snapshot")
				qwen4_vk_hybrid_cmd_copy_raw(command, &bind.conv, u64(layer_data.rec_slot)*bind.conv_stride, &snap.conv, u64(layer_data.rec_slot)*bind.conv_stride, u64(conv_elems)*size_of(f32))
				qwen4_vk_hybrid_cmd_copy_end(command, false)
				vk.cmd_bind_pipeline(command, pipeline)
				qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
				conv1 := conv0
				conv1.base.n_tokens = u32(tokens-1)
				conv1.window_start = 1
				vk.cmd_push_constants(command, pipeline, &conv1, u32(size_of(conv1)))
				qwen4_trace_gdn(command, cfg, 0, tokens-1)
				vk.cmd_dispatch(command, conv_groups, 1)
				vk.cmd_barrier_compute(command)
			}
			state_params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
				base = {
					n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
					kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(tokens),
					snapshot_enabled = 2, state_offset = state_offset, eps = cfg.rms_epsilon,
				},
				operation = 1, window_start = 0,
			}
			vk.cmd_push_constants(command, pipeline, &state_params, u32(size_of(state_params)))
			qwen4_trace_gdn(command, cfg, 1, tokens)
			vk.cmd_dispatch(command, 4, n_v)
			vk.cmd_barrier_compute(command)
			norm_params := state_params
			norm_params.base.snapshot_enabled = 0
			norm_params.operation = 2
			norm_pipeline := wide ? &batch.gdn_prefill_wg256_pipe : pipeline
			if norm_pipeline != pipeline {
				vk.cmd_bind_pipeline(command, norm_pipeline)
				qwen4_vk_hybrid_bind_set(command, norm_pipeline, batch.gdn_sets[layer])
			}
			vk.cmd_push_constants(command, norm_pipeline, &norm_params, u32(size_of(norm_params)))
			qwen4_trace_gdn(command, cfg, 2, tokens)
			norm_groups := wide ? (u32(tokens)+3)/4 : (u32(tokens)+1)/2
			vk.cmd_dispatch(command, n_v, norm_groups)
			vk.cmd_barrier_compute(command)
		} else {
			groups := [3][2]u32{{conv_groups, 1}, {4, n_v}, {n_v, (u32(tokens)+1)/2}}
			if wide {
				groups[2].y = (u32(tokens)+3)/4
			}
			for op in 0 ..< 3 {
				if op > 0 && split_dense {
					qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
				}
				op_pipeline := op == 2 && wide ? &batch.gdn_prefill_wg256_pipe : pipeline
				vk.cmd_bind_pipeline(command, op_pipeline)
				qwen4_vk_hybrid_bind_set(command, op_pipeline, batch.gdn_sets[layer])
				params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
						kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(tokens),
						snapshot_enabled = 0, state_offset = state_offset, eps = cfg.rms_epsilon,
					},
					operation = u32(op), window_start = 0,
				}
				vk.cmd_push_constants(command, op_pipeline, &params, u32(size_of(params)))
				qwen4_trace_gdn(command, cfg, op, tokens)
				vk.cmd_dispatch(command, groups[op][0], groups[op][1])
				vk.cmd_barrier_compute(command)
			}
		}
		qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
		return qwen4_vk_hybrid_batch_project(
			executor, batch, command, layer_data.gdn_out_kernel,
			batch.proj_gdn_out[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)],
			&tb.gdn_out, &tb.layer_out, &batch.gdn_out_b, &batch.layer_out_b,
			width, v_dim, tokens, layer, .Ssm_Out,
		)
	}
	if snap != nil && tokens > 1 {
		// Snap-after-first split: token 0 runs alone, this layer's recurrent
		// and convolution slices copy into the snapshot inside the same
		// command buffer, then tokens 1..<M run as
		// an independent window starting from the post-token-0 state.
		bind := &executor.trunk_bind
		rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
		conv_elems := (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
		for segment in 0 ..< 2 {
			count := 1
			if segment == 1 {
				count = tokens-1
			}
			pipeline := &executor.pipelines.gdn
			params := Qwen4_Vk_Hybrid_Gdn_Trunk_Params{
				base = {
					n_qk_heads   = u32(cfg.head_count),
					n_v_heads    = u32(cfg.ssm_time_step_rank),
					head_dim     = u32(cfg.ssm_state_size),
					kernel_size  = u32(cfg.ssm_conv_kernel),
					n_tokens     = u32(count),
					state_offset = u32(layer_data.rec_slot*rec_elems),
					eps          = cfg.rms_epsilon,
				},
				window_start = u32(segment),
			}
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			qwen4_trace_gdn(command, cfg, -1, count)
			vk.cmd_dispatch(command, u32(cfg.head_count))
			if segment == 0 {
				qwen4_vk_hybrid_cmd_copy_begin(command)
				vk.copy_scope("copy.state_snapshot")
				qwen4_vk_hybrid_cmd_copy_raw(command, &bind.recurrent, u64(layer_data.rec_slot*rec_elems)*size_of(f32), &snap.recurrent, u64(layer_data.rec_slot*rec_elems)*size_of(f32), u64(rec_elems)*size_of(f32))
				vk.copy_scope("copy.state_snapshot")
				qwen4_vk_hybrid_cmd_copy_raw(command, &bind.conv, u64(layer_data.rec_slot)*bind.conv_stride, &snap.conv, u64(layer_data.rec_slot)*bind.conv_stride, u64(conv_elems)*size_of(f32))
				if tokens > 2 {
					history := &batch.verify_state
					offset := u64(layer_data.rec_slot)*history.layer_stride
					tail := u64(tokens-2)
					vk.copy_scope("copy.gdn_history")
					qwen4_vk_hybrid_cmd_copy_raw(command, &batch.gdn_conv_in_b, history.input_row, &history.gdn_inputs, offset, tail*history.input_row)
					vk.copy_scope("copy.gdn_history")
					qwen4_vk_hybrid_cmd_copy_raw(command, &batch.gdn_beta_b, history.beta_row, &history.gdn_inputs, offset+history.beta_offset, tail*history.beta_row)
				}
				qwen4_vk_hybrid_cmd_copy_end(command, false)
			} else {
				vk.cmd_barrier_compute(command)
			}
		}
		qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
		return qwen4_vk_hybrid_batch_project(
			executor, batch, command, layer_data.gdn_out_kernel,
			batch.proj_gdn_out[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)],
			&tb.gdn_out, &tb.layer_out, &batch.gdn_out_b, &batch.layer_out_b,
			width, v_dim, tokens, layer, .Ssm_Out,
		)
	}
	if tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX {
		// The trunk keeps the recurrent tile in shared memory across the
		// window. Its reduction order differs slightly from M=1 decode.
		pipeline := &executor.pipelines.gdn
		params := Qwen4_Vk_Hybrid_Gdn_Trunk_Params{
			base = {
				n_qk_heads   = u32(cfg.head_count),
				n_v_heads    = u32(cfg.ssm_time_step_rank),
				head_dim     = u32(cfg.ssm_state_size),
				kernel_size  = u32(cfg.ssm_conv_kernel),
				n_tokens     = u32(tokens),
				state_offset = u32(layer_data.rec_slot*cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size),
				eps          = cfg.rms_epsilon,
			},
		}
		vk.cmd_bind_pipeline(command, pipeline)
		qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, -1, tokens)
		vk.cmd_dispatch(command, u32(cfg.head_count))
		vk.cmd_barrier_compute(command)
	} else {
		// Whole prompt, three ops with a barrier between them: conv + SiLU +
		// Q/K L2 norm, the state walk, then RMSNorm + sigmoid(Z).
		pipelines := [3]^vk.Compute_Pipeline{&batch.gdn_prefill_pipe, &batch.gdn_prefill_pipe, &batch.gdn_prefill_pipe}
		n_qk := u32(cfg.head_count)
		n_v := u32(cfg.ssm_time_step_rank)
		groups := [3][2]u32{{n_qk+n_v, 1}, {4, n_v}, {n_v, (u32(tokens)+1)/2}}
		if batch.gdn_prefill_wg256_pipe.pipeline != 0 {
			pipelines[2] = &batch.gdn_prefill_wg256_pipe
			groups[2].y = (u32(tokens)+3)/4
		}
		if batch.gdn_walk_pipe.pipeline != 0 {
			pipelines[1] = &batch.gdn_walk_pipe
			groups[1].x = 2
		}
		for op in 0 ..< 3 {
			if op > 0 && split_dense {
				qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			}
			pipeline := pipelines[op]
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
			params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
				base = {
					n_qk_heads       = n_qk,
					n_v_heads        = n_v,
					head_dim         = u32(cfg.ssm_state_size),
					kernel_size      = u32(cfg.ssm_conv_kernel),
					n_tokens         = u32(tokens),
					snapshot_enabled = 0,
					state_offset     = u32(layer_data.rec_slot*cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size),
					eps              = cfg.rms_epsilon,
				},
				operation = u32(op),
			}
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			qwen4_trace_gdn(command, cfg, op, tokens)
			vk.cmd_dispatch(command, groups[op][0], groups[op][1])
			vk.cmd_barrier_compute(command)
		}
	}
	return qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.gdn_out_kernel,
		batch.proj_gdn_out[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)],
		&tb.gdn_out, &tb.layer_out, &batch.gdn_out_b, &batch.layer_out_b,
		width, v_dim, tokens, layer, .Ssm_Out,
	)
}

@(private)
qwen4_vk_hybrid_batch_dispatch_qsa_op :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
	params: ^Qwen4_Vk_Hybrid_Qsa_Params,
	groups_x: u32,
	groups_y: u32,
	groups_z: u32 = 1,
) {
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, params, u32(size_of(params^)))
	vk.cmd_dispatch(command, groups_x, groups_y, groups_z)
}

@(private)
qwen4_vk_hybrid_batch_record_qsa :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	pos: int,
	tokens: int,
	split_dense: bool = false,
	trunk_submitted: ^bool = nil,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	bind := &executor.trunk_bind
	ts := &layer_data.trunk_sets
	tb := &executor.trunk_buffers
	width := cfg.embedding_length
	key_length := cfg.key_length
	kv_dim := cfg.head_count_kv*key_length
	q_dim := cfg.head_count*key_length
	idx_heads := cfg.indexer_head_count
	idx_dim := cfg.indexer_key_length
	kpool := qwen4_state_compress_ratio(cfg)
	if kpool <= 0 {
		return .Unsupported_Weights
	}
	vk.cmd_trace_phase(command, "qsa-proj")
	projections: [5]struct {
		kernel: Qwen4_Vk_Hybrid_Gemv,
		gemm:   vulkan.DescriptorSet,
		single: vulkan.DescriptorSet,
		s_act:  ^vk.Buffer,
		s_out:  ^vk.Buffer,
		b_out:  ^vk.Buffer,
		rows:   int,
		lora:   bool,
		target: Qwen4_LoRA_Target,
	} = {
		{layer_data.qsa_q_kernel, batch.proj_q[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q)], &tb.attn_mixed, &tb.q_packed, &batch.q_packed_b, 2*q_dim, true, .Attn_Q},
		{layer_data.qsa_k_kernel, batch.proj_k[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K)], &tb.attn_mixed, &tb.k_buf, &batch.k_buf_b, kv_dim, true, .Attn_K},
		{layer_data.qsa_v_kernel, batch.proj_v[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V)], &tb.attn_mixed, &tb.v_buf, &batch.v_buf_b, kv_dim, true, .Attn_V},
		{layer_data.qsa_idx_q_kernel, batch.proj_idx_q[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q)], &tb.attn_mixed, &tb.idx_q_buf, &batch.idx_q_b, idx_heads*idx_dim, true, .Indexer_Q},
		{layer_data.qsa_idx_k_kernel, batch.proj_idx_k[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K)], &tb.attn_mixed, &tb.idx_k_buf, &batch.idx_k_b, idx_dim, true, .Indexer_K},
	}
	for projection in projections {
		if err := qwen4_vk_hybrid_batch_project(
			executor, batch, command, projection.kernel, projection.gemm,
			projection.single, projection.s_act, projection.s_out,
			&batch.attn_mixed_b, projection.b_out, projection.rows, width, tokens,
			layer if projection.lora else -1, projection.target,
		); err != .None {
			return err
		}
	}
	vk.cmd_barrier_compute_buffers(command, {&batch.q_packed_b, &batch.k_buf_b, &batch.v_buf_b, &batch.idx_q_b, &batch.idx_k_b})
	append_groups := cfg.head_count+cfg.head_count_kv
	if qwen4_vk_hybrid_qsa_index_bytes(idx_dim) == size_of(u16) {
		append_groups += 1
	} else {
		qwen4_vk_hybrid_cmd_copy_begin(command)
		idx_offset, idx_bytes := qwen4_vk_hybrid_batch_qsa_idx_copy(layer_data.attn_slot, bind.idx_raw_stride, pos, tokens, idx_dim)
		vk.copy_scope("copy.qsa_index")
		qwen4_vk_hybrid_cmd_copy_raw(command, &batch.idx_k_b, 0, &bind.idx_raw, idx_offset, idx_bytes)
		qwen4_vk_hybrid_cmd_copy_end(command, false)
	}
	seq_len := pos+tokens
	pool_total := seq_len/kpool
	new_pools := pool_total-pos/kpool
	params := Qwen4_Vk_Hybrid_Qsa_Params{
		operation   = 0,
		seq_len     = u32(seq_len),
		pos_offset  = u32(pos),
		token_count = u32(tokens),
		max_seq     = u32(bind.max_seq),
		n_head      = u32(cfg.head_count),
		n_head_kv   = u32(cfg.head_count_kv),
		head_dim    = u32(key_length),
		idx_heads   = u32(idx_heads),
		idx_dim     = u32(idx_dim),
		kpool       = u32(kpool),
		top_k       = u32(cpu.QWEN4_QSA_TOP_K),
		pool_top_k  = u32(cpu.QWEN4_QSA_POOL_TOP_K),
		n_rot       = u32(cfg.rope_dim),
		freq_base   = cfg.rope_freq_base,
		eps         = cfg.rms_epsilon,
		scale       = 1.0/math.sqrt_f32(f32(key_length)),
	}
	qwen4_vk_qsa_rope(command, bind.state, &batch.idx_k_b, &params, batch.max_tokens, layer_data.attn_slot)
	pipeline := &executor.pipelines.qsa
	sparse_needed := seq_len > cpu.QWEN4_QSA_TOP_K
	max_splits := qwen4_vk_hybrid_qsa_decode_splits(min(seq_len, cpu.QWEN4_QSA_TOP_K + kpool - 1))
	use_split_attn := tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX && !QWEN4_VK_F32_KV && key_length == 256 && max_splits > 1
	for operation in 0 ..< 2 {
		params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(u32(operation), idx_dim)
		groups_x := u32(append_groups) if operation == 0 else u32(idx_heads+new_pools)
		qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, pipeline, batch.qsa_set[layer], &params, groups_x, u32(tokens))
		if operation == 0 {
			vk.cmd_barrier_compute_buffers(command, {&batch.q_packed_b, &bind.k_cache, &bind.v_cache, &bind.idx_raw})
		} else {
			vk.cmd_barrier_compute_buffers(command, {&batch.idx_q_b, &bind.idx_pool})
		}
	}
	attn_groups_x, attn_full_op, attn_split_op := qwen4_vk_qsa_dispatch_shape(cfg, key_length, tokens <= QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX)
	// Selection and attention grow with position. Slice them along tokens,
	// one submission per slice, so no submission grows with context length.
	score_rows := min(tokens, int(batch.score_b.size/size_of(u32))/max(pool_total, 1))
	lane_score := qwen4_vk_qsa_lane_score(idx_heads, idx_dim)
	slice_rows := tokens
	if split_dense && !use_split_attn && batch.qsa_slice_work > 0 {
		qsa_seed := executor.ctx.low_priority ? QWEN4_QSA_SLICE_WORK_LOW : QWEN4_QSA_SLICE_WORK_HIGH
		effective_work := qwen4_vk_hybrid_qsa_effective_slice_work(batch.qsa_slice_work, qsa_seed, pos, tokens)
		slice_rows = qwen4_vk_hybrid_qsa_slice_rows(effective_work, pos, tokens, kpool, lane_score)
		if sparse_needed && !lane_score && pool_total >= QWEN4_QSA_FALLBACK_RANK_SPLIT_POOLS {
			slice_rows = min(slice_rows, QWEN4_QSA_FALLBACK_RANK_MAX_ROWS)
		}
	}
	if sparse_needed {
		slice_rows = min(slice_rows, score_rows)
	}
	split_qsa_stages := split_dense && sparse_needed && pool_total >= QWEN4_QSA_PROACTIVE_SPLIT_POOLS
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	vk.cmd_trace_phase(command, "qsa-attn")
	attn_set := batch.qsa_set[layer]
	if split_dense && !use_split_attn && batch.kv_stage_b.handle != 0 && qwen4_kv_stage_pays(seq_len, tokens) {
		qwen4_kv_record_stage(executor, command, layer, layer_data.attn_slot, seq_len, trunk_submitted, dense_slot) or_return
		attn_set = batch.qsa_stage_set[layer]
	}
	for base := 0; base < tokens; base += slice_rows {
		rows := min(slice_rows, tokens-base)
		params.token_base = u32(base)
		params.slice_rows = u32(rows)
		params.score_row = u32(base)
		if base > 0 {
			qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
		}
		if sparse_needed && pool_total > 0 {
			vk.cmd_trace_phase(command, "qsa-score")
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(2, idx_dim)
			score_pipeline := pipeline
			groups_x, groups_y := qwen4_vk_hybrid_batch_qsa_op2_grid(&executor.ctx.caps, pool_total, rows, idx_heads, idx_dim)
			if lane_score {
				row_tile := 16 if rows >= 16 else 4
				score_pipeline = &executor.pipelines.qsa_score_prefill if row_tile == 16 else &executor.pipelines.qsa_score
				groups_x, groups_y = qwen4_vk_qsa_lane_score_grid(pool_total, rows, row_tile)
			}
			vk.cmd_describe_dispatch(command, batch = u32(rows), ctx = u32(trace_round_ctx(pos+tokens, tokens)))
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, score_pipeline, batch.qsa_set[layer], &params, groups_x, groups_y)
			vk.cmd_barrier_compute_buffers(command, {&batch.score_b})
			if split_qsa_stages {
				qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			}
		}
		if sparse_needed {
			vk.cmd_trace_phase(command, "qsa-select")
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(3, idx_dim)
			vk.cmd_describe_dispatch(command, batch = u32(rows), ctx = u32(trace_round_ctx(pos+tokens, tokens)))
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, &executor.pipelines.qsa_select, batch.qsa_set[layer], &params, 1, u32(rows))
			if use_split_attn || base+rows < tokens {
				vk.cmd_barrier_compute_buffers(command, {&batch.score_b, &batch.list_b})
			} else {
				vk.cmd_barrier_compute_buffers(command, {&batch.list_b})
			}
			if split_qsa_stages {
				qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			}
		}
		vk.cmd_trace_phase(command, "qsa-attn")
		if use_split_attn {
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(attn_split_op, idx_dim)
			qwen4_trace_qsa(executor, command, attn_split_op, attn_groups_x, pos, tokens, base, rows, max_splits)
			split_pipeline := &executor.pipelines.qsa_split if attn_split_op == QWEN4_VK_HYBRID_QSA_SPLIT_OP else pipeline
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, split_pipeline, batch.qsa_set[layer], &params, attn_groups_x, u32(rows), u32(max_splits))
			vk.cmd_barrier_compute_buffers(command, {&batch.score_b})
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(14, idx_dim)
			qwen4_trace_qsa(executor, command, 14, 0, pos, tokens, base, rows, max_splits)
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, pipeline, batch.qsa_set[layer], &params, u32(cfg.head_count), u32(rows), 4)
			vk.cmd_barrier_compute_buffers(command, {&batch.attn_out_b})
		} else {
			attn_pipeline := pipeline
			if attn_full_op == 10 && executor.pipelines.qsa_prefill.pipeline != 0 {
				attn_pipeline = &executor.pipelines.qsa_prefill
			}
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(attn_full_op, idx_dim)
			qwen4_trace_qsa(executor, command, attn_full_op, attn_groups_x, pos, tokens, base, rows, 0)
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, attn_pipeline, attn_set, &params, attn_groups_x, u32(rows))
			vk.cmd_barrier_compute_buffers(command, {&batch.attn_out_b})
		}
	}
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	vk.cmd_trace_phase(command, "qsa-proj")
	return qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.qsa_out_kernel,
		batch.proj_qsa_out[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output)],
		&tb.attn_out_buf, &tb.layer_out, &batch.attn_out_b, &batch.layer_out_b,
		width, q_dim, tokens, layer, .Attn_Output,
	)
}

@(private)
qwen4_vk_hybrid_batch_dispatch_ple_op :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	operation: u32,
	tokens: int,
	snapshot_enabled: u32 = 0,
) {
	cfg := &executor.weights.cfg
	pipeline := &executor.pipelines.ple
	params := Qwen4_Vk_Hybrid_Ple_Params{
		operation        = operation,
		streams          = u32(cfg.hc_count),
		width            = u32(cfg.embedding_length),
		kernel_size      = u32(cfg.ple.conv_kernel),
		dilation         = u32(cfg.ple.ngram_size),
		tokens           = u32(tokens),
		snapshot_enabled = snapshot_enabled,
		eps              = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(cfg.hc_count), u32(tokens))
}

@(private)
qwen4_vk_hybrid_batch_record_ple :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	split_dense: bool = false,
	trunk_submitted: ^bool = nil,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	ts := &layer_data.trunk_sets
	tb := &executor.trunk_buffers
	width := cfg.embedding_length
	hidden := cfg.hc_count*width
	ple_in := 2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length
	if err := qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.ple_key_kernel,
		batch.proj_ple_key[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key)],
		&tb.ple_emb_buf, &tb.ple_key_buf, &batch.ple_emb_b, &batch.ple_key_b,
		hidden, ple_in, tokens, layer, .Ple_Key,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	if err := qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.ple_val_kernel,
		batch.proj_ple_val[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value)],
		&tb.ple_emb_buf, &tb.ple_val_buf, &batch.ple_emb_b, &batch.ple_val_b,
		width, ple_in, tokens, layer, .Ple_Value,
	); err != .None {
		return err
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	for operation in ([?]u32{5, 2, 3}) {
		save_prefixes := u32(2) if snap != nil && operation == 2 else u32(0)
		qwen4_vk_hybrid_batch_dispatch_ple_op(executor, command, batch.ple_set[layer], operation, tokens, save_prefixes)
		vk.cmd_barrier_compute(command)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_mixer_for :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	ffn: bool,
) -> Qwen4_Vk_Hybrid_Batch_Mixer {
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	layer_data := &executor.layers[layer]
	tw := &layer_data.trunk_weights
	ts := &layer_data.trunk_sets
	if !ffn {
		return Qwen4_Vk_Hybrid_Batch_Mixer{
			down_w      = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)],
			up_w        = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)],
			down_kernel = layer_data.hc_attn_down_kernel,
			up_kernel   = layer_data.hc_attn_up_kernel,
			down_single = ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)],
			up_single   = ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)],
			mixed_out   = &batch.attn_mixed_b,
			set_index   = layer*2,
			has_inject  = true,
			down_dtype  = block.hc_attn_down_inject.dtype,
			down_cols   = cfg.hc_count*cfg.embedding_length,
			down_rows   = cfg.hc_low_rank+cfg.hc_count,
			hc_mixer    = .Attn,
			lora_layer  = layer,
		}
	}
	return Qwen4_Vk_Hybrid_Batch_Mixer{
		down_w      = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)],
		up_w        = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)],
		down_kernel = layer_data.hc_ffn_down_kernel,
		up_kernel   = layer_data.hc_ffn_up_kernel,
		down_single = ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)],
		up_single   = ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)],
		mixed_out   = &batch.ffn_mixed_b,
		set_index   = layer*2+1,
		has_inject  = true,
		down_dtype  = block.hc_ffn_down_inject.dtype,
		down_cols   = cfg.hc_count*cfg.embedding_length,
		down_rows   = cfg.hc_low_rank+cfg.hc_count,
		hc_mixer    = .Ffn,
		lora_layer  = layer,
	}
}

@(private)
qwen4_vk_hybrid_batch_head_mixer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Batch_Mixer {
	cfg := &executor.weights.cfg
	return Qwen4_Vk_Hybrid_Batch_Mixer{
		down_w      = &executor.head_down,
		up_w        = &executor.head_up,
		down_kernel = executor.head_down_kernel,
		up_kernel   = executor.head_up_kernel,
		down_single = executor.head_down_set,
		up_single   = executor.head_up_set,
		mixed_out   = &batch.head_b,
		set_index   = len(executor.layers)*2,
		has_inject  = false,
		down_dtype  = executor.weights.output_hc_down.dtype,
		down_cols   = cfg.hc_count*cfg.embedding_length,
		down_rows   = cfg.hc_low_rank,
		hc_mixer    = .Head,
		lora_layer  = -1,
	}
}

QWEN4_VK_HYBRID_WARM_PREFILL_UPLOADS_PER_LAYER :: 2

// qwen4_vk_hybrid_batch_plan_buckets records one layer's bucketed route
// accesses and reserves slabs before staging. Warm prefill gives the bounded
// upload allowance to the largest non-resident buckets.
@(private)
qwen4_vk_hybrid_batch_plan_buckets :: proc(
	manager: ^Residency_Manager,
	routes: ^Qwen4_Batch_Routes,
	layer: int,
	promoting: bool,
	hysteresis_margin: u32,
) {
	active := len(routes.active_experts)
	for bucket_index in 0 ..< active {
		expert_id := routes.active_experts[bucket_index]
		offset := routes.bucket_offsets[bucket_index]
		count := routes.bucket_offsets[bucket_index+1]-offset
		routes.gpu_storage[bucket_index] = Qwen4_Route_Bucket{
			expert_id    = expert_id,
			slab_index   = -1,
			bucket_index = i32(bucket_index),
			offset       = offset,
			count        = count,
		}
		_ = residency_prefill_lookup(manager, layer, int(expert_id), u32(count))
	}
	if !promoting {
		return
	}
	candidates := routes.gpu_storage[:active]
	uploads_left := active
	if manager.warm_start {
		uploads_left = QWEN4_VK_HYBRID_WARM_PREFILL_UPLOADS_PER_LAYER
		candidates = routes.cpu_storage[:active]
		copy(candidates, routes.gpu_storage[:active])
		slice.sort_by(candidates, proc(left, right: Qwen4_Route_Bucket) -> bool {
			if left.count == right.count {
				return left.expert_id < right.expert_id
			}
			return left.count > right.count
		})
	}
	for bucket in candidates {
		if uploads_left == 0 {
			break
		}
		expert_id := int(bucket.expert_id)
		if residency_slab_for(manager, layer, expert_id) < 0 &&
		   residency_prefill_admit(manager, layer, expert_id, u32(bucket.count), hysteresis_margin, routes.active_experts) {
			routes.gpu_storage[bucket.bucket_index].promoted = true
			uploads_left -= 1
		}
	}
}

// qwen4_vk_hybrid_batch_prefill_offload_rows is the row budget that stays on
// the GPU offload tier for `eligible_rows` non-resident rows and a CPU share in
// per mille. The rest runs on the CPU, smallest buckets first.
@(private)
qwen4_vk_hybrid_batch_prefill_offload_rows :: proc(eligible_rows: int, cpu_permille: int) -> int {
	if eligible_rows <= 0 {
		return 0
	}
	share := clamp(cpu_permille, 0, 1000)
	return eligible_rows * (1000-share) / 1000
}

// qwen4_vk_hybrid_batch_adapt_prefill_cpu moves the CPU share toward the point
// where its expert job fills the GPU expert window. The samples are the previous
// layer's, so the step is applied before the next split. A pinned share skips
// the loop for A/B measurement.
@(private)
qwen4_vk_hybrid_batch_adapt_prefill_cpu :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch) {
	if executor.prefill_cpu_fixed {
		return
	}
	cpu_ns := batch.prefill_cpu_ns_ewma
	expert_ns := batch.prefill_expert_ns_ewma
	if cpu_ns == 0 || expert_ns == 0 {
		return
	}
	if cpu_ns*4 < expert_ns*3 {
		executor.prefill_cpu_permille = min(executor.prefill_cpu_permille+QWEN4_VK_HYBRID_BATCH_PREFILL_CPU_STEP, QWEN4_VK_HYBRID_BATCH_PREFILL_CPU_MAX)
	} else if cpu_ns*10 > expert_ns*9 {
		executor.prefill_cpu_permille = max(executor.prefill_cpu_permille-QWEN4_VK_HYBRID_BATCH_PREFILL_CPU_STEP, 0)
	}
}

// qwen4_vk_hybrid_batch_resident_slab is the slab that holds an expert, or -1. A
// FITQ expert has no slab: the index is the expert id, and the lookup pins the
// expert in its pool until the next epoch.
@(private)
qwen4_vk_hybrid_batch_resident_slab :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer, expert: int) -> i32 {
	if fitq := executor.fitq_vk; fitq != nil {
		_, _, _, resident := qwen4_vk_fitq_pool_slot(&fitq.pool, layer, expert)
		return i32(expert) if resident else -1
	}
	manager := &executor.residency
	slab := residency_slab_for(manager, layer, expert)
	if slab >= 0 && slab < len(manager.slabs) {
		occupant := &manager.slabs[slab]
		if occupant.occupant && int(occupant.layer) == layer && int(occupant.expert) == expert {
			return i32(slab)
		}
	}
	return -1
}

// qwen4_vk_hybrid_batch_offload_limits gives the smallest bucket that the offload
// tier takes, and how many buckets it takes for one layer.
@(private)
qwen4_vk_hybrid_batch_offload_limits :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, layer: int, promote: bool,
) -> (min_entries, limit: int) {
	sdma_active := qwen4_vk_hybrid_batch_sdma_active(batch)
	limit = (promote && sdma_active) ? len(batch.routes.offload_storage) : batch.offload_slots
	if executor.fitq_vk != nil {
		if !promote {
			// Verify has only 2..5 tokens: streaming 1-row misses over PCIe on
			// the compute queue cost 43 ms/round in mtp_base.tracy. Keep them
			// on the CPU (overlapped with GPU work) and leave prefill unchanged.
			return QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES, 0
		}
		return 1, len(batch.routes.offload_storage)
	}
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	gate, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !up_ok || !down_ok || qwen4_vk_lora_layer_expert_active(&executor.lora, layer) ||
	   !qwen4_vk_hybrid_batch_offload_capable(batch, gate, up, down, cfg.embedding_length, cfg.expert_ff_len) {
		return QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES, 0
	}
	return qwen4_vk_hybrid_batch_offload_min_entries(gate, up, down, sdma_active, promote), limit
}

// qwen4_vk_hybrid_batch_offload_usable reports whether the offload tier has kernels
// for a bucket of `count` rows. Call it only when the limit of the tier is not 0.
@(private)
qwen4_vk_hybrid_batch_offload_usable :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, layer, count: int,
) -> bool {
	if executor.fitq_vk != nil {
		return true
	}
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	gate, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	return qwen4_vk_hybrid_batch_indexed_usable(executor, batch, gate, up, down, count) ||
		(qwen4_vk_hybrid_batch_use_batched_mat(batch, gate, cfg.embedding_length, count) &&
		 qwen4_vk_hybrid_batch_use_batched_mat(batch, up, cfg.embedding_length, count) &&
		 qwen4_vk_hybrid_batch_use_batched_mat(batch, down, cfg.expert_ff_len, count))
}

@(private)
qwen4_vk_hybrid_batch_moe_split :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	promote: bool,
) -> (gpu_entries: int, cpu_entries: int, err: Qwen4_Vk_Hybrid_Error) {
	routes := &batch.routes
	fitq := executor.fitq_vk
	manager := &executor.residency if fitq == nil else &fitq.pool.residency
	active := len(routes.active_experts)
	if active > len(routes.gpu_storage) {
		return 0, 0, .Invalid_Argument
	}
	for index in 0 ..< active {
		count := routes.bucket_offsets[index+1]-routes.bucket_offsets[index]
		if int(count) > batch.max_tokens {
			return 0, 0, .Unsupported_Weights
		}
	}
	// The slabs of a FITQ pool have no fixed size, and only its own worker fills them.
	promoting := promote && !executor.freeze_promotions && active > 0 && fitq == nil
	if fitq != nil {
		qwen4_vk_fitq_pool_next_epoch(&fitq.pool)
	}
	qwen4_vk_hybrid_batch_plan_buckets(
		manager,
		routes,
		layer,
		promoting,
		executor.promote_hysteresis_margin,
	)
	sdma_active := qwen4_vk_hybrid_batch_sdma_active(batch)
	offload_min, offload_limit := qwen4_vk_hybrid_batch_offload_limits(executor, batch, layer, promote)
	// The prefill balance only applies to the streaming tier: a bucket that
	// cannot offload is already on the CPU, and verify keeps its fixed split.
	cpu_permille := 0
	if promote && sdma_active && offload_limit > 0 {
		qwen4_vk_hybrid_batch_adapt_prefill_cpu(executor, batch)
		cpu_permille = executor.prefill_cpu_permille
	}
	gpu_count := 0
	cpu_count := 0
	candidate_count := 0
	resident_rows := 0
	for bucket_index in 0 ..< active {
		bucket := routes.gpu_storage[bucket_index]
		// The occupant is re-read here, after every access of this layer: a
		// promotion above may have taken this expert's slab for a later one.
		bucket.slab_index = qwen4_vk_hybrid_batch_resident_slab(executor, layer, int(bucket.expert_id))
		upload_failed := false
		if bucket.slab_index >= 0 && bucket.promoted {
			slab_index := int(bucket.slab_index)
			manager.slab_for_expert[layer*manager.expert_count+int(bucket.expert_id)] = -1
			_, payload_ok := qwen4_vk_hybrid_batch_expert_payload(executor, layer, int(bucket.expert_id))
			slab_data := &executor.slabs[slab_index]
			if !payload_ok || slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
				qwen4_vk_hybrid_finish_upload(executor, slab_index, false)
				upload_failed = true
			}
		}
		if upload_failed {
			bucket.slab_index = -1
		}
		if bucket.slab_index >= 0 {
			routes.gpu_storage[gpu_count] = bucket
			gpu_count += 1
			gpu_entries += int(bucket.count)
			resident_rows += int(bucket.count)
			continue
		}
		if !upload_failed && offload_limit > 0 {
			routes.offload_storage[candidate_count] = bucket
			candidate_count += 1
			continue
		}
		routes.cpu_storage[cpu_count] = bucket
		cpu_count += 1
		cpu_entries += int(bucket.count)
	}
	offload_count := 0
	batch.prefill_cpu_policy_rows = 0
	batch.prefill_offload_rows = 0
	if candidate_count > 0 {
		// Prioritize the largest non-resident buckets for GPU streaming so
		// small tail buckets stay on CPU and overlap inside GPU compute time.
		candidates := routes.offload_storage[:candidate_count]
		slice.sort_by(candidates, proc(left, right: Qwen4_Route_Bucket) -> bool {
			if left.count == right.count {
				return left.expert_id < right.expert_id
			}
			return left.count > right.count
		})
		eligible_rows := 0
		for bucket in candidates {
			count := int(bucket.count)
			if count >= offload_min {
				eligible_rows += count
			}
		}
		gpu_row_budget := qwen4_vk_hybrid_batch_prefill_offload_rows(eligible_rows, cpu_permille)
		gpu_offload_rows := 0
		policy_cpu_rows := 0
		for bucket in candidates {
			count := int(bucket.count)
			usable := count >= offload_min && qwen4_vk_hybrid_batch_offload_usable(executor, batch, layer, count)
			// Keep the first eligible bucket on the GPU even when it alone
			// exceeds the row budget: a bucket is indivisible, and the CPU
			// controller corrects the share on the next layer.
			fits := gpu_row_budget > 0 && (gpu_offload_rows == 0 || gpu_offload_rows+count <= gpu_row_budget)
			if offload_count < offload_limit && usable && fits {
				routes.offload_storage[offload_count] = bucket
				offload_count += 1
				gpu_entries += count
				gpu_offload_rows += count
				continue
			}
			routes.cpu_storage[cpu_count] = bucket
			cpu_count += 1
			cpu_entries += count
			if usable {
				policy_cpu_rows += count
			}
		}
		batch.prefill_cpu_policy_rows = i32(policy_cpu_rows)
		batch.prefill_offload_rows = i32(gpu_offload_rows)
	}
	routes.gpu_buckets = routes.gpu_storage[:gpu_count]
	routes.offload_buckets = routes.offload_storage[:offload_count]
	routes.cpu_buckets = routes.cpu_storage[:cpu_count]
	if fitq != nil {
		// Prefill uploads non-resident buckets into the offload scratch instead of
		// placing them in the pool. Count pool hits and non-resident route slots so
		// `moe.hits` and `moe.misses` match the decode convention.
		offload_rows := gpu_entries - resident_rows
		fitq.pool.hits += u64(resident_rows)
		fitq.pool.misses += u64(offload_rows + cpu_entries)
	}
	return gpu_entries, cpu_entries, .None
}

@(private)
qwen4_vk_hybrid_batch_record_gpu_bucket :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	bucket: Qwen4_Route_Bucket,
	gpu_offset: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	count := int(bucket.count)
	slab := int(bucket.slab_index)
	if executor.fitq_vk != nil {
		chunk, offset := qwen4_vk_hybrid_batch_expert_home(executor, layer, bucket)
		return qwen4_vk_fitq_batch_record_wave(executor, batch, command, layer, {{bucket, gpu_offset, chunk, offset}}, offloaded = false)
	}
	if count <= 0 || slab < 0 || slab >= len(batch.slab_gate) {
		return .Invalid_Argument
	}
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !up_ok || !down_ok {
		return .Unsupported_Weights
	}
	// Gather this bucket's token rows contiguously (entry order).
	qwen4_vk_hybrid_batch_gather_bucket_rows(batch, command, bucket, width)
	// A one-entry bucket takes the fast single-token GEMV slab path instead
	// of a 128-wide tiled GEMM dispatch; small buckets (2..5) take GEMV-M
	// through the same slab sets when the kernels allow it.
	if count > 1 && qwen4_vk_hybrid_batch_use_batched_mat(batch, gate_kernel, width, count) &&
	   qwen4_vk_hybrid_batch_use_batched_mat(batch, up_kernel, width, count) &&
	   qwen4_vk_hybrid_batch_use_batched_mat(batch, down_kernel, ff, count) {
		sets := Qwen4_Vk_Hybrid_Batch_Expert_Sets {
			gate = batch.slab_gate[slab],
			up   = batch.slab_up[slab],
			down = batch.slab_down[slab],
		}
		qwen4_vk_hybrid_batch_record_expert_bucket(
			executor, batch, command, layer, bucket, gpu_offset,
			gate_kernel, up_kernel, down_kernel, sets,
		) or_return
		if count > QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX &&
		   (qwen4_vk_hybrid_batch_is_iq_gemm_kernel(gate_kernel) ||
		    qwen4_vk_hybrid_batch_is_iq_gemm_kernel(up_kernel) ||
		    qwen4_vk_hybrid_batch_is_iq_gemm_kernel(down_kernel)) {
			executor.counters.prefill_slab_iq_gemm_rows += u64(count)
		}
		return .None
	} else {
		// Single-token GEMV path through the existing slab sets: each entry
		// runs sequentially in this submission, so the shared single-token
		// buffers are safe.
		slab_data := &executor.slabs[slab]
		expert := int(bucket.expert_id)
		for entry_index in 0 ..< count {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			if executor.hadamard_enabled {
				vk.copy_scope("copy.moe_input")
				qwen4_vk_hybrid_cmd_copy_raw(command, &batch.moe_mixed_rot_b, u64(entry_index*width)*size_of(f32), &executor.buffers.moe_input, 0, u64(width)*size_of(f32))
			} else {
				vk.copy_scope("copy.moe_rows")
				qwen4_vk_hybrid_cmd_copy_raw(command, &batch.moe_in_b, u64(entry_index*width)*size_of(f32), &executor.buffers.input, 0, u64(width)*size_of(f32))
			}
			qwen4_vk_hybrid_cmd_copy_end(command, false)
			expert_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, gate_kernel, slab_data.gate, ff, width, 0); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Gate, expert,
				expert_in, 0, width,
				&executor.buffers.expert_gate, 0, ff, 1,
			); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, up_kernel, slab_data.up, ff, width, 0); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Up, expert,
				expert_in, 0, width,
				&executor.buffers.expert_up, 0, ff, 1,
			); err != .None {
				return err
			}
			vk.cmd_barrier_compute(command)
			qwen4_vk_hybrid_dispatch_swiglu(executor, command, ff)
			vk.cmd_barrier_compute(command)
			if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
				qwen4_vk_hybrid_dispatch_hadamard(
					executor, command, &executor.buffers.expert_swiglu, &executor.buffers.expert_swiglu,
					0, 0, 1, ff, executor.hadamard_expert_swiglu_set,
				) or_return
				vk.cmd_barrier_compute(command)
			}
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, down_kernel, slab_data.down, width, ff, 0); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Down, expert,
				&executor.buffers.expert_swiglu, 0, ff,
				&executor.buffers.expert_outputs, 0, width, 1,
			); err != .None {
				return err
			}
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_rows")
			qwen4_vk_hybrid_cmd_copy_raw(command, &executor.buffers.expert_outputs, 0, &batch.moe_bucket_b, u64(entry_index*width)*size_of(f32), u64(width)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
	}
	// Scatter the bucket rows contiguously at `gpu_offset` in the device-local
	// MoE output region for the GPU combine shader.
	qwen4_vk_hybrid_batch_scatter_bucket_rows(batch, command, bucket, gpu_offset, width)
	return .None
}

// qwen4_vk_hybrid_batch_gather_bucket_rows copies a bucket's token rows into
// `moe_in_b` contiguously, in entry order: the grouped GEMM reads one
// token-major block instead of the chunk's scattered routing rows.
@(private)
qwen4_vk_hybrid_batch_gather_bucket_rows :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	bucket: Qwen4_Route_Bucket,
	width: int,
) {
	qwen4_vk_hybrid_cmd_copy_begin(command)
	entries := batch.routes.entries[int(bucket.offset):][:int(bucket.count)]
	row_bytes := vulkan.DeviceSize(width)*size_of(f32)
	regions: [QWEN4_VK_HYBRID_BATCH_MAX_TOKENS]vulkan.BufferCopy = ---
	src_buf := &batch.moe_mixed_rot_b if batch.moe_mixed_rot_b.handle != 0 else &batch.ffn_mixed_b
	vk.gpu_zone(command.ctx, command.buffer, "copy.moe_gather", u64(len(entries))*u64(row_bytes))
	for start := 0; start < len(entries); start += len(regions) {
		part := entries[start:min(start+len(regions), len(entries))]
		for entry, index in part {
			regions[index] = {
				vulkan.DeviceSize(src_buf.base)+vulkan.DeviceSize(entry.token_idx)*row_bytes,
				vulkan.DeviceSize(batch.moe_in_b.base)+vulkan.DeviceSize(start+index)*row_bytes,
				row_bytes,
			}
		}
		vulkan.CmdCopyBuffer(command.buffer, src_buf.handle, batch.moe_in_b.handle, u32(len(part)), &regions[0])
	}
	qwen4_vk_hybrid_cmd_copy_end(command, false)
}

// qwen4_vk_hybrid_batch_scatter_bucket_rows appends a bucket's computed rows
// to the contiguous GPU readback region at `gpu_offset` entry slots.
@(private)
qwen4_vk_hybrid_batch_scatter_bucket_rows :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	bucket: Qwen4_Route_Bucket,
	gpu_offset, width: int,
) {
	qwen4_vk_hybrid_cmd_copy_begin(command)
	row_bytes := u64(width)*size_of(f32)
	vk.copy_scope("copy.moe_rows")
	qwen4_vk_hybrid_cmd_copy_raw(command, &batch.moe_bucket_b, 0, &batch.moe_out_b, u64(gpu_offset)*row_bytes, u64(bucket.count)*row_bytes)
	qwen4_vk_hybrid_cmd_copy_end(command, false)
}

// qwen4_vk_hybrid_batch_record_expert_bucket runs one gathered bucket through
// the three expert projections bound by `sets` and scatters its rows. `sets`
// reads the expert's weights from a resident slab or from the offload scratch
// slab, so both tiers share this recording.
@(private)
qwen4_vk_hybrid_batch_record_expert_bucket :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	bucket: Qwen4_Route_Bucket,
	gpu_offset: int,
	gate_kernel, up_kernel, down_kernel: Qwen4_Vk_Hybrid_Gemv,
	sets: Qwen4_Vk_Hybrid_Batch_Expert_Sets,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	count := int(bucket.count)
	expert := int(bucket.expert_id)
	if err := qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, gate_kernel, sets.gate, ff, width, count); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_expert_lora(
		executor, command, layer, .Gate, expert,
		&batch.moe_in_b, 0, width, &batch.moe_gate_b, 0, ff, count,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, up_kernel, sets.up, ff, width, count); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_expert_lora(
		executor, command, layer, .Up, expert,
		&batch.moe_in_b, 0, width, &batch.moe_up_b, 0, ff, count,
	); err != .None {
		return err
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.moe_swiglu_set, count*ff)
	vk.cmd_barrier_compute(command)
	if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, command, &batch.moe_sw_b, &batch.moe_sw_b,
			0, 0, count, ff, batch.hadamard_sw_set,
		) or_return
		vk.cmd_barrier_compute(command)
	}
	if err := qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, down_kernel, sets.down, width, ff, count); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_expert_lora(
		executor, command, layer, .Down, expert,
		&batch.moe_sw_b, 0, ff, &batch.moe_bucket_b, 0, width, count,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_batch_scatter_bucket_rows(batch, command, bucket, gpu_offset, width)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_expert_payload :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, expert: int,
) -> (payload: [3][]u8, ok: bool) {
	block := &executor.weights.blocks[layer]
	if executor.fitq_vk != nil {
		pair := block.fitq_experts[expert]
		return {pair.gate_up.streams, pair.down.streams, nil}, true
	}
	payload = {
		expert_slice(block.ffn_gate_exps, expert),
		expert_slice(block.ffn_up_exps, expert),
		expert_slice(block.ffn_down_exps, expert),
	}
	capacities := [3]u64{executor.gate_capacity, executor.up_capacity, executor.down_capacity}
	for data, index in payload {
		if len(data) == 0 || u64(len(data)) > capacities[index] {
			return payload, false
		}
	}
	return payload, true
}

@(private)
qwen4_vk_hybrid_batch_stage_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, expert: int,
	staging: rawptr,
	base: u64,
	clear_padding := true,
) -> Qwen4_Vk_Hybrid_Error {
	zone := tracy.zone("qwen4.expert_stage", u64(layer))
	payload, ok := qwen4_vk_hybrid_batch_expert_payload(executor, layer, expert)
	if !ok {
		return .Unsupported_Weights
	}
	tracy.zone_bytes(zone, u64(len(payload[0]) + len(payload[1]) + len(payload[2])))
	if fitq := executor.fitq_vk; fitq != nil {
		flat := layer*fitq.pool.expert_count + expert
		pair := executor.weights.blocks[layer].fitq_experts[expert]
		target := ([^]u8)(staging)[base:][:fitq.pool.records[flat].total]
		qwen4_vk_fitq_pack_expert(target, pair.gate_up, pair.down, &fitq.pool.meta[flat])
		trace_host_copy_bytes(u64(len(target)))
		return .None
	}
	offsets := [3]u64{0, executor.up_offset, executor.down_offset}
	capacities := [3]u64{executor.gate_capacity, executor.up_capacity, executor.down_capacity}
	block := &executor.weights.blocks[layer]
	expert_views := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	for data, index in payload {
		start := uintptr(staging)+uintptr(base+offsets[index])
		used := len(data)
		if expert_views[index].dtype == .Q8_0 {
			// Offload staging holds the 36-byte GPU layout for Q8_0 experts.
			gpu := qwen4_vk_hybrid_gpu_expert_slice_bytes(expert_views[index])
			if gpu == 0 || u64(gpu) > capacities[index] ||
			   !quant.repack_q8_0_for_gpu_into(slice.from_ptr((^u8)(rawptr(start)), gpu), data) {
				return .Unsupported_Weights
			}
			used = gpu
		} else {
			mem.copy(rawptr(start), raw_data(data), len(data))
		}
		if clear_padding {
			mem.set(rawptr(start+uintptr(used)), 0, int(capacities[index])-used)
		}
	}
	trace_host_copy_bytes(u64(len(payload[0]) + len(payload[1]) + len(payload[2])))
	return .None
}

// qwen4_vk_hybrid_batch_stage_bytes is the size that qwen4_vk_hybrid_batch_stage_expert
// writes: a complete slab, or the record of one FITQ expert, which is smaller.
@(private)
qwen4_vk_hybrid_batch_stage_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer, expert: int) -> u64 {
	if fitq := executor.fitq_vk; fitq != nil {
		return fitq.pool.records[layer*fitq.pool.expert_count+expert].total
	}
	return executor.slab_stride
}

@(private)
Qwen4_Vk_Hybrid_Stage_Task :: struct {
	layer:         int,
	expert:        int,
	mapped:        rawptr,
	base:          u64,
	promoted:      bool,
	clear_padding: bool,
}

@(private)
Qwen4_Vk_Hybrid_Stage_Job :: struct {
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tasks:    []Qwen4_Vk_Hybrid_Stage_Task,
	err:      i32,
}

@(private)
qwen4_vk_hybrid_stage_job_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Vk_Hybrid_Stage_Job)(user_data)
	for index in start ..< end {
		task := job.tasks[index]
		err: Qwen4_Vk_Hybrid_Error
		if task.promoted {
			err = qwen4_vk_hybrid_stage_expert(job.executor, task.layer, task.expert, task.mapped)
		} else {
			err = qwen4_vk_hybrid_batch_stage_expert(
				job.executor, task.layer, task.expert, task.mapped, task.base, task.clear_padding,
			)
		}
		if err != .None {
			_, _ = sync.atomic_compare_exchange_strong_explicit(&job.err, 0, i32(err), .Release, .Relaxed)
		}
	}
}

@(private)
qwen4_vk_hybrid_batch_run_stage_tasks :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tasks: []Qwen4_Vk_Hybrid_Stage_Task,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	if len(tasks) == 0 {
		return .None
	}
	parallel := len(tasks) >= 2 && pool != nil && pool.num_threads > 1
	if parallel {
		// Kick off kernel readahead across all experts before parallel copy/repack.
		for task in tasks {
			payload, _ := qwen4_vk_hybrid_batch_expert_payload(executor, task.layer, task.expert)
			for data in payload {
				qwen4_vk_hybrid_prefetch(data)
			}
		}
	}
	job := Qwen4_Vk_Hybrid_Stage_Job{executor = executor, tasks = tasks}
	if parallel {
		tensor.parallel_for(pool, len(tasks), rawptr(&job), qwen4_vk_hybrid_stage_job_body)
	} else {
		qwen4_vk_hybrid_stage_job_body(0, len(tasks), 0, rawptr(&job))
	}
	if job.err != 0 {
		return Qwen4_Vk_Hybrid_Error(job.err)
	}
	return .None
}

// qwen4_vk_hybrid_batch_record_offload_bucket records one non-resident bucket
// the split promoted to the offload tier: the host stages the expert into this
// submission's staging slot, the GPU copies the slot into the scratch slab, and
// the shared expert-bucket recording runs the three projections against it.
//
// Buckets run one after another inside the same submission, and every copy is
// separated from the previous bucket's reads by the copy barrier below, so one
// scratch slab serves the whole layer. Each bucket needs its own staging slot:
// a recorded copy reads its source when the submission runs, not when it is
// recorded, so a shared slot would stream the last bucket's weights into every
// one of them.
@(private)
qwen4_vk_hybrid_batch_record_offload_bucket :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, slot: int,
	bucket: Qwen4_Route_Bucket,
	gpu_offset: int,
	prestaged := false,
) -> Qwen4_Vk_Hybrid_Error {
	staging_buf := qwen4_vk_hybrid_batch_offload_staging_buf(batch)
	if bucket.count <= 0 || slot < 0 || slot >= max(batch.offload_slots, 2) ||
	   executor.slab_stride == 0 || staging_buf.mapped == nil || batch.offload_scratch_slots <= 0 {
		return .Invalid_Argument
	}
	base := u64(slot)*executor.slab_stride
	if !prestaged {
		if err := qwen4_vk_hybrid_batch_stage_expert(executor, layer, int(bucket.expert_id), staging_buf.mapped, base); err != .None {
			return err
		}
	}
	// Host writes and the previous bucket's compute reads both precede this
	// bucket's transfer; the transfer write then precedes its GEMMs.
	qwen4_vk_hybrid_cmd_copy_begin(command)
	qwen4_vk_hybrid_batch_host_to_transfer(command)
	vk.copy_scope("copy.expert_upload")
	qwen4_vk_hybrid_cmd_copy_raw(command, staging_buf, base, &batch.offload_scratch, 0, qwen4_vk_hybrid_batch_stage_bytes(executor, layer, int(bucket.expert_id)))
	qwen4_vk_hybrid_cmd_copy_end(command, false)
	return qwen4_vk_hybrid_batch_record_scratch_bucket(executor, batch, command, layer, 0, bucket, gpu_offset)
}

// qwen4_vk_hybrid_batch_record_scratch_bucket runs one bucket with the expert that
// is in `scratch_slot` of the offload scratch slabs.
@(private)
qwen4_vk_hybrid_batch_record_scratch_bucket :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, scratch_slot: int,
	bucket: Qwen4_Route_Bucket,
	gpu_offset: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.fitq_vk != nil {
		entry := Qwen4_Vk_Hybrid_Grouped_Entry{bucket, gpu_offset, 0, u64(scratch_slot)*executor.slab_stride}
		return qwen4_vk_fitq_batch_record_wave(executor, batch, command, layer, {entry}, offloaded = true)
	}
	block := &executor.weights.blocks[layer]
	width := executor.weights.cfg.embedding_length
	ff := executor.weights.cfg.expert_ff_len
	count := int(bucket.count)
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !up_ok || !down_ok {
		return .Unsupported_Weights
	}
	if !qwen4_vk_lora_layer_expert_active(&executor.lora, layer) &&
	   qwen4_vk_hybrid_batch_indexed_usable(executor, batch, gate_kernel, up_kernel, down_kernel, count) {
		return qwen4_vk_hybrid_batch_record_expert_bucket_indexed(
			executor, batch, command, layer, bucket, gpu_offset,
			gate_kernel, up_kernel, down_kernel, batch.offload_indexed[scratch_slot],
		)
	}
	if !qwen4_vk_hybrid_batch_use_batched_mat(batch, gate_kernel, width, count) ||
	   !qwen4_vk_hybrid_batch_use_batched_mat(batch, up_kernel, width, count) ||
	   !qwen4_vk_hybrid_batch_use_batched_mat(batch, down_kernel, ff, count) {
		return .Unsupported_Weights
	}
	qwen4_vk_hybrid_batch_gather_bucket_rows(batch, command, bucket, width)
	sets := Qwen4_Vk_Hybrid_Batch_Expert_Sets {
		gate = batch.offload_gate[scratch_slot],
		up   = batch.offload_up[scratch_slot],
		down = batch.offload_down[scratch_slot],
	}
	return qwen4_vk_hybrid_batch_record_expert_bucket(
		executor, batch, command, layer, bucket, gpu_offset,
		gate_kernel, up_kernel, down_kernel, sets,
	)
}

// qwen4_vk_hybrid_batch_host_to_transfer orders host writes before the
// transfers recorded after it.
@(private)
qwen4_vk_hybrid_batch_host_to_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE, .SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.HOST, .COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
qwen4_vk_hybrid_batch_record_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	experts := cfg.expert_count
	width := cfg.embedding_length
	set := batch.proj_router[layer]
	router_kernel := qwen4_vk_hybrid_router_kernel(executor, layer)
	if tokens == 1 {
		qwen4_vk_hybrid_dispatch_gemv(executor, command, router_kernel, set, experts, width, 0) or_return
	} else {
		qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, router_kernel, set, experts, width, tokens, &batch.router_logits_b) or_return
		qwen4_vk_hybrid_batch_merge_gemms(batch, command)
	}
	qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ffn_Gate_Inp,
		&batch.ffn_mixed_b, 0, width,
		&batch.router_logits_b, 0, experts, tokens,
	) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_dispatch_route(executor, command, batch.router_set, tokens)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_record_shared :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
	verify_bias: bool,
) -> Qwen4_Vk_Hybrid_Error {
	if verify_bias {
		qwen4_vk_hybrid_batch_record_shared_bias(executor, batch, command, layer, tokens) or_return
	}
	if !qwen4_vk_hybrid_batch_dispatch_shared_gate_up(executor, batch, command, layer, tokens) {
		qwen4_vk_hybrid_batch_record_shared_gate_up(executor, batch, command, layer, tokens, false) or_return
		vk.cmd_barrier_compute(command)
		qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.sh_swiglu_set, tokens*executor.weights.cfg.shared_ff_len)
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_record_shared_down(executor, batch, command, layer, tokens) or_return
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_record_shared_bias :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	width := executor.weights.cfg.embedding_length
	if qwen4_vk_hybrid_batch_gemv_m_capable(batch, .F32, width, tokens) {
		return qwen4_vk_hybrid_batch_dispatch_gemv_m(
			executor, batch, command, .F32, batch.shared_bias_batch[layer], 1, width, tokens,
		)
	} else if qwen4_vk_hybrid_batch_shared_bias_on_gpu(batch, width, tokens) {
		pipeline := &batch.gemv_m_pipes[.F32]
		params := Qwen4_Vk_Hybrid_Batch_Gemv_M_Params{
			n = 1,
			k = u32(width),
			m = u32(tokens),
		}
		vk.cmd_bind_pipeline(command, pipeline)
		qwen4_vk_hybrid_bind_set(command, pipeline, batch.shared_bias_batch[layer])
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_matrix(command, .F32, 1, width, tokens)
		vk.cmd_dispatch(command, u32((tokens + 3) / 4))
		return .None
	}
	for token in 0 ..< tokens {
		qwen4_vk_hybrid_dispatch_gemv(
			executor, command, .F32, batch.shared_bias[layer][token], 1, width, token,
		) or_return
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_dispatch_shared_gate_up :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
) -> bool {
	if tokens < 6 || batch.sh_gate_up_set[layer] == 0 {
		return false
	}
	if qwen4_vk_lora_target_active(&executor.lora, layer, .Ffn_Gate_Shexp) ||
	   qwen4_vk_lora_target_active(&executor.lora, layer, .Ffn_Up_Shexp) {
		return false
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	shared_ff := cfg.shared_ff_len
	layer_data := &executor.layers[layer]
	if !layer_data.shared_gpu || layer_data.gate_kernel != layer_data.up_kernel || width%256 != 0 {
		return false
	}
	k := int(layer_data.gate_kernel)
	pipeline: ^vk.Compute_Pipeline
	groups_x: u32
	groups_y: u32
	if tokens <= vk.GEMM_SMALL_MAX_TOKENS {
		pipeline = tokens <= 8 ? &batch.gemm8_gate_up_pipes[k] : &batch.gemm16_gate_up_pipes[k]
		groups_x, groups_y, _ = vk.gemm_small_plan(shared_ff, width, tokens, true)
	} else {
		pipeline = &batch.gemm_gate_up_pipes[k]
		groups_x = u32(qwen4_vk_hybrid_batch_ceil(shared_ff, 64))
		groups_y = u32(qwen4_vk_hybrid_batch_ceil(tokens, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS))
	}
	if pipeline.pipeline == 0 {
		return false
	}
	params := vk.Gemm_Params{
		rows   = u32(shared_ff),
		cols   = u32(width),
		tokens = u32(tokens),
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, batch.sh_gate_up_set[layer])
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	qwen4_trace_matrix(command, layer_data.gate_kernel, shared_ff, width, tokens, 2)
	vk.cmd_dispatch(command, groups_x, groups_y)
	return true
}

@(private)
qwen4_vk_hybrid_batch_shared_bias_on_gpu :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, width, tokens: int) -> bool {
	return batch != nil && batch.gemv_m_pipes[.F32].pipeline != 0 && tokens > 1 && width > 0 && width%4 == 0
}

@(private)
qwen4_vk_hybrid_batch_record_shared_gate_up :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
	verify_bias: bool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	shared_ff := cfg.shared_ff_len
	layer_data := &executor.layers[layer]
	if verify_bias {
		qwen4_vk_hybrid_batch_record_shared_bias(executor, batch, command, layer, tokens) or_return
	}
	qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.gate_kernel,
		batch.proj_sh_gate[layer], layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)],
		&executor.buffers.input, &executor.buffers.expert_gate, &batch.ffn_mixed_b, &batch.sh_gate_b,
		shared_ff, width, tokens, layer, .Ffn_Gate_Shexp,
	) or_return
	return qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.up_kernel,
		batch.proj_sh_up[layer], layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)],
		&executor.buffers.input, &executor.buffers.expert_up, &batch.ffn_mixed_b, &batch.sh_up_b,
		shared_ff, width, tokens, layer, .Ffn_Up_Shexp,
	)
}

@(private)
qwen4_vk_hybrid_batch_record_shared_down :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	return qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.down_kernel,
		batch.proj_sh_down[layer], layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)],
		&executor.buffers.expert_swiglu, &executor.buffers.shared_out, &batch.sh_sw_b, &batch.combine_shared_b,
		cfg.embedding_length, cfg.shared_ff_len, tokens, layer, .Ffn_Down_Shexp,
	)
}

@(private)
qwen4_vk_hybrid_batch_wait_experts :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> (result: Qwen4_Vk_Hybrid_Error) {
	for &slot in batch.expert_submits {
		if err := vk.cmd_wait_reuse(&executor.ctx, &slot); err != .None {
			if result == .None {
				result = qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
	}
	if result != .None && batch.offload_stream.transfer_timeline != 0 &&
	   (batch.offload_stream.submitted > 0 || batch.offload_stream.compute_submitted > 0) {
		_ = qwen4_vk_hybrid_batch_drain_offload_stream(executor, batch)
	}
	return result
}

@(private)
qwen4_vk_hybrid_batch_retire_verify_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> vk.Vk_Error {
	return vk.cmd_wait_reuse(&executor.ctx, &executor.batch.verify_experts)
}

@(private)
qwen4_vk_hybrid_batch_drain_offload_stream :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Error {
	ctx := &executor.ctx
	stream := &batch.offload_stream
	if stream.transfer_timeline == 0 {
		return .None
	}
	if err := vk.transfer_stream_wait_all(ctx, stream); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if stream.compute_timeline != 0 && stream.compute_submitted > 0 {
		if err := vk.wait_timeline_semaphore(ctx, stream.compute_timeline, stream.compute_submitted, "SDMA consumer drain"); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	batch.offload_prefetch.count = 0
	return .None
}

@(private)
qwen4_vk_hybrid_batch_finish_uploads :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	uploaded: bool,
) {
	for slab in batch.promoted_slabs {
		qwen4_vk_hybrid_finish_upload(executor, slab, uploaded)
	}
	clear(&batch.promoted_slabs)
}

@(private)
qwen4_vk_hybrid_batch_wait_pending :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	batch := executor.batch
	qwen4_vk_verify_graph_wait(executor) or_return
	ctx := &executor.ctx
	for slot_index in 0 ..< QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS {
		if err := vk.cmd_wait_reuse(ctx, qwen4_vk_hybrid_batch_dense_slot(batch, slot_index)); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	if err := qwen4_vk_hybrid_batch_retire_verify_experts(executor); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if err := qwen4_vk_hybrid_batch_wait_experts(executor, batch); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_batch_drain_offload_stream(executor, batch); err != .None {
		return err
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_submit_shared :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	slot := &batch.expert_submits[0]
	command, begin_err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if begin_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, begin_err)
	}
	slot.layer = layer
	defer vk.cmd_abandon_reuse(&command)
	vk.cmd_trace_layer(&command, layer)
	qwen4_vk_hybrid_barrier_all(&command)
	shared_bias := qwen4_vk_hybrid_batch_shared_bias_on_gpu(batch, executor.weights.cfg.embedding_length, tokens)
	qwen4_vk_hybrid_batch_record_shared(executor, batch, &command, layer, tokens, shared_bias) or_return
	if err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, slot); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_record_promoted :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, slot: int,
	bucket: Qwen4_Route_Bucket,
	prestaged := false,
) -> Qwen4_Vk_Hybrid_Error {
	base := u64(slot)*executor.slab_stride
	staging_buf := qwen4_vk_hybrid_batch_offload_staging_buf(batch)
	bytes := residency_expert_total(&executor.residency, layer, int(bucket.expert_id))
	if !prestaged {
		staging := mem.ptr_offset((^u8)(staging_buf.mapped), int(base))
		qwen4_vk_hybrid_stage_expert(executor, layer, int(bucket.expert_id), staging) or_return
	}
	slab := &executor.slabs[int(bucket.slab_index)]
	qwen4_vk_hybrid_cmd_copy_begin(command)
	qwen4_vk_hybrid_batch_host_to_transfer(command)
	vk.copy_scope("copy.expert_upload")
	qwen4_vk_hybrid_cmd_copy_raw(command, staging_buf, base, &executor.slab_pool[slab.chunk], slab.offset, bytes)
	qwen4_vk_hybrid_cmd_copy_end(command, false)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_prefill_expert_group_count :: proc(
	buckets: []Qwen4_Route_Bucket,
	staging_limit: int,
	offloaded, low_priority: bool,
) -> int {
	work_limit := QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS
	if low_priority {
		work_limit = QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_TILES_LOW
	}
	limit := min(len(buckets), QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_BUCKETS)
	work, staged := 0, 0
	for bucket, index in buckets[:limit] {
		bucket_work := int(bucket.count)
		if low_priority {
			bucket_work = qwen4_vk_hybrid_batch_ceil(bucket_work, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS)
		}
		work += bucket_work
		staged += int(offloaded || bucket.promoted)
		if index > 0 && (work > work_limit || staged > staging_limit) {
			return index
		}
	}
	return limit
}

@(private)
qwen4_vk_hybrid_batch_wait_and_begin_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	slot: ^vk.Command_Resources,
	layer: int,
) -> (command: vk.Command, err: Qwen4_Vk_Hybrid_Error) {
	if slot.in_flight {
		if wait_err := vk.cmd_wait_reuse(&executor.ctx, slot); wait_err != .None {
			return {}, qwen4_vk_hybrid_vk_failure(executor, wait_err)
		}
	}
	begin_err: vk.Vk_Error
	command, begin_err = vk.cmd_begin_reuse(&executor.ctx, slot)
	if begin_err != .None {
		return {}, qwen4_vk_hybrid_vk_failure(executor, begin_err)
	}
	slot.layer = layer
	vk.cmd_trace_layer(&command, layer)
	return command, .None
}

// This state lasts for one layer. Each projection's expert_slice has a fixed
// byte length in that layer, so a staging slot's padding stays zero when it
// wraps. transfer_stream_acquire_slot retires the previous reader first.
@(private)
QWEN4_VK_HYBRID_PREFILL_PREFETCH_MIN_TOKENS :: 256

@(private)
Qwen4_Vk_Hybrid_Offload_Prefetch :: struct {
	layer:   int,
	count:   int,
	matched: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]bool,
	experts: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]i32,
	values:  [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]u64,
}

@(private)
Qwen4_Vk_Hybrid_Sdma_Seed :: struct {
	submitted:     bool,
	promotion:     u64,
	scratch:       [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]u64,
	prefilled:     [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS]bool,
	padding_ready: [vk.TRANSFER_STREAM_MAX_SLOTS]bool,
}

@(private)
qwen4_vk_hybrid_batch_stream_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	stream: ^vk.Transfer_Stream,
	seed: ^Qwen4_Vk_Hybrid_Sdma_Seed,
	layer, expert: int,
	dst: ^vk.Buffer,
	dst_offset: u64,
	wait_compute: u64 = 0,
	phase: vk.Submission_Phase = .SDMA,
) -> (value: u64, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.expert_stream", u64(layer))
	slot, mapped, acquire_err := vk.transfer_stream_acquire_slot(&executor.ctx, stream)
	if acquire_err != .None {
		return 0, qwen4_vk_hybrid_vk_failure(executor, acquire_err)
	}
	bytes := qwen4_vk_hybrid_batch_stage_bytes(executor, layer, expert)
	if phase == .Promotion && len(executor.residency.pools) > 0 {
		bytes = residency_expert_total(&executor.residency, layer, expert)
		qwen4_vk_hybrid_stage_expert(executor, layer, expert, mapped) or_return
		seed.padding_ready[slot] = false
	} else {
		clear_padding := !seed.padding_ready[slot]
		qwen4_vk_hybrid_batch_stage_expert(executor, layer, expert, mapped, 0, clear_padding) or_return
		seed.padding_ready[slot] = true
	}
	submitted_value, submit_err := vk.transfer_stream_submit(
		&executor.ctx, stream, slot, dst, dst_offset, bytes, wait_compute, phase, layer,
	)
	if submit_err != .None {
		return 0, qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	tracy.plot("qwen4.streamed_bytes", f64(bytes))
	return submitted_value, .None
}

// qwen4_vk_hybrid_batch_prefetch_offload stages and submits up to one SDMA ring
// of non-resident FITQ experts for `layer` into the idle `offload_scratch`
// buffer while the GPU runs `combine(layer-1) + dense(layer)`.
// Caller must have retired all compute readers of `offload_scratch`.
@(private)
qwen4_vk_hybrid_batch_prefetch_offload :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.fitq_vk == nil || !qwen4_vk_hybrid_batch_sdma_active(batch) ||
	   tokens < QWEN4_VK_HYBRID_PREFILL_PREFETCH_MIN_TOKENS || layer < 0 ||
	   layer >= executor.weights.cfg.trunk_block_count {
		return .None
	}
	stream := &batch.offload_stream
	limit := min(batch.offload_scratch_slots, stream.slot_count, len(batch.offload_prefetch.experts))
	if limit <= 0 {
		return .None
	}
	// Clear any unconsumed prefetch state before reusing `offload_scratch`.
	qwen4_vk_hybrid_batch_clear_offload_prefetch(executor, batch) or_return
	prefetch := &batch.offload_prefetch
	prefetch^ = {layer = layer}
	count := qwen4_vk_fitq_pool_non_resident(&executor.fitq_vk.pool, layer, prefetch.experts[:limit])
	if count == 0 {
		prefetch.count = 0
		return .None
	}
	seed: Qwen4_Vk_Hybrid_Sdma_Seed
	tracy.zone("qwen4.expert_prefetch", u64(layer))
	for i in 0 ..< count {
		val := qwen4_vk_hybrid_batch_stream_expert(
			executor, stream, &seed, layer, int(prefetch.experts[i]),
			&batch.offload_scratch, u64(i)*executor.slab_stride,
		) or_return
		prefetch.values[i] = val
		prefetch.count = i + 1
	}
	return .None
}

// qwen4_vk_hybrid_batch_clear_offload_prefetch waits for any in-flight
// prefetched transfers and resets the prefetch state so `offload_scratch` can
// be safely overwritten.
@(private)
qwen4_vk_hybrid_batch_clear_offload_prefetch :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Error {
	prefetch := &batch.offload_prefetch
	if prefetch.count <= 0 {
		return .None
	}
	max_val: u64
	for v in prefetch.values[:prefetch.count] {
		max_val = max(max_val, v)
	}
	prefetch.count = 0
	if max_val > 0 && vk.transfer_stream_active(&batch.offload_stream) {
		if err := vk.wait_timeline_semaphore(&executor.ctx, batch.offload_stream.transfer_timeline, max_val, "SDMA prefetch discard"); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	return .None
}

// qwen4_vk_hybrid_batch_consume_offload_prefetch matches prefetched scratch
// slots against `offload_buckets` of `layer` before `plan_outputs` computes
// `combine_routes`. Hits stay at their matching scratch slot index so
// `seed_sdma` skips both CPU staging and PCIe upload for them.
@(private)
qwen4_vk_hybrid_batch_consume_offload_prefetch :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	offload_buckets: []Qwen4_Route_Bucket,
) -> Qwen4_Vk_Hybrid_Error {
	prefetch := &batch.offload_prefetch
	if prefetch.count <= 0 {
		return .None
	}
	if prefetch.layer != layer {
		return qwen4_vk_hybrid_batch_clear_offload_prefetch(executor, batch)
	}
	stream := &batch.offload_stream
	pref_n := prefetch.count
	match_n := min(pref_n, len(offload_buckets))
	prefetch.matched = {}
	wait_miss: u64
	hits := 0
	for s in 0 ..< match_n {
		want := int(prefetch.experts[s])
		for j in 0 ..< len(offload_buckets) {
			if j < s && prefetch.matched[j] {
				continue
			}
			if int(offload_buckets[j].expert_id) == want {
				if j != s {
					offload_buckets[s], offload_buckets[j] = offload_buckets[j], offload_buckets[s]
				}
				prefetch.matched[s] = true
				hits += 1
				break
			}
		}
		if !prefetch.matched[s] {
			wait_miss = max(wait_miss, prefetch.values[s])
		}
	}
	for s in match_n ..< pref_n {
		wait_miss = max(wait_miss, prefetch.values[s])
	}
	if hits == 0 {
		prefetch.count = 0
	}
	if wait_miss > 0 && vk.transfer_stream_active(stream) {
		if err := vk.wait_timeline_semaphore(&executor.ctx, stream.transfer_timeline, wait_miss, "SDMA prefetch miss"); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	return .None
}

// qwen4_vk_hybrid_batch_take_offload_prefetch moves matched prefetch state
// into `seed` when `submit_prefill_buckets_sdma` starts.
@(private)
qwen4_vk_hybrid_batch_take_offload_prefetch :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	seed: ^Qwen4_Vk_Hybrid_Sdma_Seed,
) {
	prefetch := &batch.offload_prefetch
	if prefetch.count <= 0 || prefetch.layer != layer {
		return
	}
	for s in 0 ..< prefetch.count {
		if prefetch.matched[s] {
			seed.scratch[s] = prefetch.values[s]
			seed.prefilled[s] = true
		}
	}
	prefetch.count = 0
}

@(private)
qwen4_vk_hybrid_batch_seed_sdma :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	seed: ^Qwen4_Vk_Hybrid_Sdma_Seed,
) -> Qwen4_Vk_Hybrid_Error {
	if seed == nil || seed.submitted {
		return .None
	}
	stream := &batch.offload_stream
	for bucket in batch.routes.gpu_buckets {
		if !bucket.promoted {
			continue
		}
		slab := &executor.slabs[int(bucket.slab_index)]
		seed.promotion = qwen4_vk_hybrid_batch_stream_expert(
			executor, stream, seed, layer, int(bucket.expert_id),
			&executor.slab_pool[slab.chunk], slab.offset, phase = .Promotion,
		) or_return
	}
	prefill_n := min(len(batch.routes.offload_buckets), batch.offload_scratch_slots)
	for index in 0 ..< prefill_n {
		if seed.prefilled[index] {
			continue
		}
		bucket := batch.routes.offload_buckets[index]
		seed.scratch[index] = qwen4_vk_hybrid_batch_stream_expert(
			executor, stream, seed, layer, int(bucket.expert_id),
			&batch.offload_scratch, u64(index)*executor.slab_stride,
		) or_return
	}
	seed.submitted = true
	return .None
}

@(private)
qwen4_vk_hybrid_batch_submit_batched_resident :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, resident_entries, tokens: int,
	low_priority: bool,
	slot_index: ^int,
	last_experts: ^vulkan.CommandBuffer,
	sdma_seed: ^Qwen4_Vk_Hybrid_Sdma_Seed = nil,
) -> Qwen4_Vk_Hybrid_Error {
	if resident_entries == 0 {
		return .None
	}
	top_k := executor.weights.cfg.expert_used_count
	route_count := tokens*top_k
	resident_groups := qwen4_vk_hybrid_prepare_batched_experts(
		executor, layer, batch.batched_slabs[:route_count], batch.batched_slots[:route_count], top_k,
	) or_return
	row_limit := min(int(executor.ctx.caps.max_compute_workgroup_count[1]), QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS)
	if low_priority {
		row_limit = min(row_limit, QWEN4_VK_HYBRID_BATCH_IQ_GROUP_ROWS_LOW)
	}
	for group in resident_groups {
		for offset := 0; offset < group.count; offset += row_limit {
			slot := &batch.expert_submits[slot_index^]
			command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
			defer vk.cmd_abandon_reuse(&command)
			qwen4_vk_hybrid_host_to_compute(&command)
			routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
			vk.cmd_barrier_compute_buffers(&command, {routed_in, &executor.buffers.batched_swiglu, &batch.moe_out_b})
			part := [1]Qwen4_Vk_Hybrid_Batched_Group{{group.chunk, group.first+offset, min(row_limit, group.count-offset)}}
			qwen4_vk_hybrid_record_batched_gate_up(executor, &command, layer, tokens, batch.batched_sets, part[:]) or_return
			vk.cmd_barrier_compute_buffers(&command, {&executor.buffers.batched_swiglu})
			if qwen4_hadamard_layer_down(&executor.weights.cfg.hadamard, layer) {
				qwen4_vk_hybrid_batch_hadamard_batched_slots(executor, &command, part[0].first, part[0].count) or_return
				vk.cmd_barrier_compute_buffers(&command, {&executor.buffers.batched_swiglu})
			}
			qwen4_vk_hybrid_record_batched_down(executor, &command, layer, batch.batched_sets, part[:]) or_return
			if submit_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, slot); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			executor.counters.prefill_grouped_rows += u64(part[0].count)
			last_experts^ = slot.buffer
			slot_index^ = 1-slot_index^
			qwen4_vk_hybrid_batch_seed_sdma(executor, batch, layer, sdma_seed) or_return
		}
	}
	return .None
}

// Qwen4_Vk_Hybrid_Grouped_Kernels names the three expert projections' GEMM
// kernels of one layer when all of them have a grouped pipeline.
@(private)
Qwen4_Vk_Hybrid_Grouped_Kernels :: struct {
	gate, up, down: Qwen4_Vk_Hybrid_Gemv,
}

// qwen4_vk_hybrid_batch_grouped_kernels gives the smallest bucket that can run in a
// grouped wave of `layer`, or 0 when no bucket can. Smaller buckets keep the
// per-bucket path, which may pick GEMV-M for them. FITQ has a kernel for each size.
@(private)
qwen4_vk_hybrid_batch_grouped_kernels :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, layer: int,
) -> (kernels: Qwen4_Vk_Hybrid_Grouped_Kernels, min_rows: int) {
	if executor.fitq_vk != nil {
		return {}, 1
	}
	if batch.grouped_disabled || qwen4_vk_lora_layer_expert_active(&executor.lora, layer) ||
	   len(batch.grouped_sets) == 0 || batch.grouped_tiles.mapped == nil ||
	   batch.row_ids_b.mapped == nil {
		return
	}
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	gate, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !up_ok || !down_ok ||
	   !qwen4_vk_hybrid_batch_expert_gemm_capable(batch.grouped_pipes[:], gate, up, down, cfg.embedding_length, cfg.expert_ff_len) {
		return
	}
	return {gate, up, down}, QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX+1
}

// qwen4_vk_hybrid_batch_grouped_eligible reports whether `bucket` runs in a
// grouped wave instead of the per-bucket path. Grouped waves only replace GEMM
// buckets, so the result stays bit-identical to the per-bucket path.
@(private)
qwen4_vk_hybrid_batch_grouped_eligible :: proc(
	bucket: Qwen4_Route_Bucket,
	grouped_min: int,
	promoted, batched_resident: bool,
	resident_gemm_min, wave_cap: int,
) -> bool {
	if grouped_min == 0 || bucket.promoted != promoted || int(bucket.count) < grouped_min || int(bucket.count) > wave_cap {
		return false
	}
	return promoted || !(batched_resident && qwen4_vk_hybrid_batch_group_resident_bucket(bucket, resident_gemm_min))
}

// qwen4_vk_hybrid_batch_grouped_done reports whether Phase 1 already ran
// `bucket` in a grouped wave, so the per-bucket loop must skip it.
@(private)
qwen4_vk_hybrid_batch_grouped_done :: proc(
	bucket: Qwen4_Route_Bucket, grouped_min: int, batched_resident: bool, resident_gemm_min, max_tokens: int, low_priority: bool,
	max_wave_rows := 0,
) -> bool {
	perf_cap := max_wave_rows > 0 ? min(max_tokens, max_wave_rows) : max_tokens
	wave_cap := low_priority ? QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_TILES_LOW*QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS : perf_cap
	return qwen4_vk_hybrid_batch_grouped_eligible(bucket, grouped_min, false, batched_resident, resident_gemm_min, wave_cap)
}

// qwen4_vk_hybrid_batch_grouped_token_tiles splits a bucket of `count` rows into
// tiles of 64 rows and tiles of 16. One or two tiles of 16 are faster for the last
// rows than a tile of 64 that is mostly empty.
@(private)
qwen4_vk_hybrid_batch_grouped_token_tiles :: proc(count: int) -> (wide, small: int) {
	tail := count%QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS
	if tail > 0 && tail <= 2*QWEN4_VK_HYBRID_BATCH_GEMM_SMALL_TOKENS {
		return count/QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS, qwen4_vk_hybrid_batch_ceil(tail, QWEN4_VK_HYBRID_BATCH_GEMM_SMALL_TOKENS)
	}
	return qwen4_vk_hybrid_batch_ceil(count, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS), 0
}

// qwen4_vk_hybrid_batch_grouped_bucket_tiles is the number of tiles one
// bucket of `count` rows adds to the gate, up and down tables.
@(private)
qwen4_vk_hybrid_batch_grouped_bucket_tiles :: proc(count, ff, width: int) -> (gate_up, down: int) {
	wide, small := qwen4_vk_hybrid_batch_grouped_token_tiles(count)
	token_tiles := wide+small
	return token_tiles*qwen4_vk_hybrid_batch_ceil(ff, 128), token_tiles*qwen4_vk_hybrid_batch_ceil(width, 128)
}

// Qwen4_Vk_Hybrid_Grouped_Entry is one bucket of a grouped wave with its
// output slot in the GPU readback region.
@(private)
Qwen4_Vk_Hybrid_Grouped_Entry :: struct {
	bucket:     Qwen4_Route_Bucket,
	gpu_offset: int,
	chunk:      int,
	offset:     u64,
}

// qwen4_vk_hybrid_batch_expert_home is the buffer and the offset of a resident expert.
@(private)
qwen4_vk_hybrid_batch_expert_home :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, bucket: Qwen4_Route_Bucket,
) -> (chunk: int, offset: u64) {
	if fitq := executor.fitq_vk; fitq != nil {
		flat := layer*fitq.pool.expert_count + int(bucket.expert_id) // The split pinned it.
		return int(fitq.pool.expert_chunk[flat]), u64(fitq.pool.expert_start_g[flat])*FITQ_ARENA_GRANULE
	}
	slab := &executor.slabs[int(bucket.slab_index)]
	return slab.chunk, slab.offset
}

// qwen4_vk_hybrid_batch_padded_rows is the number of rows that the kernels compute
// for a bucket of `count` rows.
@(private)
qwen4_vk_hybrid_batch_padded_rows :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, count: int) -> int {
	unit := QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS
	if executor.fitq_vk != nil && count <= vk.FITQ_MULTI_SMALL16_MAX_TOKENS {
		unit = count <= vk.FITQ_MULTI_SMALL_MAX_TOKENS ? vk.FITQ_MULTI_SMALL_MAX_TOKENS :
			count <= vk.FITQ_MULTI_SMALL8_MAX_TOKENS ? vk.FITQ_MULTI_SMALL8_MAX_TOKENS : vk.FITQ_MULTI_SMALL16_MAX_TOKENS
	}
	return qwen4_vk_hybrid_batch_ceil(count, unit)*unit
}

// qwen4_vk_hybrid_batch_record_grouped_wave records a wave of resident
// buckets as grouped GEMMs: gather all their rows into `moe_in_b`, then per
// slab chunk one gate, one up and (after SwiGLU) one down dispatch whose tile
// tables address every bucket's weights and rows. Down writes each bucket's
// rows straight to its `moe_out_b` slot, so no scatter copy is needed.
@(private)
qwen4_vk_hybrid_batch_record_grouped_wave :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	slot_layer: int,
	slot: int,
	wave: []Qwen4_Vk_Hybrid_Grouped_Entry,
	kernels: Qwen4_Vk_Hybrid_Grouped_Kernels,
	offloaded: bool,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.fitq_vk != nil {
		return qwen4_vk_fitq_batch_record_wave(executor, batch, command, slot_layer, wave, offloaded)
	}
	layout := qwen4_layer_slab(executor, slot_layer)
	sets := batch.grouped_sets[:len(executor.slab_pool)]
	if offloaded {
		layout, sets = &executor.scratch_layout, batch.grouped_sets[len(executor.slab_pool):]
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	// Gate and up read each bucket's token rows from `ffn_mixed_b` through the
	// layer's row table (`row_ids_b`, filled in moe_begin); down reads the
	// wave-contiguous SwiGLU rows through the table's identity run. No copies.
	wave_rows := 0
	for entry in wave {
		wave_rows += int(entry.bucket.count)
	}

	// Tile tables, ordered by slab chunk and then by tile size, so each dispatch reads
	// one range: `2*chunk` holds tiles of 64 rows and `2*chunk+1` tiles of 16.
	chunks := len(sets)
	projection_offsets := [3]u64{0, layout.up_offset, layout.down_offset}
	projection_rows := [3]int{ff, ff, width}
	projection_cols := [3]int{width, width, ff}
	projection_kernels := [3]Qwen4_Vk_Hybrid_Gemv{kernels.gate, kernels.up, kernels.down}
	chunk_ranges: [3][]int
	single_chunk: [3][3]int
	starts: [3][dynamic]int
	defer for &list in starts {
		delete(list)
	}
	for projection in 0 ..< 3 {
		base := slice.from_ptr(
			(^u32)(uintptr(batch.grouped_tiles.mapped)+uintptr(qwen4_vk_hybrid_batch_grouped_region(slot, projection))),
			QWEN4_VK_HYBRID_GROUPED_MAX_TILES*8,
		)
		tile := 0
		row_tiles := qwen4_vk_hybrid_batch_ceil(projection_rows[projection], 128)
		if chunks == 1 {
			chunk_ranges[projection] = single_chunk[projection][:]
		} else {
			resize(&starts[projection], 2*chunks+1)
			chunk_ranges[projection] = starts[projection][:]
		}
		small_ok := batch.grouped16_pipes[int(projection_kernels[projection])].pipeline != 0 && projection_cols[projection]%256 == 0
		for part in 0 ..< 2*chunks {
			chunk_ranges[projection][part] = tile
			small := part%2 == 1
			if small && !small_ok {
				continue
			}
			row := 0
			for entry in wave {
				count := int(entry.bucket.count)
				if entry.chunk == part/2 {
					weight_base := u32(entry.offset + projection_offsets[projection])
					out_offset := projection == 2 ? u32(entry.gpu_offset - row) : 0
					// u32 wrapping: row_ids[row_base + token] is the bucket's entry.
					row_base := projection == 2 ? u32(batch.row_ids_identity) : u32(int(entry.bucket.offset)) - u32(row)
					first, end, step := row, row+count, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS
					if wide, small_tiles := qwen4_vk_hybrid_batch_grouped_token_tiles(count); small_ok && small_tiles > 0 {
						split := row+wide*QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS
						if small {
							first, step = split, QWEN4_VK_HYBRID_BATCH_GEMM_SMALL_TOKENS
						} else {
							end = split
						}
					} else if small {
						first = end
					}
					for token := first; token < end; token += step {
						for row_tile in 0 ..< row_tiles {
							if tile >= QWEN4_VK_HYBRID_GROUPED_MAX_TILES {
								return .Invalid_Argument
							}
							words := base[tile*8:][:8]
							words[0] = weight_base
							words[1] = u32(row_tile)
							words[2] = u32(token)
							words[3] = u32(end)
							words[4] = out_offset
							words[5] = row_base
							words[6] = 0
							words[7] = 0
							tile += 1
						}
					}
				}
				row += count
			}
		}
		chunk_ranges[projection][2*chunks] = tile
	}

	dispatch :: proc(
		executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, command: ^vk.Command,
		slot, projection: int, kernel: Qwen4_Vk_Hybrid_Gemv, rows, cols: int, starts: []int,
		sets: [][3][2]vulkan.DescriptorSet, wave: []Qwen4_Vk_Hybrid_Grouped_Entry,
	) {
		for part in 0 ..< len(starts)-1 {
			chunk := part/2
			count := starts[part+1]-starts[part]
			if count == 0 {
				continue
			}
			pipeline := &batch.grouped_pipes[int(kernel)] if part%2 == 0 else &batch.grouped16_pipes[int(kernel)]
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, sets[chunk][projection][slot])
			params := vk.Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(starts[part])}
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			when tracy.ENABLED {
				experts := 0
				for entry in wave {
					experts += int(entry.chunk == chunk)
				}
				qwen4_trace_matrix(command, kernel, rows, cols, 0, experts)
			}
			vk.cmd_dispatch(command, u32(count*2))
		}
	}
	dispatch(executor, batch, command, slot, 0, kernels.gate, ff, width, chunk_ranges[0], sets, wave)
	dispatch(executor, batch, command, slot, 1, kernels.up, ff, width, chunk_ranges[1], sets, wave)
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.moe_swiglu_set, wave_rows*ff)
	vk.cmd_barrier_compute(command)
	if qwen4_hadamard_layer_down(&cfg.hadamard, slot_layer) {
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, command, &batch.moe_sw_b, &batch.moe_sw_b,
			0, 0, wave_rows, ff, batch.hadamard_sw_set,
		) or_return
		vk.cmd_barrier_compute(command)
	}
	dispatch(executor, batch, command, slot, 2, kernels.down, width, ff, chunk_ranges[2], sets, wave)
	executor.counters.prefill_grouped_gemm_rows += u64(wave_rows)
	for entry in wave {
		if entry.bucket.slab_index >= 0 && entry.bucket.count > QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX {
			executor.counters.prefill_slab_iq_gemm_rows += u64(entry.bucket.count)
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_offload_wave :: proc(
	wave: []Qwen4_Vk_Hybrid_Grouped_Entry, buckets: []Qwen4_Route_Bucket,
	first, gpu_offset, scratch_slots, max_tokens, ff, width: int, stride: u64,
	max_tiles := QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	grouped_min := QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX+1,
) -> (count, rows: int) {
	limit := min(len(wave), len(buckets)-first, scratch_slots/2)
	tile_limit := min(max_tiles > 0 ? max_tiles : QWEN4_VK_HYBRID_GROUPED_MAX_TILES, QWEN4_VK_HYBRID_GROUPED_MAX_TILES)
	gate_tiles, down_tiles := 0, 0
	for count < limit {
		bucket := buckets[first+count]
		size := int(bucket.count)
		if size < grouped_min || rows+size > max_tokens {
			break
		}
		gate, down := qwen4_vk_hybrid_batch_grouped_bucket_tiles(size, ff, width)
		if max(gate_tiles+gate, down_tiles+down) > tile_limit {
			break
		}
		wave[count] = {bucket, gpu_offset+rows, 0, u64((first+count)%scratch_slots)*stride}
		gate_tiles += gate
		down_tiles += down
		rows += size
		count += 1
	}
	return
}

@(private)
qwen4_vk_hybrid_batch_submit_grouped_waves :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	gpu_buckets: []Qwen4_Route_Bucket,
	grouped_kernels: Qwen4_Vk_Hybrid_Grouped_Kernels,
	grouped_min, wave_cap: int,
	max_tiles: int,
	promoted, batched_resident: bool,
	resident_gemm_min: int,
	slot_index: ^int,
	last_experts: ^vulkan.CommandBuffer,
	wait_sem: ^vulkan.Semaphore,
	wait_val: ^u64,
	seed: ^Qwen4_Vk_Hybrid_Sdma_Seed = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	max_buckets, max_padded_rows := qwen4_vk_hybrid_batch_grouped_wave_caps(executor.ctx.low_priority)
	wave: [dynamic]Qwen4_Vk_Hybrid_Grouped_Entry
	defer delete(wave)
	gpu_offset := 0
	bucket_index := 0
	for bucket_index <= len(gpu_buckets) {
		flush := bucket_index == len(gpu_buckets)
		rows, padded_rows, gate_tiles, down_tiles := 0, 0, 0, 0
		for entry in wave {
			count := int(entry.bucket.count)
			g, d := qwen4_vk_hybrid_batch_grouped_bucket_tiles(count, ff, width)
			rows += count
			padded_rows += qwen4_vk_hybrid_batch_padded_rows(executor, count)
			gate_tiles += g
			down_tiles += d
		}
		eligible := false
		if !flush {
			bucket := gpu_buckets[bucket_index]
			eligible = qwen4_vk_hybrid_batch_grouped_eligible(bucket, grouped_min, promoted, batched_resident, resident_gemm_min, wave_cap)
			if eligible {
				count := int(bucket.count)
				g, d := qwen4_vk_hybrid_batch_grouped_bucket_tiles(count, ff, width)
				add_padded := qwen4_vk_hybrid_batch_padded_rows(executor, count)
				fits := qwen4_vk_hybrid_batch_grouped_wave_fits(
					len(wave), rows, padded_rows, gate_tiles, down_tiles,
					count, add_padded, g, d,
					max_buckets, wave_cap, max_padded_rows, max_tiles,
				)
				flush = !fits && len(wave) > 0
			}
		}
		if flush && len(wave) > 0 {
			slot := &batch.expert_submits[slot_index^]
			command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
			defer vk.cmd_abandon_reuse(&command)
			if promoted {
				qwen4_vk_hybrid_barrier_all(&command)
			} else {
				qwen4_vk_hybrid_host_to_compute(&command)
				routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
				vk.cmd_barrier_compute_buffers(&command, {
					routed_in, &batch.moe_gate_b, &batch.moe_up_b, &batch.moe_sw_b, &batch.moe_out_b,
					&batch.row_ids_b, &batch.grouped_tiles,
				})
			}
			qwen4_vk_hybrid_batch_record_grouped_wave(executor, batch, &command, layer, slot_index^, wave[:], grouped_kernels, offloaded = false) or_return
			if err := vk.cmd_end_and_submit_reuse_sync(&executor.ctx, &command, slot, wait_sem^, wait_val^); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
			wait_sem^ = 0
			wait_val^ = 0
			last_experts^ = slot.buffer
			slot_index^ = 1-slot_index^
			qwen4_vk_hybrid_batch_seed_sdma(executor, batch, layer, seed) or_return
			clear(&wave)
			continue
		}
		if bucket_index == len(gpu_buckets) {
			break
		}
		bucket := gpu_buckets[bucket_index]
		if eligible {
			chunk, offset := qwen4_vk_hybrid_batch_expert_home(executor, layer, bucket)
			append(&wave, Qwen4_Vk_Hybrid_Grouped_Entry{bucket, gpu_offset, chunk, offset})
		}
		gpu_offset += int(bucket.count)
		bucket_index += 1
	}
	return .None
}

@(private)
Qwen4_Vk_Hybrid_Prestaged_Offload :: struct {
	ring_slots: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS/2]int,
	count:      int,
}

// Pre-stages the upcoming offload refill wave into already-retired host
// staging ring slots while the current compute slot is still busy on the GPU,
// leaving `offload_scratch` untouched until `compute_timeline` is signaled.
@(private)
qwen4_vk_hybrid_batch_prestage_offload_wave :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	stream: ^vk.Transfer_Stream,
	seed: ^Qwen4_Vk_Hybrid_Sdma_Seed,
	layer: int,
	offload_buckets: []Qwen4_Route_Bucket,
	idx, batch_n, scratch_slots: int,
) -> (prestaged: Qwen4_Vk_Hybrid_Prestaged_Offload, err: Qwen4_Vk_Hybrid_Error) {
	if !vk.transfer_stream_active(stream) || stream.slot_count <= 0 || batch_n <= 0 {
		return
	}
	completed: u64
	if res := vulkan.GetSemaphoreCounterValue(executor.ctx.device, stream.transfer_timeline, &completed); res != .SUCCESS {
		// Pre-staging is opportunistic; let `transfer_stream_acquire_slot` handle poll errors.
		return
	}
	limit := min(batch_n, stream.slot_count, len(prestaged.ring_slots))
	for k in 0 ..< limit {
		next_idx := idx + k + scratch_slots
		if next_idx >= len(offload_buckets) {
			break
		}
		ring_slot := (stream.next_slot + k) % stream.slot_count
		needed := stream.slot_values[ring_slot]
		if needed > 0 && completed < needed {
			break
		}
		mapped := mem.ptr_offset((^u8)(stream.staging.mapped), int(u64(ring_slot)*stream.slot_bytes))
		clear_padding := !seed.padding_ready[ring_slot]
		qwen4_vk_hybrid_batch_stage_expert(executor, layer, int(offload_buckets[next_idx].expert_id), mapped, 0, clear_padding) or_return
		seed.padding_ready[ring_slot] = true
		prestaged.ring_slots[prestaged.count] = ring_slot
		prestaged.count += 1
	}
	return prestaged, .None
}

// Resident compute starts before seeding the dedicated transfer
// stream. The first promoted and offloaded consumers wait on their copies.
@(private)
qwen4_vk_hybrid_batch_submit_prefill_buckets_sdma :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, resident_entries, first_slot: int,
	tokens: int,
	batched_resident: bool,
	resident_gemm_min: int,
	last_experts: ^vulkan.CommandBuffer,
) -> Qwen4_Vk_Hybrid_Error {
	stream := &batch.offload_stream
	scratch_slots := batch.offload_scratch_slots
	slot_index := first_slot
	low_priority := executor.ctx.low_priority
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	gpu_buckets := batch.routes.gpu_buckets
	offload_buckets := batch.routes.offload_buckets

	seed: Qwen4_Vk_Hybrid_Sdma_Seed
	qwen4_vk_hybrid_batch_take_offload_prefetch(batch, layer, &seed)

	// Phase 1: Resident non-promoted buckets run while SDMA fills promoted
	// slabs and the initial offload scratch wave. Multi-row buckets run as
	// grouped GEMM waves when the layer's kernels allow it; the rest keep the
	// per-bucket dispatches below.
	work_limit := low_priority ? QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_TILES_LOW : QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS
	grouped_kernels, grouped_min := qwen4_vk_hybrid_batch_grouped_kernels(executor, batch, layer)
	wave_cap, max_tiles := qwen4_vk_hybrid_batch_grouped_limits(batch, low_priority)
	if grouped_min > 0 {
		no_wait_sem: vulkan.Semaphore
		no_wait_val: u64
		qwen4_vk_hybrid_batch_submit_grouped_waves(
			executor, batch, layer, gpu_buckets, grouped_kernels, grouped_min, wave_cap, max_tiles,
			false, batched_resident, resident_gemm_min, &slot_index, last_experts,
			&no_wait_sem, &no_wait_val, &seed,
		) or_return
	}
	per_bucket: {
		gpu_offset := 0
		bucket_index := 0
		for bucket_index < len(gpu_buckets) {
			bucket := gpu_buckets[bucket_index]
			if bucket.promoted || (batched_resident && qwen4_vk_hybrid_batch_group_resident_bucket(bucket, resident_gemm_min)) ||
			   (qwen4_vk_hybrid_batch_grouped_done(bucket, grouped_min, batched_resident, resident_gemm_min, batch.max_tokens, low_priority, wave_cap)) {
				gpu_offset += int(bucket.count)
				bucket_index += 1
				continue
			}
			slot := &batch.expert_submits[slot_index]
			command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
			defer vk.cmd_abandon_reuse(&command)
			routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
			vk.cmd_barrier_compute_buffers(&command, {
				routed_in,
				&batch.moe_in_b,
				&batch.moe_gate_b,
				&batch.moe_up_b,
				&batch.moe_sw_b,
				&batch.moe_out_b,
				&executor.buffers.expert_gate,
				&executor.buffers.expert_up,
				&executor.buffers.expert_swiglu,
				&executor.buffers.expert_outputs,
			})
			work := 0
			recorded := 0
			for bucket_index < len(gpu_buckets) && recorded < QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_BUCKETS {
				cur := gpu_buckets[bucket_index]
				if cur.promoted || (batched_resident && qwen4_vk_hybrid_batch_group_resident_bucket(cur, resident_gemm_min)) ||
				   qwen4_vk_hybrid_batch_grouped_done(cur, grouped_min, batched_resident, resident_gemm_min, batch.max_tokens, low_priority, wave_cap) {
					gpu_offset += int(cur.count)
					bucket_index += 1
					continue
				}
				bucket_work := low_priority ? qwen4_vk_hybrid_batch_ceil(int(cur.count), QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS) : int(cur.count)
				if recorded > 0 && work+bucket_work > work_limit {
					break
				}
				qwen4_vk_hybrid_batch_record_gpu_bucket(executor, batch, &command, layer, cur, gpu_offset) or_return
				work += bucket_work
				recorded += 1
				gpu_offset += int(cur.count)
				bucket_index += 1
			}
			if err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, slot); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
			last_experts^ = slot.buffer
			slot_index = 1-slot_index
			qwen4_vk_hybrid_batch_seed_sdma(executor, batch, layer, &seed) or_return
		}
	}
	if batched_resident {
		qwen4_vk_hybrid_batch_submit_batched_resident(
			executor, batch, layer, resident_entries, tokens, low_priority, &slot_index, last_experts, &seed,
		) or_return
	}
	qwen4_vk_hybrid_batch_seed_sdma(executor, batch, layer, &seed) or_return

	// Phase 2: Promoted buckets wait once on the final promotion copy and run
	// multi-row buckets as grouped GEMM waves before the per-bucket fallback.
	if seed.promotion > 0 {
		wait_sem := stream.transfer_timeline
		wait_val := seed.promotion
		if grouped_min > 0 {
			qwen4_vk_hybrid_batch_submit_grouped_waves(
				executor, batch, layer, gpu_buckets, grouped_kernels, grouped_min, wave_cap, max_tiles,
				true, batched_resident, resident_gemm_min, &slot_index, last_experts,
				&wait_sem, &wait_val,
			) or_return
		}
		gpu_offset := 0
		bucket_index := 0
		for bucket_index < len(gpu_buckets) {
			bucket := gpu_buckets[bucket_index]
			if !bucket.promoted || qwen4_vk_hybrid_batch_grouped_eligible(bucket, grouped_min, true, batched_resident, resident_gemm_min, wave_cap) {
				gpu_offset += int(bucket.count)
				bucket_index += 1
				continue
			}
			slot := &batch.expert_submits[slot_index]
			command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
			defer vk.cmd_abandon_reuse(&command)
			qwen4_vk_hybrid_barrier_all(&command)
			work := 0
			recorded := 0
			for bucket_index < len(gpu_buckets) && recorded < QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_BUCKETS {
				cur := gpu_buckets[bucket_index]
				if !cur.promoted || qwen4_vk_hybrid_batch_grouped_eligible(cur, grouped_min, true, batched_resident, resident_gemm_min, wave_cap) {
					gpu_offset += int(cur.count)
					bucket_index += 1
					continue
				}
				bucket_work := low_priority ? qwen4_vk_hybrid_batch_ceil(int(cur.count), QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS) : int(cur.count)
				if recorded > 0 && work+bucket_work > work_limit {
					break
				}
				qwen4_vk_hybrid_batch_record_gpu_bucket(executor, batch, &command, layer, cur, gpu_offset) or_return
				work += bucket_work
				recorded += 1
				gpu_offset += int(cur.count)
				bucket_index += 1
			}
			if err := vk.cmd_end_and_submit_reuse_sync(&executor.ctx, &command, slot, wait_sem, wait_val); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
			wait_sem = 0
			wait_val = 0
			last_experts^ = slot.buffer
			slot_index = 1-slot_index
		}
	}

	// Phase 3: Offload buckets stream through `offload_scratch` slots in
	// double-buffered groups, signaling `compute_timeline` so SDMA refills
	// each consumed scratch slot immediately.
	if len(offload_buckets) == 0 {
		return .None
	}
	group_sz := scratch_slots >= 4 ? 2 : 1
	group_offloads := grouped_min > 0 && (executor.fitq_vk != nil || len(batch.grouped_sets) > len(executor.slab_pool))
	gpu_offset := resident_entries
	for idx := 0; idx < len(offload_buckets); {
		wave: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS/2]Qwen4_Vk_Hybrid_Grouped_Entry
		wave_count, wave_rows := 0, 0
		if group_offloads {
			wave_count, wave_rows = qwen4_vk_hybrid_batch_offload_wave(
				wave[:], offload_buckets, idx, gpu_offset, scratch_slots,
				low_priority ? min(wave_cap, QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS) : wave_cap, cfg.expert_ff_len, width, executor.slab_stride, max_tiles, grouped_min,
			)
		}
		max_n := min(group_sz, len(offload_buckets)-idx)
		batch_n := wave_count
		work := 0
		for wave_count == 0 && batch_n < max_n {
			cur := offload_buckets[idx+batch_n]
			bucket_work := low_priority ? qwen4_vk_hybrid_batch_ceil(int(cur.count), QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS) : int(cur.count)
			if batch_n > 0 && work+bucket_work > work_limit {
				break
			}
			work += bucket_work
			batch_n += 1
		}
		wait_transfer: u64
		for k in 0 ..< batch_n {
			s := (idx+k)%scratch_slots
			wait_transfer = max(wait_transfer, seed.scratch[s])
		}
		needs_signal := (idx+scratch_slots) < len(offload_buckets)
		slot := &batch.expert_submits[slot_index]
		prestaged: Qwen4_Vk_Hybrid_Prestaged_Offload
		if needs_signal && slot.in_flight && vulkan.GetFenceStatus(executor.ctx.device, slot.fence) == .NOT_READY {
			prestaged = qwen4_vk_hybrid_batch_prestage_offload_wave(
				executor, stream, &seed, layer, offload_buckets, idx, batch_n, scratch_slots,
			) or_return
		}
		command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
		defer vk.cmd_abandon_reuse(&command)
		qwen4_vk_hybrid_barrier_all(&command)
		if wave_count > 0 {
			qwen4_vk_hybrid_batch_record_grouped_wave(
				executor, batch, &command, layer, slot_index, wave[:wave_count], grouped_kernels, offloaded = true,
			) or_return
			gpu_offset += wave_rows
		}
		individual_count := wave_count > 0 ? 0 : batch_n
		for k in 0 ..< individual_count {
			bucket := offload_buckets[idx+k]
			qwen4_vk_hybrid_batch_record_scratch_bucket(executor, batch, &command, layer, (idx+k)%scratch_slots, bucket, gpu_offset) or_return
			gpu_offset += int(bucket.count)
		}
		sig_val := needs_signal ? (stream.compute_submitted + 1) : 0
		sig_sem := needs_signal ? stream.compute_timeline : 0
		wait_sem := wait_transfer > 0 ? stream.transfer_timeline : 0
		if err := vk.cmd_end_and_submit_reuse_sync(&executor.ctx, &command, slot, wait_sem, wait_transfer, sig_sem, sig_val); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if needs_signal {
			stream.compute_submitted = sig_val
		}
		last_experts^ = slot.buffer
		slot_index = 1-slot_index
		if needs_signal {
			for k in 0 ..< batch_n {
				next_idx := idx+k+scratch_slots
				if next_idx >= len(offload_buckets) {
					break
				}
				s := next_idx%scratch_slots
				if k < prestaged.count {
					ring_slot, _, acq_err := vk.transfer_stream_acquire_slot(&executor.ctx, stream)
					if acq_err != .None {
						return qwen4_vk_hybrid_vk_failure(executor, acq_err)
					}
					if ring_slot != prestaged.ring_slots[k] {
						clear_padding := !seed.padding_ready[ring_slot]
						mapped := mem.ptr_offset((^u8)(stream.staging.mapped), int(u64(ring_slot)*stream.slot_bytes))
						qwen4_vk_hybrid_batch_stage_expert(executor, layer, int(offload_buckets[next_idx].expert_id), mapped, 0, clear_padding) or_return
						seed.padding_ready[ring_slot] = true
					}
					submitted_value, submit_err := vk.transfer_stream_submit(
						&executor.ctx, stream, ring_slot, &batch.offload_scratch,
						u64(s)*executor.slab_stride,
						qwen4_vk_hybrid_batch_stage_bytes(executor, layer, int(offload_buckets[next_idx].expert_id)), sig_val, .SDMA, layer,
					)
					if submit_err != .None {
						return qwen4_vk_hybrid_vk_failure(executor, submit_err)
					}
					seed.scratch[s] = submitted_value
				} else {
					seed.scratch[s] = qwen4_vk_hybrid_batch_stream_expert(
						executor, stream, &seed, layer, int(offload_buckets[next_idx].expert_id),
						&batch.offload_scratch, u64(s)*executor.slab_stride, sig_val,
					) or_return
				}
			}
		}
		idx += batch_n
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_submit_prefill_buckets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, resident_entries, first_slot: int,
	tokens: int,
	batched_resident: bool,
	resident_gemm_min: int,
	last_experts: ^vulkan.CommandBuffer,
	stage_pool: ^tensor.Thread_Pool = nil,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	if qwen4_vk_hybrid_batch_sdma_active(batch) {
		return qwen4_vk_hybrid_batch_submit_prefill_buckets_sdma(
			executor, batch, layer, resident_entries, first_slot, tokens,
			batched_resident, resident_gemm_min, last_experts,
		)
	}
	slot_index := first_slot
	staging_per_slot := min(max(batch.offload_slots/2, 1), QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_STAGING)
	low_priority := executor.ctx.low_priority
	// Offloads have the largest transfer cost. Their output is still stored
	// after the resident outputs, independent of which group executes first.
	groups := [2][]Qwen4_Route_Bucket{batch.routes.offload_buckets, batch.routes.gpu_buckets}
	for buckets, tier in groups {
		offloaded := tier == 0
		gpu_offset := offloaded ? resident_entries : 0
		bucket_index := 0
		for bucket_index < len(buckets) {
			if batched_resident && !offloaded &&
			   qwen4_vk_hybrid_batch_group_resident_bucket(buckets[bucket_index], resident_gemm_min) {
				gpu_offset += int(buckets[bucket_index].count)
				bucket_index += 1
				continue
			}
			group_count := qwen4_vk_hybrid_batch_prefill_expert_group_count(
				buckets[bucket_index:], staging_per_slot, offloaded, low_priority,
			)
			slot := &batch.expert_submits[slot_index]
			command := qwen4_vk_hybrid_batch_wait_and_begin_expert(executor, slot, layer) or_return
			defer vk.cmd_abandon_reuse(&command)
			qwen4_vk_hybrid_barrier_all(&command)
			stage_tasks: [QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_STAGING]Qwen4_Vk_Hybrid_Stage_Task
			task_count := 0
			staging_buf := qwen4_vk_hybrid_batch_offload_staging_buf(batch)
			for bucket in buckets[bucket_index:][:group_count] {
				if batched_resident && !offloaded &&
				   qwen4_vk_hybrid_batch_group_resident_bucket(bucket, resident_gemm_min) {
					continue
				}
				if offloaded || bucket.promoted {
					staging_slot := slot_index*staging_per_slot+task_count
					base := u64(staging_slot)*executor.slab_stride
					stage_tasks[task_count] = {
						layer         = layer,
						expert        = int(bucket.expert_id),
						mapped        = mem.ptr_offset((^u8)(staging_buf.mapped), int(base)) if bucket.promoted else staging_buf.mapped,
						base          = 0 if bucket.promoted else base,
						promoted      = bucket.promoted,
						clear_padding = true,
					}
					task_count += 1
				}
			}
			if task_count > 0 {
				qwen4_vk_hybrid_batch_run_stage_tasks(executor, stage_tasks[:task_count], stage_pool) or_return
			}
			staged := 0
			for bucket in buckets[bucket_index:][:group_count] {
				if batched_resident && !offloaded &&
				   qwen4_vk_hybrid_batch_group_resident_bucket(bucket, resident_gemm_min) {
					gpu_offset += int(bucket.count)
					continue
				}
				staging_slot := slot_index*staging_per_slot+staged
				if offloaded {
					qwen4_vk_hybrid_batch_record_offload_bucket(executor, batch, &command, layer, staging_slot, bucket, gpu_offset, prestaged = true) or_return
				} else {
					if bucket.promoted {
						qwen4_vk_hybrid_batch_record_promoted(executor, batch, &command, layer, staging_slot, bucket, prestaged = true) or_return
					}
					qwen4_vk_hybrid_batch_record_gpu_bucket(executor, batch, &command, layer, bucket, gpu_offset) or_return
				}
				staged += int(offloaded || bucket.promoted)
				gpu_offset += int(bucket.count)
			}
			if err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, slot); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
			last_experts^ = slot.buffer
			slot_index = 1-slot_index
			bucket_index += group_count
		}
	}
	if !batched_resident {
		return .None
	}
	return qwen4_vk_hybrid_batch_submit_batched_resident(
		executor, batch, layer, resident_entries, tokens, low_priority, &slot_index, last_experts,
	)
}

@(private)
Qwen4_Vk_Hybrid_Batch_Cpu_Job :: struct {
	executor:      ^Qwen4_Vk_Hybrid_Executor,
	batch:         ^Qwen4_Vk_Hybrid_Batch,
	layer:         int,
	x:             []f32,
	pool:          ^tensor.Thread_Pool,
	route_partials: []f32,
	sparse_routes: bool,
	ok:            bool,
	start:         time.Tick,
	end:           time.Tick,
}

@(private)
qwen4_vk_hybrid_batch_cpu_job :: proc(job: ^Qwen4_Vk_Hybrid_Batch_Cpu_Job) {
	tracy.zone("qwen4.cpu_experts", u64(job.layer))
	executor := job.executor
	batch := job.batch
	job.start = time.tick_now()
	out := batch.cpu_partial[:len(job.x)]
	for &value in out {
		value = 0
	}
	if executor.fitq_vk != nil {
		cfg := &executor.weights.cfg
		width := cfg.embedding_length
		block := &executor.weights.blocks[job.layer]
		tmp := make([]f32, width, context.temp_allocator)
		// Group all missed experts per token into one call so e049d98e splits
		// tiles across all CPU threads instead of waking the pool per expert.
		top_k := cfg.expert_used_count
		counts := make([]int, len(job.x)/width, context.temp_allocator)
		refs := make([]Qwen4_Moe_Cpu_Expert_Ref, len(counts)*top_k, context.temp_allocator)
		n_tok := len(counts)
		for bucket in batch.routes.cpu_buckets {
			for entry in batch.routes.entries[int(bucket.offset):][:int(bucket.count)] {
				tok := int(entry.token_idx)
				if tok < 0 || tok >= n_tok || counts[tok] >= top_k {
					continue
				}
				refs[tok*top_k + counts[tok]] = {expert_id = int(bucket.expert_id), weight = entry.weight}
				counts[tok] += 1
			}
		}
		for tok in 0 ..< n_tok {
			if counts[tok] == 0 {
				continue
			}
			qwen4_moe_cpu_run_decode_fitq(
				tmp, executor.weights, executor.trunk_bind.state, block,
				job.x[tok*width:][:width], refs[tok*top_k:][:counts[tok]], job.pool,
			)
			dst := out[tok*width:][:width]
			for i in 0 ..< width {
				dst[i] += tmp[i]
			}
		}
		job.ok = true
		job.end = time.tick_now()
		return
	}
	job.ok = qwen4_moe_cpu_run_buckets(
		&batch.moe_cpu, &executor.weights.blocks[job.layer], job.layer, &batch.routes, job.x, out, job.pool,
		job.route_partials, sparse_routes = job.sparse_routes,
		lora = &executor.lora.host_adapter if qwen4_vk_lora_layer_expert_active(&executor.lora, job.layer) else nil,
		hadamard = &executor.weights.cfg.hadamard,
	)
	job.end = time.tick_now()
}

@(private)
Qwen4_Vk_Hybrid_Batch_Cpu_Worker :: struct {
	mu:      sync.Mutex,
	cv_work: sync.Cond,
	cv_done: sync.Cond,
	worker:  ^thread.Thread,
	job:     ^Qwen4_Vk_Hybrid_Batch_Cpu_Job,
	pending: bool,
	stop:    bool,
}

@(private)
qwen4_vk_hybrid_batch_cpu_worker_run :: proc(state: ^Qwen4_Vk_Hybrid_Batch_Cpu_Worker) {
	tracy.thread_name("qwen4 experts")
	sync.mutex_lock(&state.mu)
	defer sync.mutex_unlock(&state.mu)
	for {
		for !state.pending && !state.stop {
			sync.cond_wait(&state.cv_work, &state.mu)
		}
		if !state.pending {
			return
		}
		job := state.job
		sync.mutex_unlock(&state.mu)
		qwen4_vk_hybrid_batch_cpu_job(job)
		sync.mutex_lock(&state.mu)
		state.job = nil
		state.pending = false
		sync.cond_signal(&state.cv_done)
	}
}

@(private)
qwen4_vk_hybrid_batch_cpu_worker_start :: proc(batch: ^Qwen4_Vk_Hybrid_Batch) -> bool {
	state := &batch.cpu_worker
	if state.worker == nil {
		context.allocator = batch.allocator
		state.worker = thread.create_and_start_with_poly_data(state, qwen4_vk_hybrid_batch_cpu_worker_run)
	}
	return state.worker != nil
}

@(private)
qwen4_vk_hybrid_batch_cpu_worker_submit :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, job: ^Qwen4_Vk_Hybrid_Batch_Cpu_Job) {
	state := &batch.cpu_worker
	sync.mutex_lock(&state.mu)
	defer sync.mutex_unlock(&state.mu)
	assert(!state.pending && !state.stop)
	state.job = job
	state.pending = true
	sync.cond_signal(&state.cv_work)
}

@(private)
qwen4_vk_hybrid_batch_cpu_worker_wait :: proc(batch: ^Qwen4_Vk_Hybrid_Batch) {
	tracy.zone("qwen4.cpu_experts_wait")
	state := &batch.cpu_worker
	sync.mutex_lock(&state.mu)
	defer sync.mutex_unlock(&state.mu)
	for state.pending {
		sync.cond_wait(&state.cv_done, &state.mu)
	}
}

@(private)
qwen4_vk_hybrid_batch_cpu_worker_destroy :: proc(batch: ^Qwen4_Vk_Hybrid_Batch) {
	state := &batch.cpu_worker
	if state.worker == nil {
		return
	}
	sync.mutex_lock(&state.mu)
	state.stop = true
	sync.cond_signal(&state.cv_work)
	sync.mutex_unlock(&state.mu)
	thread.destroy(state.worker)
	state^ = {}
}

@(private)
qwen4_vk_hybrid_batch_plan_outputs :: proc(
	routes: ^Qwen4_Batch_Routes,
	top_k: int,
	combine_routes: []Qwen4_Vk_Hybrid_Batch_Combine_Route,
	batched_slabs, batched_slots: []int,
	resident_gemm_min := 0,
) -> (resident_entries: int) {
	for &route in combine_routes {
		route = {weight = 0, output_index = max(u32)}
	}
	for &slab in batched_slabs {
		slab = -1
	}
	gpu_index := 0
	for buckets, tier in ([2][]Qwen4_Route_Bucket{routes.gpu_buckets, routes.offload_buckets}) {
		batch_tier := tier == 0 && len(batched_slabs) > 0
		for bucket in buckets {
			grouped := batch_tier && qwen4_vk_hybrid_batch_group_resident_bucket(bucket, resident_gemm_min)
			for entry_index in 0 ..< int(bucket.count) {
				entry := routes.entries[int(bucket.offset)+entry_index]
				index := int(entry.token_idx)*top_k+int(entry.slot)
				output := gpu_index+entry_index
				combine_routes[index] = {weight = entry.weight, output_index = u32(output)}
				if grouped {
					batched_slabs[index] = int(bucket.slab_index)
					batched_slots[index] = output
				}
			}
			gpu_index += int(bucket.count)
		}
		if tier == 0 {
			resident_entries = gpu_index
		}
	}
	return
}

@(private)
Qwen4_Vk_Hybrid_Batch_Moe :: struct {
	gpu_entries:       int,
	cpu_entries:       int,
	resident_entries:  int,
	batched_resident:  bool,
	resident_gemm_min: int,
	experts_pending:   bool,
	layer:             int,
	last_experts:      vulkan.CommandBuffer,
	expert_start:      time.Tick,
	expert_end:        time.Tick,
	wait_ns:           u64,
	cpu_ns:            u64,
	expert_max_saved:  [2]u64,
	expert_max_valid:  bool,
}

@(private)
qwen4_vk_hybrid_batch_moe_begin :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, tokens: int,
	pool: ^tensor.Thread_Pool,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	moe: ^Qwen4_Vk_Hybrid_Batch_Moe,
	combine: ^Qwen4_Vk_Hybrid_Batch_Combine_Params,
	start_pos := -1,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.route_plan", u64(layer))
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	layer_data := &executor.layers[layer]
	routes := &batch.routes
	router_on_gpu := qwen4_vk_hybrid_batch_router_on_gpu(executor, batch, tokens)
	ffn_copied := false
	if !router_on_gpu {
		mem.copy(raw_data(batch.ffn_host_ram), batch.ffn_read_b.mapped, tokens*width*size_of(f32))
		ffn_copied = true
	}
	ffn_host := batch.ffn_host_ram[:tokens*width]
	if router_on_gpu {
		route_elems := tokens*cfg.expert_used_count
		mem.copy(raw_data(batch.route_ids), batch.router_ids_b.mapped, route_elems*size_of(i32))
		route_u32 := slice.reinterpret([]u32, batch.route_ids[:route_elems])
		if route_err := qwen4_gpu_route_check(route_u32, cfg.expert_count); route_err != .None {
			if route_err == .Non_Finite_Logits {
				stage_name := mode == .Prefill ? "prefill" : "verify_batch"
				ffn_rows := &batch.ffn_read_b if qwen4_vk_hybrid_batch_host_reads_ffn(executor, batch, layer, tokens, mode) else nil
				qwen4_gpu_route_failure(executor, stage_name, layer, start_pos, tokens, route_u32, ffn_rows)
			}
			return route_err
		}
		mem.copy(raw_data(batch.route_weights), batch.router_weights_b.mapped, route_elems*size_of(f32))
	} else {
		qwen4_vk_hybrid_route_host(
			executor, layer, ffn_host, tokens, batch.route_ids, batch.route_weights, batch.route_logits, &batch.scratch, pool,
		) or_return
	}
	fitq_batch_force_routes(batch, layer, start_pos, tokens, cfg.expert_used_count)
	if executor.route_trace != nil {
		qwen4_route_trace(executor.route_trace, layer, tokens, slice.reinterpret([]u32, batch.route_ids[:tokens*cfg.expert_used_count]))
	}
	if !qwen4_batch_routes_build(routes, tokens, batch.route_ids[:tokens*cfg.expert_used_count], batch.route_weights[:tokens*cfg.expert_used_count]) {
		return .Unsupported_Weights
	}
	// The previous layer's expert submissions have all retired, so the row
	// table is free to rewrite.
	if batch.row_ids_b.mapped != nil && len(routes.entries) <= batch.row_ids_identity {
		row_ids := slice.from_ptr((^u32)(batch.row_ids_b.mapped), len(routes.entries))
		for entry, index in routes.entries {
			row_ids[index] = u32(entry.token_idx)
		}
	}
	moe.gpu_entries, moe.cpu_entries = qwen4_vk_hybrid_batch_moe_split(executor, batch, layer, mode == .Prefill) or_return
	if mode == .Prefill {
		qwen4_vk_hybrid_batch_consume_offload_prefetch(executor, batch, layer, routes.offload_buckets) or_return
	}
	shared_bias_gpu := executor.layers[layer].shared_gpu && (mode == .Verify || qwen4_vk_hybrid_batch_shared_bias_on_gpu(batch, width, tokens))
	if !ffn_copied && (moe.cpu_entries > 0 || !shared_bias_gpu) {
		if !qwen4_vk_hybrid_batch_host_reads_ffn(executor, batch, layer, tokens, mode) {
			return .Invalid_Argument // The dense pass did not copy the rows.
		}
		mem.copy(raw_data(batch.ffn_host_ram), batch.ffn_read_b.mapped, tokens*width*size_of(f32))
	}
	route_count := tokens*cfg.expert_used_count
	moe.batched_resident = executor.batched_experts && len(batch.batched_sets) > 0 &&
		(!batch.borrowed || tokens <= qwen4_vk_hybrid_resident_chunk(executor)) &&
		!qwen4_vk_lora_layer_expert_active(&executor.lora, layer) &&
		route_count <= len(batch.batched_slabs) &&
		((mode == .Verify && layer_data.routed_batch != .None) || layer_data.routed_batch == .IQ)
	combine_routes := slice.from_ptr((^Qwen4_Vk_Hybrid_Batch_Combine_Route)(batch.combine_routes_b.mapped), route_count)
	batched_slabs, batched_slots: []int
	if moe.batched_resident {
		batched_slabs = batch.batched_slabs[:route_count]
		batched_slots = batch.batched_slots[:route_count]
		if mode == .Prefill {
			moe.resident_gemm_min = qwen4_vk_hybrid_batch_resident_gemm_min(executor, batch, layer)
		}
	}
	moe.resident_entries = qwen4_vk_hybrid_batch_plan_outputs(
		routes, cfg.expert_used_count, combine_routes, batched_slabs, batched_slots, moe.resident_gemm_min,
	)
	combine^ = {
		width = u32(width),
		tokens = u32(tokens),
		top_k = u32(cfg.expert_used_count),
		has_cpu_partial = moe.cpu_entries > 0 ? 1 : 0,
	}
	if mode == .Verify && (layer_data.shared_gpu || moe.gpu_entries > 0) {
		slot := &batch.verify_experts
		command, command_err := vk.cmd_begin_reuse(&executor.ctx, slot)
		if command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
		slot.layer = layer
		defer vk.cmd_abandon_reuse(&command)
		vk.cmd_trace_layer(&command, layer)
		qwen4_vk_hybrid_host_to_compute(&command)
		qwen4_vk_hybrid_barrier_all(&command)
		if layer_data.shared_gpu {
			qwen4_vk_hybrid_batch_record_shared(executor, batch, &command, layer, tokens, true) or_return
		}
		gpu_offset := 0
		if moe.batched_resident && moe.resident_entries > 0 {
			groups := qwen4_vk_hybrid_prepare_batched_experts(executor, layer, batched_slabs, batched_slots, cfg.expert_used_count) or_return
			qwen4_vk_hybrid_record_batched_gate_up(executor, &command, layer, tokens, batch.batched_sets, groups) or_return
			vk.cmd_barrier_compute(&command)
			if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
				qwen4_vk_hybrid_dispatch_hadamard(
					executor, &command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
					0, 0, moe.resident_entries, cfg.expert_ff_len, executor.hadamard_batched_swiglu_set,
				) or_return
				vk.cmd_barrier_compute(&command)
			}
			qwen4_vk_hybrid_record_batched_down(executor, &command, layer, batch.batched_sets, groups) or_return
			gpu_offset = moe.resident_entries
		} else {
			for bucket in routes.gpu_buckets {
				qwen4_vk_hybrid_batch_record_gpu_bucket(executor, batch, &command, layer, bucket, gpu_offset) or_return
				gpu_offset += int(bucket.count)
			}
		}
		for bucket, slot in routes.offload_buckets {
			if record_err := qwen4_vk_hybrid_batch_record_offload_bucket(executor, batch, &command, layer, slot, bucket, gpu_offset); record_err != .None {
				return record_err
			}
			gpu_offset += int(bucket.count)
		}
		if submit_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, slot); submit_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, submit_err)
		}
		moe.last_experts = slot.buffer
	}
	return .None
}

@(private)
qwen4_vk_hybrid_batch_moe_finish :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer, tokens: int,
	work_scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	moe: ^Qwen4_Vk_Hybrid_Batch_Moe,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	block := &executor.weights.blocks[layer]
	routes := &batch.routes
	ffn_host := batch.ffn_host_ram[:tokens*width]
	gpu_entries := moe.gpu_entries
	cpu_entries := moe.cpu_entries
	clear(&batch.promoted_slabs)
	if batch.promoted_slabs.allocator.procedure == nil && batch.allocator.procedure != nil {
		batch.promoted_slabs.allocator = batch.allocator
	}
	for bucket in routes.gpu_buckets {
		if bucket.promoted {
			append(&batch.promoted_slabs, int(bucket.slab_index))
		}
	}
	defer if err != .None {
		_ = qwen4_vk_hybrid_batch_wait_experts(executor, batch)
		_ = vk.cmd_wait_reuse(&executor.ctx, &batch.verify_experts)
		_ = qwen4_vk_hybrid_batch_drain_offload_stream(executor, batch)
		qwen4_vk_hybrid_batch_finish_uploads(executor, batch, false)
	}
	cpu_job := Qwen4_Vk_Hybrid_Batch_Cpu_Job{executor = executor, batch = batch, layer = layer, x = ffn_host, pool = pool}
	cpu_dispatched := false
	defer if cpu_dispatched {
		qwen4_vk_hybrid_batch_cpu_worker_wait(batch)
	}
	if mode == .Prefill && !moe.expert_max_valid {
		for &sample, index in batch.expert_timing {
			moe.expert_max_saved[index] = sample.duration.max_gpu_ns
			sample.duration.max_gpu_ns = 0
		}
		moe.expert_max_valid = true
	}
	expert_start: time.Tick
	if mode == .Prefill {
		expert_start = time.tick_now()
		if gpu_entries > 0 && cpu_entries > 0 && qwen4_vk_hybrid_batch_cpu_worker_start(batch) {
			qwen4_vk_hybrid_batch_cpu_worker_submit(batch, (^Qwen4_Vk_Hybrid_Batch_Cpu_Job)(rawptr(&cpu_job)))
			cpu_dispatched = true
		}
		first_slot := moe.last_experts != nil ? 1 : 0
		stage_pool := cpu_dispatched ? nil : pool
		qwen4_vk_hybrid_batch_submit_prefill_buckets(
			executor, batch, layer, moe.resident_entries, first_slot, tokens, moe.batched_resident,
			moe.resident_gemm_min, &moe.last_experts, stage_pool,
		) or_return
	}
	// CPU tier runs beside the GPU submission.
	if cpu_entries > 0 && mode == .Prefill && !cpu_dispatched {
		qwen4_vk_hybrid_batch_cpu_job(&cpu_job)
	}
	if cpu_entries > 0 && mode == .Verify {
		qwen4_vk_hybrid_batch_cpu_job(&cpu_job)
		if !cpu_job.ok {
			if wait_err := qwen4_vk_hybrid_batch_wait_pending(executor); wait_err != .None {
				return wait_err
			}
			return .Unsupported_Weights
		}
	}
	if !executor.layers[layer].shared_gpu {
		tracy.zone("qwen4.cpu_shared", u64(layer))
		if cpu_dispatched {
			// Ensure cpu_worker finishes before reusing `pool` for the shared expert fallback.
			qwen4_vk_hybrid_batch_cpu_worker_wait(batch)
			cpu_dispatched = false
		}
		shared_out := slice.from_ptr((^f32)(batch.combine_shared_b.mapped), tokens*width)
		for token in 0 ..< tokens {
			row := ffn_host[token*width:][:width]
			cpu.mat_vec(executor.cpu_gate, qwen4_vk_hybrid_mat_weight(block.ffn_gate_shexp), row, work_scratch, pool)
			qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_gate, row, block.ffn_gate_shexp, 1)
			cpu.mat_vec(executor.cpu_up, qwen4_vk_hybrid_mat_weight(block.ffn_up_shexp), row, work_scratch, pool)
			qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_up, row, block.ffn_up_shexp, 1)
			cpu.swiglu(executor.cpu_swiglu, executor.cpu_gate, executor.cpu_up)
			cpu.mat_vec(executor.cpu_down, qwen4_vk_hybrid_mat_weight(block.ffn_down_shexp), executor.cpu_swiglu, work_scratch, pool)
			qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_down, executor.cpu_swiglu, block.ffn_down_shexp, 1)
			copy(shared_out[token*width:][:width], executor.cpu_down[:width])
		}
	}
	shared_bias_gpu := executor.layers[layer].shared_gpu && (mode == .Verify || qwen4_vk_hybrid_batch_shared_bias_on_gpu(batch, width, tokens))
	if !shared_bias_gpu {
		shared_gates := slice.from_ptr((^f32)(batch.logits_b.mapped), tokens)
		if block.ffn_gate_inp_shexp.dtype == .F32 {
			gate_vec := slice.reinterpret([]f32, block.ffn_gate_inp_shexp.data)
			for token in 0 ..< tokens {
				row := ffn_host[token*width:][:width]
				dot: f32
				for value, index in gate_vec[:width] {
					dot += value*row[index]
				}
				shared_gates[token] = dot
			}
		} else {
			if cpu_dispatched {
				qwen4_vk_hybrid_batch_cpu_worker_wait(batch)
				cpu_dispatched = false
			}
			for token in 0 ..< tokens {
				row := ffn_host[token*width:][:width]
				cpu.mat_vec(executor.shared_gate_host[:], qwen4_vk_hybrid_mat_weight(block.ffn_gate_inp_shexp), row, work_scratch, pool)
				shared_gates[token] = executor.shared_gate_host[0]
			}
		}
	}
	if cpu_entries > 0 {
		if mode == .Prefill {
			if cpu_dispatched {
				qwen4_vk_hybrid_batch_cpu_worker_wait(batch)
				cpu_dispatched = false
			}
			if !cpu_job.ok {
				return .Unsupported_Weights
			}
		}
		copy(slice.from_ptr((^f32)(batch.ffn_read_b.mapped), tokens*width), batch.cpu_partial[:tokens*width])
	}
	moe.layer = layer
	moe.expert_start = expert_start
	moe.expert_end = expert_start != {} ? time.tick_now() : time.Tick{}
	moe.wait_ns = 0
	moe.cpu_ns = 0
	if cpu_entries > 0 && cpu_job.end != {} && time.tick_diff(cpu_job.start, cpu_job.end) > 0 {
		moe.cpu_ns = u64(time.tick_diff(cpu_job.start, cpu_job.end))
	}
	if mode == .Prefill && (executor.layers[layer].shared_gpu || gpu_entries > 0) {
		// Defer waiting on expert_submits (and finishing promoted uploads)
		// until after dense(layer+1) is recorded and submitted on the same
		// compute queue; record_pending_post emits the GPU-side barrier before
		// combine(layer) reads expert outputs.
		moe.experts_pending = true
	} else {
		qwen4_vk_hybrid_batch_finish_uploads(executor, batch, true)
		if mode == .Prefill && expert_start != {} {
			qwen4_vk_hybrid_batch_record_prefill_moe_stats(executor, batch, moe)
		}
	}
	executor.counters.gpu_experts += u64(gpu_entries)
	executor.counters.cpu_experts += u64(cpu_entries)
	executor.counters.last_gpu_experts = gpu_entries
	executor.counters.last_cpu_experts = cpu_entries
	executor.counters.forwards += 1
	return .None
}

@(private)
Qwen4_Vk_Hybrid_Batch_Mode :: enum u8 {
	Prefill,
	Verify,
}

// Record the previous layer's combine and FFN post-mix before the next trunk
// or head. The combined row stays on the device and needs no separate fence.
@(private)
qwen4_vk_hybrid_batch_record_pending_post :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	params: ^Qwen4_Vk_Hybrid_Batch_Combine_Params,
) {
	vk.cmd_trace_layer(command, layer)
	vk.cmd_trace_phase(command, "moe-combine")
	qwen4_vk_hybrid_host_to_compute(command)
	expert_barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ, .TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &expert_barrier, 0, nil, 0, nil)
	pipeline := &batch.combine_pipe
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, batch.combine_set)
	vk.cmd_push_constants(command, pipeline, params, u32(size_of(params^)))
	vk.cmd_dispatch(command, u32(qwen4_vk_hybrid_batch_ceil(int(params.width), 64)), params.tokens)
	vk.cmd_barrier_compute(command)
	fuse_next := false
	if layer+1 < len(executor.weights.blocks) && !executor.weights.blocks[layer+1].has_ple {
		next_attn := qwen4_vk_hybrid_batch_mixer_for(executor, batch, layer+1, false)
		fuse_next = next_attn.has_inject && qwen4_vk_hybrid_batch_fused_premix_active(executor, batch, next_attn, int(params.tokens))
	}
	if !fuse_next {
		qwen4_vk_hybrid_batch_dispatch_hc_fused(executor, command, batch.hc_post[layer*2+1], 1, int(params.tokens))
		vk.cmd_barrier_compute(command)
	}
}

@(private)
qwen4_vk_hybrid_batch_record_prefill_moe_stats :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	moe: ^Qwen4_Vk_Hybrid_Batch_Moe,
) {
	if moe.expert_start == {} {
		return
	}
	expert_end := moe.expert_end != {} ? moe.expert_end : time.tick_now()
	expert_ns := u64(max(time.duration_nanoseconds(time.tick_diff(moe.expert_start, expert_end)), 0)) + moe.wait_ns
	cpu_ns := moe.cpu_ns
	if batch.prefill_cpu_ns_ewma == 0 {
		batch.prefill_cpu_ns_ewma = cpu_ns
	} else {
		batch.prefill_cpu_ns_ewma = (3*batch.prefill_cpu_ns_ewma+cpu_ns)/4
	}
	if batch.prefill_expert_ns_ewma == 0 {
		batch.prefill_expert_ns_ewma = expert_ns
	} else {
		batch.prefill_expert_ns_ewma = (3*batch.prefill_expert_ns_ewma+expert_ns)/4
	}
	tracy.plot("qwen4.prefill_cpu_rows", f64(moe.cpu_entries))
	tracy.plot("qwen4.prefill_offload_rows", f64(batch.prefill_offload_rows))
	tracy.plot("qwen4.prefill_cpu_ms", f64(cpu_ns)/1e6)
	tracy.plot("qwen4.prefill_expert_ms", f64(expert_ns)/1e6)
}

@(private)
qwen4_vk_hybrid_batch_dense_slot :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, slot_index: int) -> ^vk.Command_Resources {
	if slot_index <= 0 {
		return &batch.submit
	}
	return &batch.split_submits[(slot_index-1)%len(batch.split_submits)]
}

@(private)
qwen4_vk_hybrid_batch_split_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	split: bool,
	trunk_submitted: ^bool,
	dense_slot: ^int,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !split || dense_slot == nil {
		return .None
	}
	submit := qwen4_vk_hybrid_batch_dense_slot(executor.batch, dense_slot^)
	trunk_submitted^ = true
	phase := vk.cmd_traced_phase(command)
	if err := vk.cmd_end_and_submit_reuse(&executor.ctx, command, submit); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	dense_slot^ = (dense_slot^ + 1) % QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS
	next_submit := qwen4_vk_hybrid_batch_dense_slot(executor.batch, dense_slot^)
	next, err := vk.cmd_begin_reuse(&executor.ctx, next_submit)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	next_submit.layer = submit.layer
	command^ = next
	vk.cmd_trace_layer(command, layer)
	vk.cmd_trace_phase(command, phase)
	qwen4_vk_hybrid_barrier_all(command)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_record_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, start_pos, tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	split_dense: bool,
	trunk_submitted: ^bool,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_dense", u64(layer))
	vk.cmd_trace_layer(command, layer)
	block := &executor.weights.blocks[layer]
	// At low priority, on large chunks (>= 1024 tokens), or once
	// observed time exceeds the safety ceiling, split GDN layers proactively
	// so no single submission accumulates the whole layer.
	should_split := split_dense && qwen4_vk_hybrid_batch_should_split_dense(batch, tokens, executor.ctx.low_priority)
	split_outer := should_split
	split_gdn := should_split
	if block.has_ple {
		// The PLE was the longest submission of a chunk, thus it set the chunk size.
		qwen4_vk_hybrid_batch_split_dense(executor, command, split_outer, trunk_submitted, dense_slot, layer) or_return
		vk.cmd_trace_phase(command, "ple")
		qwen4_vk_hybrid_batch_record_ple(executor, batch, command, layer, tokens, snap, split_outer, trunk_submitted, dense_slot) or_return
	}
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_outer, trunk_submitted, dense_slot, layer) or_return
	vk.cmd_trace_phase(command, "hc-mix")
	attn_mixer := qwen4_vk_hybrid_batch_mixer_for(executor, batch, layer, false)
	attn_inject := layer > 0 && !block.has_ple && attn_mixer.has_inject && qwen4_vk_hybrid_batch_fused_premix_active(executor, batch, attn_mixer, tokens)
	qwen4_vk_hybrid_batch_record_premix(executor, batch, command, attn_mixer, tokens, inject = attn_inject) or_return
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_outer, trunk_submitted, dense_slot, layer) or_return
	switch block.kind {
	case .Recurrent:
		vk.cmd_trace_phase(command, "gdn")
		qwen4_vk_hybrid_batch_record_gdn(executor, batch, command, layer, tokens, snap, split_gdn, trunk_submitted, dense_slot) or_return
	case .Full_Attention, .Mtp:
		qwen4_vk_hybrid_batch_record_qsa(executor, batch, command, layer, start_pos, tokens, split_dense, trunk_submitted, dense_slot) or_return
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_outer, trunk_submitted, dense_slot, layer) or_return
	vk.cmd_trace_phase(command, "hc-mix")
	ffn_mixer := qwen4_vk_hybrid_batch_mixer_for(executor, batch, layer, true)
	ffn_inject := ffn_mixer.has_inject && qwen4_vk_hybrid_batch_fused_premix_active(executor, batch, ffn_mixer, tokens)
	if !ffn_inject {
		qwen4_vk_hybrid_batch_dispatch_hc_fused(executor, command, batch.hc_post[layer*2], 1, tokens)
		vk.cmd_barrier_compute(command)
	}
	qwen4_vk_hybrid_batch_record_premix(executor, batch, command, ffn_mixer, tokens, inject = ffn_inject) or_return
	vk.cmd_trace_phase(command, "moe-route")
	if qwen4_vk_hybrid_batch_router_on_gpu(executor, batch, tokens) {
		qwen4_vk_hybrid_batch_record_route(executor, batch, command, layer, tokens) or_return
	}
	if executor.hadamard_enabled {
		cfg := &executor.weights.cfg
		vk.cmd_barrier_compute(command)
		if qwen4_hadamard_layer_gate_up(&cfg.hadamard, layer) {
			qwen4_vk_hybrid_dispatch_hadamard(
				executor, command, &batch.ffn_mixed_b, &batch.moe_mixed_rot_b,
				0, 0, tokens, cfg.embedding_length, batch.hadamard_mixed_set,
			) or_return
		} else {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_rows")
			qwen4_vk_hybrid_cmd_copy_raw(command, &batch.ffn_mixed_b, 0, &batch.moe_mixed_rot_b, 0, u64(tokens*cfg.embedding_length)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
		vk.cmd_barrier_compute(command)
	} else if executor.fitq_vk != nil && !qwen4_vk_fitq_window(executor, tokens) {
		// In a window the FFN pre-mix makes this input.
		qwen4_vk_fitq_batch_record_expert_input(executor, batch, command, layer, tokens) or_return
	}
	return .None
}

// qwen4_vk_hybrid_batch_host_reads_ffn tells if the host can read the FFN rows of a
// layer. In a FITQ prefill the GPU does all of it: the router, the shared expert, and
// each expert, because those that are not resident stream to the scratch slabs.
@(private)
qwen4_vk_hybrid_batch_host_reads_ffn :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, layer, tokens: int, mode: Qwen4_Vk_Hybrid_Batch_Mode,
) -> bool {
	return mode != .Prefill || executor.fitq_vk == nil || executor.prefill_cpu_permille != 0 || !executor.prefill_cpu_fixed ||
		len(batch.routes.offload_storage) < executor.weights.cfg.expert_count ||
		!executor.layers[layer].shared_gpu || !qwen4_vk_hybrid_batch_router_on_gpu(executor, batch, tokens) ||
		!qwen4_vk_hybrid_batch_shared_bias_on_gpu(batch, executor.weights.cfg.embedding_length, tokens)
}

@(private)
qwen4_vk_hybrid_batch_record_ffn_readback :: proc(command: ^vk.Command, batch: ^Qwen4_Vk_Hybrid_Batch, rows, width: int) {
	qwen4_vk_hybrid_cmd_copy_begin(command)
	vk.copy_scope("copy.activation")
	qwen4_vk_hybrid_cmd_copy_raw(command, &batch.ffn_mixed_b, 0, &batch.ffn_read_b, 0, u64(rows*width)*size_of(f32))
}

@(private)
qwen4_vk_hybrid_batch_record_head :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	tokens: int,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	compute_logits, score_rows: bool,
	snap: ^Qwen4_Vk_Hybrid_Snapshot = nil,
	skip_argmax := false,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_tail")
	vk.cmd_trace_layer(command, nil)
	vk.cmd_trace_phase(command, "head")
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	res_read_src_offset, res_read_bytes, _ := qwen4_vk_hybrid_batch_res_read_plan(mode, tokens, cfg.hc_count*width)
	qwen4_vk_hybrid_cmd_copy_begin(command)
	vk.copy_scope("copy.activation")
	qwen4_vk_hybrid_cmd_copy_raw(command, &batch.res_b, res_read_src_offset, &batch.res_read_b, 0, res_read_bytes)
	if snap != nil && snap.conv_sz > 0 && snap.recurrent.size >= snap.recurrent_sz + snap.conv_sz {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(command, &snap.recurrent, snap.recurrent_sz, &snap.conv, 0, snap.conv_sz)
	}
	qwen4_vk_hybrid_cmd_copy_end(command, true)
	// The mixer writes the residual that the copy reads.
	qwen4_vk_hybrid_barrier_all(command)
	head_mixer := qwen4_vk_hybrid_batch_head_mixer(executor, batch)
	qwen4_vk_hybrid_batch_record_premix(executor, batch, command, head_mixer, tokens) or_return
	if executor.fitq_vk != nil {
		all_rows := mode == .Verify || score_rows
		if all_rows || compute_logits {
			qwen4_vk_fitq_batch_record_output(executor, batch, command, tokens, all_rows) or_return
		}
		if mode == .Verify && !skip_argmax {
			vk.cmd_barrier_compute(command)
			pipeline := &batch.argmax_pipe
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.argmax_set)
			params := Qwen4_Vk_Hybrid_Batch_Argmax_Params{
				count  = u32(cfg.vocab_size),
				groups = u32(batch.argmax_groups),
				stride = 1024,
				row    = 0,
			}
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			vk.cmd_dispatch(command, u32(batch.argmax_groups), u32(tokens))
		}
	} else if mode == .Verify || score_rows {
		if score_rows && tokens > QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX &&
		   !qwen4_vk_hybrid_batch_use_batched_mat(batch, executor.output_kernel, width, tokens) {
			return .Unsupported_Weights
		}
		if !qwen4_vk_hybrid_batch_use_batched_mat(batch, executor.output_kernel, width, tokens) ||
		   (mode == .Verify && tokens <= len(batch.output_gemv_b) &&
		    qwen4_vk_hybrid_batch_prefer_per_token(executor.output_kernel, tokens, batch)) {
			for token in 0 ..< tokens {
				qwen4_vk_hybrid_dispatch_gemv(executor, command, executor.output_kernel, batch.output_gemv_b[token], cfg.vocab_size, width, token*cfg.vocab_size) or_return
			}
		} else {
			qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(executor, batch, command, executor.output_kernel, batch.output_gemm, cfg.vocab_size, width, tokens) or_return
		}
		qwen4_vk_hybrid_apply_output_lora(
			executor, command,
			&batch.head_b, 0, width,
			&batch.logits_b, 0, cfg.vocab_size, tokens,
		) or_return
		if mode == .Verify && !skip_argmax {
			vk.cmd_barrier_compute(command)
			pipeline := &batch.argmax_pipe
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.argmax_set)
			// One dispatch for every verify row: workgroup y is the row
			// offset from `row`, and each row writes its own partials slice.
			params := Qwen4_Vk_Hybrid_Batch_Argmax_Params{
				count  = u32(cfg.vocab_size),
				groups = u32(batch.argmax_groups),
				stride = 1024,
				row    = 0,
			}
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			vk.cmd_dispatch(command, u32(batch.argmax_groups), u32(tokens))
		}
	} else if compute_logits {
		qwen4_vk_hybrid_dispatch_gemv(executor, command, executor.output_kernel, batch.output_gemv[tokens-1], cfg.vocab_size, width, 0) or_return
		qwen4_vk_hybrid_apply_output_lora(
			executor, command,
			&batch.head_b, u64(tokens-1)*u64(width)*size_of(f32), width,
			&executor.trunk_buffers.logits_buf, 0, cfg.vocab_size, 1,
		) or_return
	}
	vk.cmd_barrier_host_read(command)
	return .None
}

@(private)
qwen4_batch_ple_rows :: proc(cfg: ^Qwen4_Config, state: ^Qwen4_State, tokens, out: []i32, history: [2]i32) -> [2]i32 {
	roll := history
	heads := 2*cfg.ple.heads_per_ngram
	for token, index in tokens {
		prev := [2]i64{i64(roll[0]), i64(roll[1])}
		rows: [32]u32
		cpu.qwen4_ple_hash_token(
			rows[:heads], i64(token), prev[:], cfg.ple.layer_multipliers,
			state.ple.head_offsets, state.ple.head_vocab_sizes,
			cfg.ple.heads_per_ngram, i64(cfg.ple.eos_token_id), i64(cfg.ple.image_token_id),
		)
		for head in 0 ..< heads {
			out[index*heads+head] = i32(rows[head])
		}
		roll = {roll[1], token}
	}
	return roll
}

// qwen4_vk_hybrid_batch_run_chunk runs one token-parallel chunk (already
// chunk-sized by the caller) through expand, every layer's dense block and
// MoE, the FFN post-mix of the last layer, and the head. In prefill mode it
// computes only the last token's logits into `state.scratch.logits`; in
// verify mode it computes every position's logits into the batch logits
// buffer and runs the GPU argmax per position.
@(private)
qwen4_vk_hybrid_batch_run_chunk :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tokens: []i32,
	start_pos: int,
	compute_logits: bool,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	snap_after_first: ^Qwen4_Vk_Hybrid_Snapshot = nil,
	all_logits: []f32 = nil,
	skip_argmax := false,
	next_tokens: []i32 = nil,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.vk_chunk", u64(start_pos))
	defer qwen4_trace_experts(executor, len(tokens), mode == .Prefill)
	cfg := &weights.cfg
	tokens_count := len(tokens)
	batch := executor.batch
	qwen4_vk_verify_graph_wait(executor) or_return
	batch.mode = mode
	// The snap-after-first split is only live for a verify window of more
	// than one token against a ready snapshot with device buffers.
	snap := snap_after_first
	if snap != nil && (mode != .Verify || tokens_count <= 1 || !snap.ready || snap.state != state ||
	   snap.recurrent.handle == 0 || snap.conv.handle == 0) {
		snap = nil
	}
	if snap != nil {
		qwen4_vk_hybrid_batch_bind_gdn_snapshot(executor, batch, &snap.recurrent) or_return
	}
	work_scratch := scratch
	if work_scratch == nil {
		work_scratch = &batch.scratch
	}
	width := cfg.embedding_length
	hidden := cfg.hc_count*width
	embd := slice.from_ptr((^f32)(batch.embd_b.mapped), tokens_count*width)
	heads := 2*cfg.ple.heads_per_ngram
	if batch.has_ple {
		when tracy.ENABLED {
			if batch.ple_scratch.prefetch.count == 0 {
				io := &batch.ple_scratch.io
				io.elapsed, io.calls, io.bytes = 0, 0, 0
				batch.ple_scratch.prefetch.wait = 0
			}
		}
		history := state.ple.history
		if start_pos == 0 {
			history = {-1, -1}
		}
		batch.ple_hist_roll = qwen4_batch_ple_rows(cfg, state, tokens, batch.ple_rows_flat, history)
		if ODIN_OS == .Linux {
			rows := batch.ple_rows_flat[:tokens_count*heads]
			if !qwen4_ple_prefetch_covers(&state.ple.cache, &batch.ple_scratch, rows) {
				qwen4_ple_batch_prefetch(&state.ple.cache, &batch.ple_scratch, rows, pool)
			}
		}
	}

	{
		tracy.zone("qwen4.embed")
		for token, index in tokens {
			qwen4_embed_token(weights, state, token, start_pos+index, embd[index*width:][:width])
		}
	}
	if batch.has_ple {
		tracy.zone("qwen4.ple")
		ple_out := slice.from_ptr((^f32)(batch.ple_emb_b.mapped), tokens_count*2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length)
		_, _, _, fetch_ok := qwen4_ple_batch_fetch(
			&state.ple.cache, &batch.ple_scratch,
			batch.ple_rows_flat[:tokens_count*heads], ple_out, pool,
		)
		if !fetch_ok {
			return .Unsupported_Weights
		}
		when tracy.ENABLED {
			io := &batch.ple_scratch.io
			if mode == .Prefill {
				tracy.plot("qwen4.ple_read_ms", f64(io.elapsed)/f64(time.Millisecond))
				tracy.plot("qwen4.ple_wait_ms", f64(batch.ple_scratch.prefetch.wait)/f64(time.Millisecond))
				tracy.plot("qwen4.ple_read_calls", f64(io.calls))
				tracy.plot("qwen4.ple_read_bytes", f64(io.bytes))
			}
			io.elapsed, io.calls, io.bytes = 0, 0, 0
			batch.ple_scratch.prefetch.wait = 0
		}

	}
	if mode == .Verify && qwen4_vk_verify_graph_supported(executor, tokens_count) {
		qwen4_vk_verify_graph_run(executor, pool, start_pos, tokens_count, snap, skip_argmax) or_return
	} else {
		qwen4_vk_hybrid_batch_run_layers(executor, work_scratch, pool, start_pos, tokens_count, compute_logits, mode, snap, all_logits != nil, skip_argmax) or_return
	}
	{
	tracy.zone("qwen4.logits_readback")
	if mode != .Verify && compute_logits && all_logits == nil {
		mem.copy(raw_data(state.scratch.logits), executor.trunk_buffers.logits_buf.mapped, cfg.vocab_size*size_of(f32))
	}
	if all_logits != nil {
		logits := slice.from_ptr((^f32)(batch.logits_b.mapped), tokens_count*cfg.vocab_size)
		copy(all_logits[:tokens_count*cfg.vocab_size], logits)
		if compute_logits {
			copy(state.scratch.logits, logits[(tokens_count-1)*cfg.vocab_size:])
		}
	}
	_, _, res_read_rows := qwen4_vk_hybrid_batch_res_read_plan(mode, tokens_count, hidden)
	res_read := slice.from_ptr((^f32)(batch.res_read_b.mapped), res_read_rows*hidden)
	copy(state.res_hc[:hidden], res_read[(res_read_rows-1)*hidden:][:hidden])
	}
	if batch.has_ple && state.ple.has_table {
		state.ple.history = batch.ple_hist_roll
	}
	state.pos = start_pos+tokens_count
	executor.counters.tokens += u64(tokens_count)
	return .None
}

@(private)
qwen4_vk_hybrid_batch_run_layers :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	work_scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	start_pos, tokens_count: int,
	compute_logits: bool,
	mode: Qwen4_Vk_Hybrid_Batch_Mode,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	score_rows: bool,
	skip_argmax := false,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	cfg := &executor.weights.cfg
	batch := executor.batch
	trunk_submitted := false
	defer if err != .None && trunk_submitted {
		executor.trunk_bind.poisoned = true
	}
	// Every prefill splits its dense work into several submissions, including
	// perplexity scoring, so the token-sliced QSA ops always
	// land in their own submissions and no single submission grows with
	// context length.
	split_dense := mode == .Prefill
	for &slot in batch.split_submits {
		slot.phase = .Prefill_Dense
	}
	prefill_experts_pending := false
	defer if err != .None {
		_ = qwen4_vk_hybrid_batch_wait_experts(executor, batch)
		_ = vk.cmd_wait_reuse(&executor.ctx, &batch.verify_experts)
		_ = qwen4_vk_hybrid_batch_drain_offload_stream(executor, batch)
		qwen4_vk_hybrid_batch_finish_uploads(executor, batch, false)
	}
	qsa_seed := executor.ctx.low_priority ? QWEN4_QSA_SLICE_WORK_LOW : QWEN4_QSA_SLICE_WORK_HIGH
	qsa_policy := vk.submit_policy(executor.ctx.low_priority)
	combine: Qwen4_Vk_Hybrid_Batch_Combine_Params
	next_moe: Qwen4_Vk_Hybrid_Batch_Moe
	for layer in 0 ..= cfg.trunk_block_count {
		head := layer == cfg.trunk_block_count
		moe := next_moe
		next_moe = {}
		if layer > 0 {
			qwen4_vk_hybrid_batch_moe_begin(executor, batch, layer-1, tokens_count, pool, mode, &moe, &combine, start_pos) or_return
			if mode == .Prefill {
				qwen4_vk_hybrid_batch_moe_finish(executor, batch, layer-1, tokens_count, work_scratch, pool, mode, &moe) or_return
				prefill_experts_pending = moe.experts_pending
			}
		}
		is_prefill_layer := mode == .Prefill && !head
		is_qsa_prefill := is_prefill_layer && executor.weights.blocks[layer].kind != .Recurrent
		saved_prefill_max: u64
		saved_split_max: [QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS - 1]u64
		if is_prefill_layer {
			saved_prefill_max = batch.prefill_timing.duration.max_gpu_ns
			batch.prefill_timing.duration.max_gpu_ns = 0
			for &sample, index in batch.split_timings {
				saved_split_max[index] = sample.duration.max_gpu_ns
				sample.duration.max_gpu_ns = 0
			}
		}
		dense_slot := 0
		batch.submit.phase = mode == .Prefill ? .Prefill_Dense : .Dense
		command, command_err := vk.cmd_begin_reuse(&executor.ctx, qwen4_vk_hybrid_batch_dense_slot(batch, dense_slot))
		if command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
		batch.submit.layer = head ? nil : Maybe(int)(layer)
		defer vk.cmd_abandon_reuse(&command)
		if head {
			qwen4_vk_hybrid_barrier_all(&command)
		}
		if layer > 0 {
			qwen4_vk_hybrid_batch_record_pending_post(executor, batch, &command, layer-1, &combine)
		} else if !head {
			qwen4_vk_hybrid_host_to_compute(&command)
			vk.cmd_trace_layer(&command, nil)
			vk.cmd_trace_phase(&command, "hc-mix")
			qwen4_vk_hybrid_batch_dispatch_hc_fused(executor, &command, batch.expand_set, 2, tokens_count)
			vk.cmd_barrier_compute(&command)
		}
		if head {
			qwen4_vk_hybrid_batch_record_head(executor, batch, &command, tokens_count, mode, compute_logits, score_rows, snap, skip_argmax) or_return
		} else {
			qwen4_vk_hybrid_batch_record_dense(executor, batch, &command, layer, start_pos, tokens_count, snap, split_dense, &trunk_submitted, &dense_slot) or_return
			if qwen4_vk_hybrid_batch_host_reads_ffn(executor, batch, layer, tokens_count, mode) {
				qwen4_vk_hybrid_batch_record_ffn_readback(&command, batch, tokens_count, cfg.embedding_length)
			}
			vk.cmd_barrier_host_read(&command)
		}
		if mode == .Verify && layer > 0 {
			qwen4_vk_hybrid_batch_moe_finish(executor, batch, layer-1, tokens_count, work_scratch, pool, mode, &moe) or_return
		}
		trunk_submitted = true
		final_submit := qwen4_vk_hybrid_batch_dense_slot(batch, dense_slot)
		if submit_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, final_submit); submit_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, submit_err)
		}
		if !head && prefill_experts_pending {
			// Retire layer-1's expert submissions while the GPU executes
			// combine(layer-1) + dense(layer) back-to-back on the same queue.
			expert_wait_start := time.tick_now()
			qwen4_vk_hybrid_batch_wait_experts(executor, batch) or_return
			qwen4_vk_hybrid_batch_finish_uploads(executor, batch, true)
			if moe.expert_max_valid {
				layer_expert_max: u64
				for &sample, index in batch.expert_timing {
					layer_expert_max = max(layer_expert_max, sample.duration.max_gpu_ns)
					sample.duration.max_gpu_ns = max(moe.expert_max_saved[index], sample.duration.max_gpu_ns)
				}
				qwen4_vk_hybrid_batch_observe_expert_safety(batch, layer_expert_max)
			}
			moe.wait_ns = u64(max(time.duration_nanoseconds(time.tick_diff(expert_wait_start, time.tick_now())), 0))
			qwen4_vk_hybrid_batch_record_prefill_moe_stats(executor, batch, &moe)
			prefill_experts_pending = false
		}
		if mode == .Prefill && !head && executor.layers[layer].shared_gpu {
			for &sample, index in batch.expert_timing {
				next_moe.expert_max_saved[index] = sample.duration.max_gpu_ns
				sample.duration.max_gpu_ns = 0
			}
			next_moe.expert_max_valid = true
			qwen4_vk_hybrid_batch_submit_shared(executor, batch, layer, tokens_count) or_return
			next_moe.last_experts = batch.expert_submits[0].buffer
		}
		if mode == .Prefill && !head {
			qwen4_vk_hybrid_batch_prefetch_offload(executor, batch, layer, tokens_count) or_return
		}
		if wait_err := vk.cmd_wait_reuse(&executor.ctx, final_submit); wait_err != .None {
			if (wait_err == .Submit_Timed_Out || wait_err == .Device_Lost) && batch.verify_experts.in_flight {
				fmt.eprintfln("Vulkan note: verify_experts (layer=%v) was still in flight when %s wait failed",
					batch.verify_experts.layer, vk.submission_phase_label(final_submit.phase))
			}
			return qwen4_vk_hybrid_vk_failure(executor, wait_err)
		}
		for slot_index in 0 ..< QWEN4_VK_HYBRID_BATCH_DENSE_SLOTS {
			if slot_index == dense_slot {
				continue
			}
			other_submit := qwen4_vk_hybrid_batch_dense_slot(batch, slot_index)
			if other_submit.in_flight {
				if wait_err := vk.cmd_wait_reuse(&executor.ctx, other_submit); wait_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, wait_err)
				}
			}
		}
		if is_prefill_layer {
			layer_max_gpu_ns := batch.prefill_timing.duration.max_gpu_ns
			batch.prefill_timing.duration.max_gpu_ns = max(saved_prefill_max, layer_max_gpu_ns)
			for &sample, index in batch.split_timings {
				layer_max_gpu_ns = max(layer_max_gpu_ns, sample.duration.max_gpu_ns)
				sample.duration.max_gpu_ns = max(saved_split_max[index], sample.duration.max_gpu_ns)
			}
			qwen4_vk_hybrid_batch_observe_dense_safety(batch, layer_max_gpu_ns)
			if is_qsa_prefill {
				qwen4_vk_hybrid_qsa_slice_observe(batch, qsa_policy, qsa_seed, layer_max_gpu_ns)
			}
		}
		if head && prefill_experts_pending {
			expert_wait_start := time.tick_now()
			qwen4_vk_hybrid_batch_wait_experts(executor, batch) or_return
			qwen4_vk_hybrid_batch_finish_uploads(executor, batch, true)
			if moe.expert_max_valid {
				layer_expert_max: u64
				for &sample, index in batch.expert_timing {
					layer_expert_max = max(layer_expert_max, sample.duration.max_gpu_ns)
					sample.duration.max_gpu_ns = max(moe.expert_max_saved[index], sample.duration.max_gpu_ns)
				}
				qwen4_vk_hybrid_batch_observe_expert_safety(batch, layer_expert_max)
			}
			moe.wait_ns = u64(max(time.duration_nanoseconds(time.tick_diff(expert_wait_start, time.tick_now())), 0))
			qwen4_vk_hybrid_batch_record_prefill_moe_stats(executor, batch, &moe)
			prefill_experts_pending = false
		}
		if batch.verify_experts.in_flight {
			if wait_err := qwen4_vk_hybrid_batch_retire_verify_experts(executor); wait_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, wait_err)
			}
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_prefill_work :: proc(
	cfg: ^Qwen4_Config,
	visible: int,
	score_rows: bool,
	index_cost: u64 = 1,
) -> u64 {
	pools := u64(qwen4_state_pool_count(cfg, visible))
	width := u64(cfg.embedding_length)
	qkv_width := 2 * u64(cfg.head_count * cfg.ssm_state_size + cfg.ssm_inner_size)
	gdn := u64(cfg.ssm_time_step_rank) * u64(cfg.ssm_state_size) * u64(cfg.ssm_state_size) * 3
	index := pools * (u64(cfg.indexer_head_count * cfg.indexer_key_length) + 32)
	attention := u64(min(visible, cpu.QWEN4_QSA_TOP_K + max(0, qwen4_state_compress_ratio(cfg)-1))) *
		u64(cfg.head_count) * u64(cfg.key_length + cfg.value_length)
	experts := width * u64(cfg.expert_used_count) * u64(cfg.expert_ff_len) * 3
	// Without score rows the QSA selection and attention run as token slices in
	// their own submissions (`qwen4_vk_hybrid_qsa_slice_rows`), so they do not
	// bound the chunk and long prompts keep the full chunk for MoE.
	work := max(width * qkv_width, gdn, experts)
	if score_rows {
		work = max(work, index * index_cost + attention)
	}
	if score_rows {
		work = max(work, width * u64(cfg.vocab_size))
	}
	return work
}

@(private)
qwen4_vk_hybrid_prefill_rows :: proc(
	ctx: ^vk.Compute_Context,
	cfg: ^Qwen4_Config,
	requested, pos: int,
	score_rows: bool,
	budgets: ^[2]vk.Submit_Budget,
) -> int {
	index_cost := score_rows ? u64(1) : u64(4)
	policy := vk.submit_policy(ctx.low_priority)
	if budgets[0].policy != policy {
		// High priority starts at the full chunk: ramping up from small chunks
		// gave the first quarter of a 2K prompt only a few rows per expert.
		// Observed submission times still shrink it when needed.
		seed := ctx.low_priority ? QWEN4_PREFILL_WORK_LOW : QWEN4_PREFILL_WORK_HIGH
		score_seed := vk.prefill_seed_work(ctx.low_priority)
		budgets[0] = vk.submit_budget_init(policy, seed, QWEN4_PREFILL_WORK_HIGH)
		budgets[1] = vk.submit_budget_init(policy, score_seed, vk.PREFILL_WORK_HIGH)
	}
	work := qwen4_vk_hybrid_prefill_work(cfg, pos + requested, score_rows, index_cost)
	return vk.submit_budget_rows(budgets[int(score_rows)], requested, int(ctx.caps.max_compute_workgroup_count[1]), work)
}

// qwen4_vk_hybrid_forward_batch feeds `tokens` through the hybrid executor
// starting at `start_pos`, in prefill chunks of
// `QWEN4_VK_HYBRID_BATCH_MAX_TOKENS`, and returns the last token's logits
// when `compute_logits` is set. When the GPU trunk is enabled the chunk runs
// token-parallel on the device (see the file header); otherwise it falls
// back to the sequential M=1 driver, which is also the exact reference the
// batched path is tested against. When `all_logits` is non-nil, it must hold
// one vocabulary row per input token and receives every position's logits.
qwen4_vk_hybrid_forward_batch :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tokens: []i32,
	start_pos: int,
	compute_logits := true,
	all_logits: []f32 = nil,
	max_chunk_tokens := QWEN4_VK_HYBRID_BATCH_MAX_TOKENS,
	next_tokens: []i32 = nil,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	if weights == nil || state == nil || executor == nil || executor.weights != weights {
		return nil, .Invalid_Argument
	}
	defer if err != .None && executor.batch != nil {
		qwen4_ple_batch_prefetch_drop(&executor.batch.ple_scratch)
	}
	if start_pos < 0 || start_pos+len(tokens) > state.max_seq || max_chunk_tokens <= 0 {
		return nil, .Invalid_Argument
	}
	for token in tokens {
		if int(token) < 0 || int(token) >= weights.cfg.vocab_size {
			return nil, .Invalid_Argument
		}
	}
	if len(tokens) == 0 {
		return nil, .None
	}
	if all_logits != nil && len(all_logits) < len(tokens)*weights.cfg.vocab_size {
		return nil, .Invalid_Argument
	}
	if !executor.trunk_enabled {
		if all_logits != nil {
			previous_phase := executor.residency_phase
			executor.residency_phase = .Prefill
			defer executor.residency_phase = previous_phase
			for token, index in tokens {
				step_logits, step_err := qwen4_vk_hybrid_forward_token(
					weights, state, scratch, pool, executor, token, start_pos+index, true,
				)
				if step_err != .None {
					return nil, step_err
				}
				copy(all_logits[index*weights.cfg.vocab_size:][:weights.cfg.vocab_size], step_logits)
			}
			return all_logits[(len(tokens)-1)*weights.cfg.vocab_size:][:weights.cfg.vocab_size], .None
		}
		return qwen4_vk_hybrid_forward_tokens(weights, state, scratch, pool, executor, tokens, start_pos, compute_logits)
	}
	if start_pos == 0 {
		state.ple.history = {-1, -1}
		if executor.mtp_prefill != nil {
			qwen4_mtp_vk_reset(executor.mtp_prefill)
		}
	}
	if drain_err := qwen4_vk_hybrid_drain_promotions(executor); drain_err != .None {
		return nil, drain_err
	}
	if bind_err := qwen4_vk_hybrid_bind_trunk(executor, state, start_pos == 0); bind_err != .None {
		return nil, bind_err
	}
	if grow_err := qwen4_vk_hybrid_ensure_capacity(executor, start_pos+len(tokens), start_pos); grow_err != .None {
		return nil, grow_err
	}
	qwen4_vk_hybrid_batch_resize(executor, len(tokens)) or_return
	use_mtp := qwen4_vk_hybrid_mtp_aligned(executor.mtp_prefill, state)
	if use_mtp {
		if mtp_needed := start_pos + len(tokens) - 1; mtp_needed > 0 {
			if mtp_err := qwen4_mtp_vk_ensure_capacity(executor.mtp_prefill, mtp_needed); mtp_err != .None {
				executor.mtp_prefill.err = mtp_err
				return nil, .Mtp_Prefill
			}
		}
	}
	borrowed := false
	if len(tokens) > 512 && all_logits == nil && max_chunk_tokens > 512 {
		candidate := qwen4_vk_hybrid_prefill_chunk(executor)
		for candidate > qwen4_vk_hybrid_resident_chunk(executor) {
			borrowed = qwen4_vk_hybrid_slab_borrow_acquire(executor, candidate) or_return
			if borrowed {
				break
			}
			candidate /= 2
		}
	}
	if ensure_err := qwen4_vk_hybrid_batch_ensure(executor, state, borrowed = borrowed); ensure_err != .None {
		return nil, ensure_err
	}
	work_scratch := scratch
	if work_scratch == nil {
		work_scratch = &executor.batch.scratch
	}
	chunk_tokens := min(max_chunk_tokens, executor.batch.max_tokens)
	if all_logits != nil {
		chunk_tokens = min(chunk_tokens, QWEN4_VK_HYBRID_BATCH_SCORE_TOKENS)
	}
	if use_mtp && start_pos > 0 && len(tokens) > 0 {
		hidden := weights.cfg.hc_count * weights.cfg.embedding_length
		if err := qwen4_mtp_vk_append_kv_host(
			executor.mtp_prefill, state.res_hc[:hidden], tokens[:1], weights.token_embd, start_pos-1,
		); err != .None {
			executor.mtp_prefill.err = err
			return nil, .Mtp_Prefill
		}
	}
	for offset := 0; offset < len(tokens); {
		if executor.batch == nil {
			if ensure_err := qwen4_vk_hybrid_batch_ensure(executor, state, borrowed = borrowed); ensure_err != .None {
				return nil, ensure_err
			}
			chunk_tokens = min(max_chunk_tokens, executor.batch.max_tokens)
			if all_logits != nil {
				chunk_tokens = min(chunk_tokens, QWEN4_VK_HYBRID_BATCH_SCORE_TOKENS)
			}
		}
		batch := executor.batch
		if scratch == nil {
			work_scratch = &batch.scratch
		}
		score_rows := all_logits != nil
		budget := &batch.prefill_budgets[int(score_rows)]
		qsa_seed := executor.ctx.low_priority ? QWEN4_QSA_SLICE_WORK_LOW : QWEN4_QSA_SLICE_WORK_HIGH
		if batch.qsa_slice_work == 0 {
			batch.qsa_slice_work = qsa_seed
		}
		count := qwen4_vk_hybrid_prefill_rows(
			&executor.ctx, &weights.cfg, min(chunk_tokens, len(tokens)-offset), start_pos+offset,
			score_rows, &batch.prefill_budgets,
		)
		last := offset+count == len(tokens)
		chunk_logits: []f32
		if all_logits != nil {
			vocab := weights.cfg.vocab_size
			chunk_logits = all_logits[offset*vocab:][:count*vocab]
		}
		batch.prefill_timing.duration = {}
		batch.submit.timing = &batch.prefill_timing
		for &slot, index in batch.split_submits {
			sample := &batch.split_timings[index]
			sample.duration = {}
			slot.timing = sample
		}
		for &slot, index in batch.expert_submits {
			sample := &batch.expert_timing[index]
			sample.duration = {}
			slot.timing = sample
		}
		defer if executor.batch == batch {
			batch.submit.timing = nil
			for &slot in batch.split_submits {
				slot.timing = nil
			}
			for &slot in batch.expert_submits {
				slot.timing = nil
			}
		}
		next: []i32
		if ODIN_OS == .Linux && batch.has_ple {
			next = last ? next_tokens : tokens[offset+count:]
			if len(next) > 0 {
				size := qwen4_vk_hybrid_prefill_rows(
					&executor.ctx, &weights.cfg, min(chunk_tokens, len(next)), start_pos+offset+count,
					score_rows, &batch.prefill_budgets,
				)
				next = next[:size]
			}
			// Start the PLE read of the next chunk before this chunk's GPU
			// work, so the read overlaps the whole chunk and not only its
			// token embedding copy. The run already holds the rows of a
			// prefetch that a spec round started, and new rows are appended.
			if len(next) > 0 {
				heads := 2*weights.cfg.ple.heads_per_ngram
				rows := batch.ple_rows_flat[:len(next)*heads]
				history := state.ple.history
				if start_pos+offset+count == 0 {
					history = {-1, -1}
				}
				qwen4_batch_ple_rows(&weights.cfg, state, next, rows, history)
				qwen4_ple_batch_prefetch(&state.ple.cache, &batch.ple_scratch, rows, pool)
			}
		}
		tracy.window_chunk(start_pos+offset, count, compute_logits && last)
		if chunk_err := qwen4_vk_hybrid_batch_run_chunk(
			weights, state, work_scratch, pool, executor,
			tokens[offset:offset+count], start_pos+offset,
			compute_logits && last, .Prefill, all_logits = chunk_logits, next_tokens = next,
		); chunk_err != .None {
			return nil, chunk_err
		}
		if use_mtp {
			pair_count := min(count, len(tokens)-offset-1)
			if pair_count > 0 {
				residual := batch.res_b
				row_bytes := u64(weights.cfg.hc_count*weights.cfg.embedding_length)*size_of(f32)
				first_row := int(residual.base/row_bytes)
				residual.size += residual.base
				residual.base = 0
				if err := qwen4_mtp_vk_prefill_kv_gpu(
					executor.mtp_prefill, &residual, first_row,
					tokens[offset+1:offset+1+pair_count], weights.token_embd, start_pos+offset,
				); err != .None {
					executor.mtp_prefill.err = err
					return nil, .Mtp_Prefill
				}
			}
		}
		// `qwen4_mtp_vk_prefill_kv_gpu` can grow MTP KV capacity, which
		// destroys and frees `executor.batch`. Avoid touching the freed
		// `batch` / `budget` pointers.
		if progress := executor.prefill_progress; progress.report != nil {
			progress.report(progress.data, start_pos+offset+count)
		}
		if executor.batch != batch {
			offset += count
			continue
		}
		offset += count
		timing := vk.Submission_Duration{
			gpu_ns      = batch.prefill_timing.duration.gpu_ns,
			submissions = batch.prefill_timing.duration.submissions,
			max_gpu_ns  = batch.prefill_timing.duration.max_gpu_ns,
		}
		for sample in batch.split_timings {
			timing.gpu_ns += sample.duration.gpu_ns
			timing.submissions += sample.duration.submissions
			timing.max_gpu_ns = max(timing.max_gpu_ns, sample.duration.max_gpu_ns)
		}
		for sample in batch.expert_timing {
			timing.gpu_ns += sample.duration.gpu_ns
			timing.submissions += sample.duration.submissions
			timing.max_gpu_ns = max(timing.max_gpu_ns, sample.duration.max_gpu_ns)
		}
		work_per_row := qwen4_vk_hybrid_prefill_work(
			&weights.cfg, start_pos + offset, score_rows, index_cost = score_rows ? 1 : 4,
		)
		vk.submit_budget_observe(budget, work_per_row, count, timing)
		if executor.ctx.gpu_trace {
			vk.trace_logf(
				&executor.ctx,
				"ternshift: [gpu-trace] prefill chunk pos=%d..%d (%d tok) submits=%d gpu=%.1f ms max_submit=%.2f ms budget_work=%d",
				start_pos+offset-count, start_pos+offset, count,
				timing.submissions, f64(timing.gpu_ns)/1e6, f64(timing.max_gpu_ns)/1e6, budget.work,
			)
		}
	}
	if !compute_logits {
		if all_logits != nil {
			vocab := weights.cfg.vocab_size
			return all_logits[(len(tokens)-1)*vocab:][:vocab], .None
		}
		return nil, .None
	}
	return state.scratch.logits, .None
}

// qwen4_vk_hybrid_mtp_aligned reports whether the MTP head's cache can follow
// the trunk at this point. It cannot while image rows are being prefilled,
// after an image prefill skipped it (`prefill_skipped`), or while an image
// has left a rotary offset (`rope_pos_delta`), because its cache then misses
// rows and its positions no longer match the trunk's rotary coordinates.
// Prefill and speculative drafting both use MTP only when this holds.
qwen4_vk_hybrid_mtp_aligned :: proc(mtp: ^Qwen4_Mtp_Vk_State, state: ^Qwen4_State) -> bool {
	return mtp != nil && state != nil && !mtp.prefill_skipped &&
		len(state.multimodal.tokens) == 0 && state.rope_pos_delta == 0
}

// qwen4_vk_hybrid_verify_batch runs `M = 1..5` speculative tokens at
// `state.pos` through the batched trunk and returns each position's greedy
// argmax token, computed from 8-byte partials (the
// host never scans the vocab-wide logits unless `logits_out` asks for
// them). `logits_out`, when non-nil, must hold `M * vocab_size` floats and
// receives every position's logits token-major. `h_trunk_out`, when
// non-nil, receives the flattened four-stream residual: `M * hidden` floats
// for every position, or a single `hidden` row (the last position) when the
// slice is exactly that long — the row a following `qwen4_mtp_vk_step`
// consumes. The state advances by `M`; callers that reject a suffix must
// restore a snapshot with `qwen4_vk_hybrid_commit_or_rollback`.
//
// With a ready snapshot and M > 1, verify captures the first recurrent state,
// the GDN inputs for later partial prefixes and each partial PLE history.
// Commit consumes this record before the next trunk operation.
qwen4_vk_hybrid_verify_batch :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	tokens: []i32,
	logits_out: []f32 = nil,
	h_trunk_out: []f32 = nil,
	scratch: ^cpu.Scratch = nil,
	pool: ^tensor.Thread_Pool = nil,
	snap_after_first: ^Qwen4_Vk_Hybrid_Snapshot = nil,
	skip_argmax := false,
) -> (result: Qwen4_Vk_Hybrid_Verify_Result, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.spec_verify")
	if executor == nil || state == nil || executor.weights == nil {
		return {}, .Invalid_Argument
	}
	count := len(tokens)
	if count <= 0 || count > QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		return {}, .Invalid_Argument
	}
	weights := executor.weights
	cfg := &weights.cfg
	base_pos := state.pos
	if base_pos < 0 || base_pos+count > state.max_seq {
		return {}, .Invalid_Argument
	}
	for token in tokens {
		if int(token) < 0 || int(token) >= cfg.vocab_size {
			return {}, .Invalid_Argument
		}
	}
	if logits_out != nil && len(logits_out) < count*cfg.vocab_size {
		return {}, .Invalid_Argument
	}
	hidden := cfg.hc_count*cfg.embedding_length
	if h_trunk_out != nil && len(h_trunk_out) != hidden && len(h_trunk_out) < count*hidden {
		return {}, .Invalid_Argument
	}
	if !executor.trunk_enabled {
		// Without a supported GPU trunk, verify each position through decode.
		work_scratch := scratch
		if work_scratch == nil {
			return {}, .Invalid_Argument
		}
		result.count = count
		previous_phase := executor.residency_phase
		executor.residency_phase = .Verify
		defer executor.residency_phase = previous_phase
		for token, index in tokens {
			step_logits, step_err := qwen4_vk_hybrid_forward_token(weights, state, work_scratch, pool, executor, token, base_pos+index)
			if step_err != .None {
				return {}, step_err
			}
			best := qwen4_batch_argmax(step_logits)
			if best < 0 {
				qwen4_vk_decode_failure(executor, base_pos+index, step_logits, false)
				return {}, .Non_Finite_Logits
			}
			result.tokens[index] = i32(best)
			result.values[index] = step_logits[best]
			if logits_out != nil {
				copy(logits_out[index*cfg.vocab_size:][:cfg.vocab_size], step_logits)
			}
			if h_trunk_out != nil {
				target := h_trunk_out
				if len(h_trunk_out) == hidden {
					target = h_trunk_out
				} else {
					target = h_trunk_out[index*hidden:][:hidden]
				}
				copy(target, state.res_hc[:hidden])
			}
			if index == 0 && count > 1 && snap_after_first != nil && snap_after_first.ready {
				// Sequential snap-after-first: capture the exact state
				// after token 0 between the M=1 steps.
				if snap_err := qwen4_vk_hybrid_snapshot_save(executor, state, snap_after_first); snap_err != .None {
					return {}, snap_err
				}
				snap_after_first.verified_count = count
				copy(snap_after_first.verified_tokens[:count], tokens)
			}
		}
		if logits_out != nil {
			result.logits = logits_out[:count*cfg.vocab_size]
		}
		return result, .None
	}
	if base_pos == 0 {
		state.ple.history = {-1, -1}
	}
	if bind_err := qwen4_vk_hybrid_bind_trunk(executor, state, base_pos == 0); bind_err != .None {
		return {}, bind_err
	}
	if grow_err := qwen4_vk_hybrid_ensure_capacity(executor, base_pos+count, base_pos); grow_err != .None {
		return {}, grow_err
	}
	qwen4_vk_hybrid_batch_resize(executor, count) or_return
	if ensure_err := qwen4_vk_hybrid_batch_ensure(executor, state); ensure_err != .None {
		return {}, ensure_err
	}
	batch := executor.batch
	work_scratch := scratch
	if work_scratch == nil {
		work_scratch = &batch.scratch
	}
	snap_live := snap_after_first != nil && count > 1 && snap_after_first.ready &&
		snap_after_first.executor == executor && snap_after_first.state == state &&
		snap_after_first.recurrent.handle != 0 && snap_after_first.conv.handle != 0
	if snap_live {
		snap_after_first.valid = false
		if history_err := qwen4_vk_hybrid_verify_state_ensure(executor); history_err != .None {
			return {}, history_err
		}
	}
	initial_history := state.ple.history
	if base_pos == 0 {
		initial_history = {-1, -1}
	}
	if chunk_err := qwen4_vk_hybrid_batch_run_chunk(
		weights, state, work_scratch, pool, executor, tokens, base_pos, true, .Verify,
		snap_live ? snap_after_first : nil, nil, skip_argmax,
	); chunk_err != .None {
		return {}, chunk_err
	}
	if !skip_argmax {
		words := batch.argmax_groups*2
		partials := slice.from_ptr((^u32)(batch.argmax_part_b.mapped), count*words)
		for row in 0 ..< count {
			result.tokens[row], result.values[row] = qwen4_argmax_partials(partials[row*words:][:words])
			if result.tokens[row] < 0 {
				executor.trunk_bind.poisoned = true
				qwen4_vk_verify_failure(executor, base_pos, row, count, snap_live ? snap_after_first : nil)
				return {}, .Non_Finite_Logits
			}
		}
	} else {
		for row in 0 ..< count {
			result.tokens[row] = -1
		}
	}
	if snap_live {
		snap_after_first.pos = base_pos+1
		snap_after_first.rope_pos_delta = state.rope_pos_delta
		snap_after_first.rope_pool = state.rope_pool
		snap_after_first.ple_history = {initial_history[1], tokens[0]}
		snap_after_first.verified_count = count
		snap_after_first.verify_epoch = executor.verify_epoch
		copy(snap_after_first.verified_tokens[:count], tokens)
		snap_after_first.valid = true
	}
	result.count = count
	if logits_out != nil {
		logits_all := slice.from_ptr((^f32)(batch.logits_b.mapped), count*cfg.vocab_size)
		copy(logits_out[:count*cfg.vocab_size], logits_all)
		result.logits = logits_out[:count*cfg.vocab_size]
	}
	if h_trunk_out != nil {
		res_read := slice.from_ptr((^f32)(batch.res_read_b.mapped), count*hidden)
		if len(h_trunk_out) == hidden {
			copy(h_trunk_out, res_read[(count-1)*hidden:][:hidden])
		} else {
			copy(h_trunk_out[:count*hidden], res_read)
		}
	}
	return result, .None
}

@(private)
qwen4_batch_argmax :: proc(values: []f32) -> int {
	return int(argmax(values))
}

@(private)
qwen4_vk_hybrid_snapshot_alloc_buffer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	src_size: u64,
	sz: ^u64,
	kind := vk.Buffer_Kind.Device_Local,
) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Kv)
	if src_size == 0 {
		return .None
	}
	if create_err := qwen4_vk_hybrid_create_buffer(executor, dst, src_size, kind, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}); create_err != .None {
		return create_err
	}
	sz^ = src_size
	return .None
}

// qwen4_vk_hybrid_snapshot_init prepares a rollback image for `state` on
// `executor`: device buffers mirroring the bind caches (allocated through
// the executor so they count against VRAM) and host mirrors of the
// recurrent, convolution and PLE histories. Call
// `qwen4_vk_hybrid_snapshot_save` at the base position, verify, then
// `qwen4_vk_hybrid_commit_or_rollback` with the accepted prefix length.
// `in_vram = false` keeps the image in system memory, for a state that is
// saved now and then and rarely restored; verify cannot fill such an image.
qwen4_vk_hybrid_snapshot_init :: proc(
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	allocator := context.allocator,
	loc := #caller_location,
	in_vram := true,
) -> Qwen4_Vk_Hybrid_Error {
	if snap == nil || executor == nil || state == nil || executor.weights == nil {
		return .Invalid_Argument
	}
	qwen4_vk_hybrid_snapshot_destroy(snap, loc) or_return
	cfg := &executor.weights.cfg
	built: Qwen4_Vk_Hybrid_Snapshot
	built.allocator = allocator
	built.executor = executor
	built.state = state
	err: Qwen4_Vk_Hybrid_Error
	defer if err != .None {
		qwen4_vk_hybrid_snapshot_destroy(&built, loc)
	}
	rec_layers := 0
	for &block in executor.weights.blocks {
		if block.kind == .Recurrent {
			rec_layers += 1
		}
	}
	rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
	conv_elems := (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
	// Host mirrors exist only for the non-trunk path: with the GPU trunk the
	// device buffers below are the rollback image, and mirroring tens of
	// MiB of stale host state per snapshot would be pure waste.
	if !executor.trunk_enabled {
		host_rec, rec_err := make([]f32, rec_layers*rec_elems, allocator, loc)
		if rec_err != nil {
			return .Out_Of_Memory
		}
		built.host_rec = host_rec
		host_conv, conv_err := make([]f32, rec_layers*conv_elems, allocator, loc)
		if conv_err != nil {
			return .Out_Of_Memory
		}
		built.host_conv = host_conv
		ple_elems := 0
		if state.ple.has_table {
			ple_elems = len(state.ple.conv_hist)
		}
		if ple_elems > 0 {
			host_ple, ple_err := make([]f32, ple_elems, allocator, loc)
			if ple_err != nil {
				return .Out_Of_Memory
			}
			built.host_ple = host_ple
		}
	}
	if executor.trunk_enabled {
		if bind_err := qwen4_vk_hybrid_bind_trunk(executor, state, false); bind_err != .None {
			return bind_err
		}
		bind := &executor.trunk_bind
		kind := vk.Buffer_Kind.Device_Local if in_vram else vk.Buffer_Kind.Readback
		// Reserve bind.conv.size at the tail of built.recurrent so gdn.bento
		// op 0 can snapshot post-t==0 conv_state inline (record_head copies
		// the tail into built.conv in one transfer); built.recurrent_sz keeps
		// the recurrent-only size used by save/restore/commit.
		if alloc_err := qwen4_vk_hybrid_snapshot_alloc_buffer(executor, &built.recurrent, bind.recurrent.size + (bind.conv.size if in_vram else 0), &built.recurrent_sz, kind); alloc_err != .None {
			return alloc_err
		}
		built.recurrent_sz = bind.recurrent.size
		if alloc_err := qwen4_vk_hybrid_snapshot_alloc_buffer(executor, &built.conv, bind.conv.size, &built.conv_sz, kind); alloc_err != .None {
			return alloc_err
		}
		if alloc_err := qwen4_vk_hybrid_snapshot_alloc_buffer(executor, &built.ple_conv, bind.ple_conv.size, &built.ple_conv_sz, kind); alloc_err != .None {
			return alloc_err
		}
	}
	built.ready = true
	snap^ = built
	return .None
}

// qwen4_vk_hybrid_snapshot_destroy releases the snapshot's device buffers
// (through the executor that created it, which must still be alive) and
// host mirrors. A failed wait leaves the snapshot owned by the caller.
qwen4_vk_hybrid_snapshot_destroy :: proc(snap: ^Qwen4_Vk_Hybrid_Snapshot, loc := #caller_location) -> Qwen4_Vk_Hybrid_Error {
	if snap == nil {
		return .None
	}
	allocator := snap.allocator
	if snap.executor != nil && snap.executor.ctx.device != nil {
		executor := snap.executor
		if executor.batch != nil {
			if err := qwen4_vk_hybrid_batch_wait_pending(executor); err != .None && executor.last_vk_error != .Device_Lost {
				return err
			}
			if snap.recurrent.handle != 0 && executor.batch.snap_rec_handle == snap.recurrent.handle {
				_ = qwen4_vk_hybrid_batch_bind_gdn_snapshot(executor, executor.batch, &executor.trunk_bind.recurrent)
			}
		}
		vk.destroy_buffer(&executor.ctx, &snap.recurrent)
		vk.destroy_buffer(&executor.ctx, &snap.conv)
		vk.destroy_buffer(&executor.ctx, &snap.ple_conv)
	}
	delete(snap.host_rec, allocator, loc)
	delete(snap.host_conv, allocator, loc)
	delete(snap.host_ple, allocator, loc)
	snap^ = {}
	return .None
}

// qwen4_vk_hybrid_snapshot_destroy_on releases a snapshot for `executor`,
// including its device buffers, and is a no-op on a zero snapshot.
qwen4_vk_hybrid_snapshot_destroy_on :: proc(
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	if snap == nil {
		return .None
	}
	if executor != nil {
		snap.executor = executor
	}
	return qwen4_vk_hybrid_snapshot_destroy(snap, loc)
}

@(private)
qwen4_vk_hybrid_snapshot_geometry :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
) -> (rec_layers: int, rec_elems: int, conv_elems: int, ok: bool) {
	cfg := &executor.weights.cfg
	rec_elems = cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
	conv_elems = (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
	for &block in executor.weights.blocks {
		if block.kind == .Recurrent {
			rec_layers += 1
		}
	}
	if len(state.recurrent) != cfg.trunk_block_count {
		return 0, 0, 0, false
	}
	return rec_layers, rec_elems, conv_elems, true
}

// qwen4_vk_hybrid_snapshot_copy_all copies the recurrent, convolution and
// PLE buffers in one command buffer submission (one fence, not three).
// Sizes are clamped to both ends by the caller.
@(private)
qwen4_vk_hybrid_snapshot_copy_all :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst_rec, dst_conv, dst_ple: ^vk.Buffer,
	src_rec, src_conv, src_ple: ^vk.Buffer,
	rec_sz, conv_sz, ple_sz: u64,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.verify_state_copy")
	if (rec_sz == 0 || src_rec == nil || src_rec.handle == 0) &&
	   (conv_sz == 0 || src_conv == nil || src_conv.handle == 0) &&
	   (ple_sz == 0 || src_ple == nil || src_ple.handle == 0) {
		return .None
	}
	command, command_err := vk.cmd_begin(&executor.ctx)
	if command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	qwen4_vk_hybrid_cmd_copy_begin(&command)
	if rec_sz > 0 && src_rec.handle != 0 && dst_rec.handle != 0 {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(&command, src_rec, 0, dst_rec, 0, rec_sz)
	}
	if conv_sz > 0 && src_conv.handle != 0 && dst_conv.handle != 0 {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(&command, src_conv, 0, dst_conv, 0, conv_sz)
	}
	if ple_sz > 0 && src_ple.handle != 0 && dst_ple.handle != 0 {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(&command, src_ple, 0, dst_ple, 0, ple_sz)
	}
	qwen4_vk_hybrid_cmd_copy_end(&command, false)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	return .None
}

// qwen4_vk_hybrid_snapshot_save captures the exact sequential state of
// `state` at its current position: device bind caches copied
// device-to-device into the snapshot buffers in one submission, host slices
// copied into the mirrors only when the GPU trunk is off (on the trunk path
// the host slices are stale and never read), plus `pos` and the PLE token
// history. The saved image is a base image: any verified-token record from
// an earlier snap-after-first fill is cleared.
qwen4_vk_hybrid_snapshot_save :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil || state == nil || snap == nil || !snap.ready || snap.state != state {
		return .Invalid_Argument
	}
	_, rec_elems, conv_elems, geom_ok := qwen4_vk_hybrid_snapshot_geometry(executor, state)
	if !geom_ok {
		return .Invalid_Argument
	}
	if !executor.trunk_enabled {
		rec_slot := 0
		for layer in 0 ..< len(executor.weights.blocks) {
			if executor.weights.blocks[layer].kind != .Recurrent {
				continue
			}
			host := &state.recurrent[layer]
			if len(host.state) < rec_elems || len(host.conv) < conv_elems {
				return .Unsupported_Weights
			}
			copy(snap.host_rec[rec_slot*rec_elems:][:rec_elems], host.state[:rec_elems])
			copy(snap.host_conv[rec_slot*conv_elems:][:conv_elems], host.conv[:conv_elems])
			rec_slot += 1
		}
		if state.ple.has_table && len(snap.host_ple) > 0 {
			copy(snap.host_ple, state.ple.conv_hist[:len(snap.host_ple)])
		}
	}
	snap.pos = state.pos
	snap.rope_pos_delta = state.rope_pos_delta
	snap.rope_pool = state.rope_pool
	snap.ple_history = state.ple.history
	snap.verified_count = 0
	snap.verify_epoch = 0
	if executor.trunk_enabled {
		if bind_err := qwen4_vk_hybrid_bind_trunk(executor, state, false); bind_err != .None {
			return bind_err
		}
		bind := &executor.trunk_bind
		if bind.state != state || !bind.bound {
			return .Invalid_Argument
		}
		if copy_err := qwen4_vk_hybrid_snapshot_copy_all(
			executor,
			&snap.recurrent, &snap.conv, &snap.ple_conv,
			&bind.recurrent, &bind.conv, &bind.ple_conv,
			min(snap.recurrent_sz, bind.recurrent.size),
			min(snap.conv_sz, bind.conv.size),
			min(snap.ple_conv_sz, bind.ple_conv.size),
		); copy_err != .None {
			return copy_err
		}
	}
	snap.valid = true
	return .None
}

@(private)
qwen4_vk_hybrid_snapshot_restore :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
) -> Qwen4_Vk_Hybrid_Error {
	_, rec_elems, conv_elems, geom_ok := qwen4_vk_hybrid_snapshot_geometry(executor, state)
	if !geom_ok {
		return .Invalid_Argument
	}
	if !executor.trunk_enabled {
		rec_slot := 0
		for layer in 0 ..< len(executor.weights.blocks) {
			if executor.weights.blocks[layer].kind != .Recurrent {
				continue
			}
			host := &state.recurrent[layer]
			if len(host.state) < rec_elems || len(host.conv) < conv_elems {
				return .Unsupported_Weights
			}
			copy(host.state[:rec_elems], snap.host_rec[rec_slot*rec_elems:][:rec_elems])
			copy(host.conv[:conv_elems], snap.host_conv[rec_slot*conv_elems:][:conv_elems])
			rec_slot += 1
		}
		if state.ple.has_table && len(snap.host_ple) > 0 {
			copy(state.ple.conv_hist[:len(snap.host_ple)], snap.host_ple)
		}
	}
	state.ple.history = snap.ple_history
	state.pos = snap.pos
	state.rope_pos_delta = snap.rope_pos_delta
	state.rope_pool = snap.rope_pool
	if executor.trunk_enabled && executor.trunk_bind.bound && executor.trunk_bind.state == state {
		executor.verify_epoch += 1
		bind := &executor.trunk_bind
		if copy_err := qwen4_vk_hybrid_snapshot_copy_all(
			executor,
			&bind.recurrent, &bind.conv, &bind.ple_conv,
			&snap.recurrent, &snap.conv, &snap.ple_conv,
			min(snap.recurrent_sz, bind.recurrent.size),
			min(snap.conv_sz, bind.conv.size),
			min(snap.ple_conv_sz, bind.ple_conv.size),
		); copy_err != .None {
			return copy_err
		}
	}
	return .None
}

// qwen4_vk_hybrid_replay_tokens advances a restored snapshot through the
// accepted prefix with the per-token decode path.
@(private)
qwen4_vk_hybrid_replay_tokens :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	tokens: []i32,
	start_pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	for token, index in tokens {
		if _, err := qwen4_vk_hybrid_forward_token(
			executor.weights, state, scratch, pool, executor, token, start_pos+index, false,
		); err != .None {
			return err
		}
	}
	return .None
}

// qwen4_vk_hybrid_commit_or_rollback leaves `state` at the end of the
// accepted prefix. It can reuse state computed by the batched verify trunk,
// which differs slightly from the sequential decode path. `accepted_count`
// may be 0 (pure rollback of a base snapshot) through the window size;
// `committed_tokens` must hold at least `accepted_count` tokens.
//
// GPU verify commits a partial prefix in one submission. It restores the
// selected PLE history and advances GDN from the first snapshot using saved
// projections. KV and QSA use causal positions, so rewinding the cursor
// hides rejected rows. Full acceptance keeps the live state.
// A generic base snapshot still replays the accepted prefix without logits.
qwen4_vk_hybrid_commit_or_rollback :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	base_pos: int,
	accepted_count: int,
	committed_tokens: []i32,
	scratch: ^cpu.Scratch = nil,
	pool: ^tensor.Thread_Pool = nil,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.spec_accept")
	if executor == nil || state == nil || snap == nil || !snap.ready || !snap.valid || snap.state != state || snap.executor != executor {
		return .Invalid_Argument
	}
	if base_pos < 0 || accepted_count < 0 || accepted_count > QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		return .Invalid_Argument
	}
	if accepted_count > 0 && len(committed_tokens) < accepted_count {
		return .Invalid_Argument
	}
	if base_pos+accepted_count > state.max_seq {
		return .Invalid_Argument
	}
	if snap.pos != base_pos && snap.pos != base_pos+1 {
		// A stale image from an earlier window must never be restored as if
		// it were this window's base or post-token-0 state.
		return .Invalid_Argument
	}
	verified_match := snap.verified_count >= accepted_count && accepted_count > 0
	for index in 0 ..< accepted_count {
		if !verified_match || committed_tokens[index] != snap.verified_tokens[index] {
			verified_match = false
			break
		}
	}
	if snap.verify_epoch != 0 {
		if !verified_match || snap.pos != base_pos+1 ||
			snap.verify_epoch != executor.verify_epoch || state.pos != base_pos+snap.verified_count ||
			executor.trunk_bind.poisoned || executor.trunk_bind.state != state ||
			executor.batch == nil || !executor.batch.verify_state.ready {
			return .Invalid_Argument
		}
		if accepted_count == snap.verified_count {
			executor.verify_epoch += 1
		} else {
			qwen4_vk_hybrid_verify_commit_prefix(executor, state, snap, accepted_count) or_return
		}
		return qwen4_vk_verify_graph_commit_residency(executor, snap.verify_epoch, accepted_count)
	}
	// Full acceptance of a snap-after-first window: the state already is the
	// committed prefix state, so commit is free.
	if verified_match && accepted_count == snap.verified_count &&
	   snap.pos == base_pos+1 && state.pos == base_pos+accepted_count {
		return .None
	}
	if snap.pos == base_pos+1 {
		// Token 0 of the window is never rejected, so an accepted count of 0
		// cannot be served from a post-token-0 image; the committed prefix
		// must also match the verified window's prefix.
		if accepted_count == 0 || !verified_match {
			return .Invalid_Argument
		}
		if restore_err := qwen4_vk_hybrid_snapshot_restore(executor, state, snap); restore_err != .None {
			return restore_err
		}
		state.pos = base_pos+1
		if accepted_count == 1 {
			return .None
		}
		return qwen4_vk_hybrid_replay_tokens(
			executor, state, scratch, pool, committed_tokens[1:accepted_count], base_pos+1,
		)
	}
	if restore_err := qwen4_vk_hybrid_snapshot_restore(executor, state, snap); restore_err != .None {
		return restore_err
	}
	state.pos = base_pos
	if accepted_count == 0 {
		return .None
	}
	return qwen4_vk_hybrid_replay_tokens(
		executor, state, scratch, pool, committed_tokens[:accepted_count], base_pos,
	)
}

// qwen4_vk_hybrid_batch_make_offload_indexed_sets binds each offload scratch
// slot for the indexed expert GEMMs: gate and up read `ffn_mixed_b` rows
// through `row_ids_b`, down reads `moe_sw_b` and writes `moe_out_b`. Every
// indexed pipeline declares the same four bindings.
@(private)
qwen4_vk_hybrid_batch_make_offload_indexed_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
) -> Qwen4_Vk_Hybrid_Error {
	layout: ^vk.Compute_Pipeline
	for &pipe in batch.indexed_pipes {
		if pipe.pipeline != 0 {
			layout = &pipe
			break
		}
	}
	if layout == nil || batch.row_ids_b.handle == 0 {
		return .None
	}
	routed_in := &batch.moe_mixed_rot_b if executor.hadamard_enabled else &batch.ffn_mixed_b
	for scratch_slot in 0 ..< batch.offload_scratch_slots {
		offset := u64(scratch_slot)*executor.slab_stride
		gate := [4]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_range(&batch.offload_scratch, offset, executor.gate_capacity),
			qwen4_vk_hybrid_batch_whole(routed_in),
			qwen4_vk_hybrid_batch_whole(&batch.moe_gate_b),
			qwen4_vk_hybrid_batch_whole(&batch.row_ids_b),
		}
		up := [4]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_range(&batch.offload_scratch, offset+executor.up_offset, executor.up_capacity),
			qwen4_vk_hybrid_batch_whole(routed_in),
			qwen4_vk_hybrid_batch_whole(&batch.moe_up_b),
			qwen4_vk_hybrid_batch_whole(&batch.row_ids_b),
		}
		down := [4]vk.Buffer_Range{
			qwen4_vk_hybrid_batch_range(&batch.offload_scratch, offset+executor.down_offset, executor.down_capacity),
			qwen4_vk_hybrid_batch_whole(&batch.moe_sw_b),
			qwen4_vk_hybrid_batch_whole(&batch.moe_out_b),
			qwen4_vk_hybrid_batch_whole(&batch.row_ids_b),
		}
		sets := &batch.offload_indexed[scratch_slot]
		sets.gate = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, layout, gate[:]) or_return
		sets.up = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, layout, up[:]) or_return
		sets.down = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, layout, down[:]) or_return
	}
	batch.offload_indexed_ready = true
	return .None
}

// qwen4_vk_hybrid_batch_indexed_usable reports whether an offloaded bucket of
// `count` rows takes the indexed GEMMs: all three kernels have an indexed
// pipeline and the bucket is past the GEMV-M sizes, which keep the copies.
@(private)
qwen4_vk_hybrid_batch_indexed_usable :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	gate, up, down: Qwen4_Vk_Hybrid_Gemv,
	count: int,
) -> bool {
	cfg := &executor.weights.cfg
	return batch.offload_indexed_ready && count > QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX && count <= batch.max_tokens &&
		qwen4_vk_hybrid_batch_expert_gemm_capable(batch.indexed_pipes[:], gate, up, down, cfg.embedding_length, cfg.expert_ff_len) &&
		!qwen4_vk_hybrid_batch_gemv_m_capable(batch, gate, cfg.embedding_length, count) &&
		!qwen4_vk_hybrid_batch_gemv_m_capable(batch, down, cfg.expert_ff_len, count)
}

@(private)
qwen4_vk_hybrid_batch_dispatch_gemm_indexed :: proc(
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	rows, cols, tokens, row_id_base, out_token_offset: int,
) {
	pipeline := &batch.indexed_pipes[int(kernel)]
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	params := vk.Gemm_Params{
		rows = u32(rows), cols = u32(cols), tokens = u32(tokens),
		row_id_base = u32(row_id_base), output_offset = u32(out_token_offset),
	}
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_matrix(command, kernel, rows, cols, tokens)
	vk.cmd_dispatch(command, u32(qwen4_vk_hybrid_batch_ceil(rows, 64)), u32(qwen4_vk_hybrid_batch_ceil(tokens, QWEN4_VK_HYBRID_BATCH_GEMM_TILE_TOKENS)))
}

// qwen4_vk_hybrid_batch_record_expert_bucket_indexed runs one bucket through
// the indexed GEMMs: gate and up read the bucket's token rows from
// `ffn_mixed_b` by route entry, and down writes its rows straight to
// `moe_out_b` at `gpu_offset`. No transfer touches the bucket.
// qwen4_vk_hybrid_batch_hadamard_batched_slots transforms the unique
// `batched_swiglu` rows owned by `executor.batched_entries[first:][:count]`
// in-place exactly once, coalesced into contiguous row runs.
@(private)
qwen4_vk_hybrid_batch_hadamard_batched_slots :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	first, count: int,
) -> Qwen4_Vk_Hybrid_Error {
	if count <= 0 {
		return .None
	}
	if count > QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS {
		return .Invalid_Argument
	}
	slots: [QWEN4_VK_HYBRID_BATCH_EXPERT_GROUP_ROWS]int
	for i in 0 ..< count {
		slots[i] = int(executor.batched_entries[first+i].slot)
	}
	slice.sort(slots[:count])
	ff := executor.weights.cfg.expert_ff_len
	row_bytes := u64(executor.slot_stride) * size_of(f32)
	run_start := slots[0]
	run_end := run_start + 1
	for i in 1 ..< count {
		s := slots[i]
		if s == run_end - 1 {
			continue
		}
		if s == run_end {
			run_end += 1
			continue
		}
		off := u64(run_start) * row_bytes
		fallback := executor.hadamard_batched_swiglu_set if run_start == 0 else 0
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
			off, off, run_end - run_start, ff, fallback,
		) or_return
		run_start = s
		run_end = s + 1
	}
	off := u64(run_start) * row_bytes
	fallback := executor.hadamard_batched_swiglu_set if run_start == 0 else 0
	return qwen4_vk_hybrid_dispatch_hadamard(
		executor, command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
		off, off, run_end - run_start, ff, fallback,
	)
}

@(private)
qwen4_vk_hybrid_batch_record_expert_bucket_indexed :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	bucket: Qwen4_Route_Bucket,
	gpu_offset: int,
	gate_kernel, up_kernel, down_kernel: Qwen4_Vk_Hybrid_Gemv,
	sets: Qwen4_Vk_Hybrid_Batch_Expert_Sets,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	count := int(bucket.count)
	qwen4_vk_hybrid_batch_dispatch_gemm_indexed(batch, command, gate_kernel, sets.gate, ff, width, count, int(bucket.offset), 0)
	qwen4_vk_hybrid_batch_dispatch_gemm_indexed(batch, command, up_kernel, sets.up, ff, width, count, int(bucket.offset), 0)
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.moe_swiglu_set, count*ff)
	vk.cmd_barrier_compute(command)
	if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, command, &batch.moe_sw_b, &batch.moe_sw_b,
			0, 0, count, ff, batch.hadamard_sw_set,
		) or_return
		vk.cmd_barrier_compute(command)
	}
	qwen4_vk_hybrid_batch_dispatch_gemm_indexed(batch, command, down_kernel, sets.down, width, ff, count, batch.row_ids_identity, gpu_offset)
	vk.cmd_barrier_compute(command)
	return .None
}
