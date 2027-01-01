package model

import "../tracy"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:sys/linux"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// Qwen4 MTP drafter on Vulkan: the single trained block 40 runs one draft token
// per call. Fully resident and approximate routing use one submission.
// Hybrid and host routing use two submissions and retain all routed experts.
//
// Residency. The block's stored projections, the shared expert, the nextn
// fusion, the three HC mixers and f32 copies of the RMS norms live in device
// buffers (about 36 MiB plus small activation scratch). The GPU path adds a
// bounded bank of routed experts. The host path reads experts from GGUF. The
// shared `output.weight` LM head is borrowed from the caller
// (`Qwen4_Mtp_Vk_Options.shared_output`, so this drafter pays no VRAM for it) or
// uploaded and owned here. Weight uploads stream through one 64 MiB host staging
// buffer that is destroyed as soon as init completes, so steady-state
// host-visible scratch is only the mapped activations the host crosses between
// submissions (about 2 MiB). The host-visible staging buffer is also what kept
// the draft at about 66 MiB before this change. Once a dense blk.40 tensor has
// been uploaded, the fully-contained pages of its GGUF payload are handed back
// with MADV_DONTNEED. The F32 router stays in the mapping for exact mode.
//
// With host experts, the two blocking submissions split at the routed MoE:
//   S1  nextn fusion, attention HC pre-mix, Q/K/V and QSA indexer, IMRoPE,
//       QSA attention, attn_output, attention HC inject, FFN HC pre-mix
//       -> wait; the FFN input (width f32, 8 KiB) sits in mapped memory
//       host: shared-gate scalar, routed experts on the thread pool
//       router: GPU Q8_0 if resident, otherwise host
//   S2  shared expert, MoE combine, FFN HC inject, head HC pre-mix, LM head
//       (full GEMV or the indexed shortlist GEMV), GPU argmax over the logits
//       into the mapped partials buffer                          -> wait
//
// The HC down and up projections run on
// the matching GEMV. The HC norm shader writes scaled activations for the down
// projection and unscaled activations for the mix. `lfm3_swiglu.comp` with
// a ones vector gives `silu`. The injection logits land in the
// four slots `qwen4_hc_fused.comp` mode 1 reads, so the residual injection
// stays on the GPU. The stream mix itself is `qwen4_hc.comp` operation 2 with
// `low_rank = 1`: binding the gate buffer as the up weight and a single 1.0 as
// the projection makes its gate logit `gate[row] * 1.0`, so it computes
// `sum_s normed_s * sigmoid(gate_s) / streams` exactly, from the unscaled
// normed buffer, with no extra shader and no host round trip.
//
// Positions and rollback. KV and indexer caches are indexed by absolute
// position. `qwen4_mtp_vk_rewind` moves only the cursor. Entries at or past it are
// overwritten by the next draft, and a pool is rebuilt when its last member is
// written again, so rewinding is exact.

@(private)
QWEN4_MTP_VK_ROWS_PER_LANE :: 4

// QWEN4_MTP_VK_MAX_SETS bounds the static descriptor set cache. Every cached
// set binds whole state buffers: position-dependent output columns go through
// push constants (Gemm_Params.output_offset), so prompt length, chunk split,
// draft rollback and repeated sessions never add entries. The cache is
// allocated and written once per dispatch site, never reset or mutated while
// in flight, and is reused until the state is destroyed.
@(private)
QWEN4_MTP_VK_MAX_SETS :: 256

@(private)
QWEN4_MTP_VK_MAX_BINDINGS :: 16

@(private)
QWEN4_MTP_VK_MAX_TOP_K :: 16

@(private)
QWEN4_MTP_VK_MAX_EXPERTS :: 256

// Quantized kernels may read one 32-bit word past the last block, so every
// weight buffer carries this many zeroed bytes after its payload.
@(private)
QWEN4_MTP_VK_WEIGHT_TAIL_BYTES :: 16

// Weights are uploaded through one host staging buffer of this size, in
// chunks, so output.weight (about 398 MiB) does not need one large staging copy.
@(private)
QWEN4_MTP_VK_STAGING_CHUNK_BYTES :: u64(64 << 20)

// QWEN4_MTP_KV_PREFILL_ROWS_TIGHT caps the batched MTP KV prefill scratch
// below 5 GiB VRAM, cutting its device-local footprint by ~4x.
QWEN4_MTP_KV_PREFILL_ROWS_TIGHT :: 16

// QWEN4_MTP_VK_ALIGN_PAD_BYTES covers per-buffer vk.DeviceMemory rounding
// across the drafter's separate device-local allocations (~65 buffers).
@(private)
QWEN4_MTP_VK_ALIGN_PAD_BYTES :: u64(4 << 20)

// qwen4_mtp_kv_prefill_rows picks the batched KV prefill row capacity for a
// VRAM budget (0 selects the full default).
@(private)
qwen4_mtp_kv_prefill_rows :: proc(budget: u64 = 0) -> int {
	return QWEN4_MTP_KV_PREFILL_ROWS_TIGHT if qwen4_vk_hybrid_tight_vram(budget) else QWEN4_MTP_KV_PREFILL_ROWS
}

// qwen4_mtp_vk_initial_capacity picks the drafter's initial physical cache
// size, matching the trunk's tight-VRAM window below 5 GiB.
@(private)
qwen4_mtp_vk_initial_capacity :: proc(max_seq: int, requested: int, budget: u64 = 0) -> int {
	return qwen4_vk_hybrid_kv_initial_rows(max_seq, requested, budget)
}

// qwen4_mtp_vk_kv_batch_bytes returns the device-local byte footprint of the
// batched KV prefill scratch for `rows` tokens (with `gate` aliasing `normed_down`).
@(private)
qwen4_mtp_vk_kv_batch_bytes :: proc(dims: Qwen4_Mtp_Vk_Dims, rows: int) -> u64 {
	if rows <= 0 {
		return 0
	}
	elems := u64(rows) * u64(
		dims.streams*2*dims.width + // x_in
		dims.hidden +               // res
		dims.hidden +               // normed
		dims.hidden +               // normed_down (aliased by gate)
		2*dims.low_rank +           // raw, proj
		dims.width +                // mixed
		2*dims.n_heads*dims.head_dim + // query
		2*dims.kv_dim +             // key, value
		dims.idx_heads*dims.idx_dim,   // index_query
	)
	return elems * size_of(f32)
}

// qwen4_mtp_vk_fixed_device_bytes sums the drafter's fixed device-local
// buffers (dense weights, norms, initial caches, activations, optional router
// and batched KV prefill scratch) plus driver alignment slack, excluding the
// routed-expert bank and any shared `output.weight`.
@(private)
qwen4_mtp_vk_fixed_device_bytes :: proc(
	dims: Qwen4_Mtp_Vk_Dims,
	block: ^Qwen4_Block_Weights,
	initial_capacity: int,
	gpu_moe: bool,
	kv_batch_rows: int,
	include_router: bool,
	alignment_pad: u64 = QWEN4_MTP_VK_ALIGN_PAD_BYTES,
	paged := false,
	kinds: [4]vk.Buffer_Kind = {},
) -> u64 {
	dense_bytes: u64
	for view in qwen4_mtp_projections(block) {
		dense_bytes += mtp_gpu_view_bytes(view) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
	}
	norms := [7]Tensor_View{
		block.hc_attn_norm, block.hc_ffn_norm, block.nextn_hc_head_norm,
		block.attn_q_norm, block.attn_k_norm, block.indexer_q_norm, block.indexer_k_norm,
	}
	for view in norms {
		dense_bytes += u64(len(view.data)) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
	}
	initial := max(initial_capacity, 1)
	cache_bytes := qwen4_mtp_vk_cache_bytes_for(dims, initial, paged, kinds)
	act_elems := u64(
		4*dims.hidden +             // normed_{attn,ffn,head,down}
		2*(dims.low_rank+dims.streams) + dims.low_rank + // raw_*
		3*dims.low_rank +           // proj_*
		3*dims.hidden +             // gate_*
		2*dims.width +              // mixed_attn, head_vec
		2*dims.n_heads*dims.head_dim + // query
		2*dims.kv_dim +             // key, value
		dims.idx_heads*dims.idx_dim + // index_query
		dims.n_heads*dims.head_dim + // attn_context
		2*dims.width +              // attn_layer, ffn_layer
		3*dims.shared_ff + dims.width, // sh_*
	)
	total := dense_bytes + cache_bytes + act_elems*size_of(f32) + alignment_pad
	if gpu_moe {
		total += u64(dims.streams*2*dims.width + dims.width + 4)*size_of(f32) // x_in, mixed_ffn, gate_scalar
		total += u64(dims.experts+1)*size_of(f32) // router_logits
		total += u64(len(block.nextn_hnorm.data) + len(block.nextn_enorm.data)) + 2*QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
		total += u64(dims.experts)*size_of(u32) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES // resident
		active := min(dims.top_k_experts, dims.experts)
		total += u64(active*(3*dims.ff + dims.width))*size_of(f32) // gate, up, act, outputs
		total += u64(qwen4_mtp_vk_argmax_groups(dims.vocab)*2)*size_of(u32)
		total += qwen4_mtp_vk_kv_batch_bytes(dims, kv_batch_rows)
	}
	if include_router {
		if block.ffn_gate_inp.dtype != .F32 {
			total += mtp_gpu_view_bytes(block.ffn_gate_inp) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
			total += mtp_gpu_view_bytes(block.ffn_gate_inp_shexp) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
		} else {
			total += u64(dims.experts+1)*u64(dims.width)*size_of(f32) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
		}
	}
	return total
}

// qwen4_mtp_vk_shared_reserve_bytes reserves space for the Qwen4-35B
// drafter alongside an executor that already holds the output head.
// When `budget` is tight (< 5 GiB), the reserve shrinks to the minimum
// dense/KV/scratch footprint without mandating a resident expert bank, so the
// trunk can initialize and `qwen4_mtp_vk_init` fits as many GPU experts as
// remain (falling back cleanly to CPU experts if needed). `index_raw_bytes` is
// the part of `bytes` for the raw indexer keys: no device is open yet, and only
// the executor knows whether they go to system memory.
qwen4_mtp_vk_shared_reserve_bytes :: proc(
	weights: ^Qwen4_Mtp_Weights,
	max_seq: int,
	resident_experts := 0,
	budget: u64 = 0,
) -> (bytes, index_raw_bytes: u64, err: Qwen4_Mtp_Vk_Error) {
	if weights == nil || max_seq <= 0 || resident_experts < 0 {
		return 0, 0, .Invalid_Argument
	}
	dims := qwen4_mtp_vk_dims(&weights.cfg) or_return
	block := &weights.block
	if weights.is_fitq {
		if !qwen4_mtp_vk_fitq_block_supported(weights, dims) {
			return 0, 0, .Unsupported_Weights
		}
		initial := qwen4_mtp_vk_initial_capacity(max_seq, 0, budget)
		reserve_experts := 0 if qwen4_vk_hybrid_tight_vram(budget) else resident_experts
		bytes = qwen4_mtp_vk_fitq_estimate_bytes(weights, dims, reserve_experts, false) + qwen4_mtp_vk_cache_bytes_for(dims, initial, initial < max_seq, {})
		return bytes, mtp_cache_sizes(dims, initial, initial < max_seq)[2], .None
	}
	if !qwen4_mtp_vk_block_supported(block, dims) {
		return 0, 0, .Unsupported_Weights
	}
	tight := qwen4_vk_hybrid_tight_vram(budget)
	initial := qwen4_mtp_vk_initial_capacity(max_seq, 0, budget)
	kv_rows := qwen4_mtp_kv_prefill_rows(budget)
	reserve_experts := 0 if tight else resident_experts
	gpu_moe := reserve_experts > 0
	bank := qwen4_mtp_gpu_bank_layout(dims, qwen4_mtp_expert_dtypes(block), reserve_experts, 0)
	fixed := qwen4_mtp_vk_fixed_device_bytes(dims, block, initial, gpu_moe, kv_rows, gpu_moe, paged = initial < max_seq)
	return fixed + bank.bytes, mtp_cache_sizes(dims, initial, initial < max_seq)[2], .None
}

@(private)
QWEN4_MTP_VK_DUMMY_BYTES :: u64(256)

// QWEN4_MTP_VK_ARGMAX_LANES and QWEN4_MTP_VK_ARGMAX_PER_THREAD mirror LANES
// and PER_THREAD in `argmax.bento`: one argmax workgroup covers
// LANES * PER_THREAD logits and writes one 8-byte [ordered key, index]
// partial, so the host finishes over ceil(count/1024) partials instead of
// scanning the uncached logits buffer.
@(private)
QWEN4_MTP_VK_ARGMAX_LANES :: 256

@(private)
QWEN4_MTP_VK_ARGMAX_PER_THREAD :: 4

// Qwen4_Mtp_Vk_Error is the closed set of MTP executor failures.
Qwen4_Mtp_Vk_Error :: enum {
	None,
	Invalid_Argument,
	Unsupported_Device,
	Unsupported_Weights,
	Out_Of_Memory,
	Position_Overflow,
	Shortlist_Invalid,
	Non_Finite_Logits,
	Descriptor_Cache_Full,
	Vulkan,
}

// Qwen4_Mtp_Vk_Options configures a drafter.
//
// `ctx` borrows an existing Vulkan context; its handles are copied and the
// caller keeps ownership. Without it a private context is created and destroyed
// with the state. `shared_output` borrows an `output.weight` buffer of stored rows
// (vocab x width) already resident in that context. Without it the head is
// uploaded and owned here. `shortlist_capacity` bounds the shortlist length
// (default: the vocabulary size). `router_mode` enables optional Q8_0 routing
// for the legacy Q5_K host-expert drafter with an F32 router.
Qwen4_Mtp_Vk_Options :: struct {
	ctx:                ^vk.Compute_Context,
	shared_output:      ^vk.Buffer,
	shared_fitq_output: ^Qwen4_Vk_Fitq_Ref,
	// initial_capacity bounds the first physical cache size; zero selects
	// the trunk's initial window. The drafter grows to `max_seq` on demand.
	initial_capacity:   int,
	kv_paged:           bool,
	// vram_budget optionally supplies the executor's VRAM budget (bytes) so
	// tight budgets (< 5 GiB) use compact KV and batched KV prefill scratch.
	vram_budget:        u64,
	// vram_reserve holds bytes the caller has not allocated yet (for example
	// lazy prefill batch buffers) so the MTP expert bank leaves room for them.
	vram_reserve:       u64,
	shortlist_capacity: int,
	router_mode:        Qwen4_Router_Mode,
	gpu:                Qwen4_Mtp_Gpu_Options,
}

// Qwen4_Mtp_Vk_Result is one draft step. `h_nextn` is the four-stream residual
// after the block (the next step's trunk input), flattened. `logits` holds the
// full vocabulary, or one value per shortlist entry in shortlist mode, where
// `logits[i]` belongs to `shortlist_ids[i]`. `draft_token` is the greedy argmax:
// the vocabulary token id, mapped through `shortlist_ids` in shortlist mode.
// `argmax_index` indexes the logits vector that was computed (the vocabulary
// in full mode, the shortlist position otherwise) and `argmax_value` is the
// logit at that index; both come from the GPU argmax partials, never from a
// host scan of the logits. In `qwen4_mtp_vk_forward_step` the slices alias
// mapped device memory and are valid until the next step on the same state;
// in `qwen4_mtp_vk_step` they alias the caller's output slices, or are nil
// when the caller did not request them.
Qwen4_Mtp_Vk_Result :: struct {
	h_nextn:       []f32,
	logits:        []f32,
	draft_token:   i32,
	argmax_index:  int,
	argmax_value:  f32,
	draft_prob:    f32,
}

@(private)
Qwen4_Mtp_Vk_Dims :: struct {
	width:         int,
	streams:       int,
	hidden:        int,
	low_rank:      int,
	n_heads:       int,
	n_kv:          int,
	head_dim:      int,
	kv_dim:        int,
	rope_dim:      int,
	idx_heads:     int,
	idx_dim:       int,
	top_k:         int,
	kpool:         int,
	vocab:         int,
	experts:       int,
	top_k_experts: int,
	ff:            int,
	shared_ff:     int,
	layer:         int,
	freq_base:     f32,
	eps:           f32,
}

@(private)
Qwen4_Mtp_Vk_Pipelines :: struct {
	gemv:      [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	gemv_m_q4: vk.Compute_Pipeline,
	gemv_m_q5: vk.Compute_Pipeline,
	route:     vk.Compute_Pipeline,
	hc:        vk.Compute_Pipeline,
	hc_fused:  vk.Compute_Pipeline,
	qsa:       vk.Compute_Pipeline,
	qsa_score:  vk.Compute_Pipeline,
	qsa_select: vk.Compute_Pipeline,
	qsa_split:  vk.Compute_Pipeline,
	swiglu:    vk.Compute_Pipeline,
	combine:   vk.Compute_Pipeline,
	shortlist: vk.Compute_Pipeline,
	argmax:    vk.Compute_Pipeline,
}

// QWEN4_MTP_KV_PREFILL_ROWS bounds one batched MTP KV prefill chunk: the
// token-major scratch of `Qwen4_Mtp_Kv_Batch` is sized for it.
QWEN4_MTP_KV_PREFILL_ROWS :: 64

// Qwen4_Mtp_Kv_Batch runs the MTP KV prefill over a chunk of tokens at once:
// grouped GEMMs for the projections and token-axis HC, input and QSA
// dispatches, instead of about twelve single-row dispatches per token.
@(private)
Qwen4_Mtp_Kv_Batch :: struct {
	ready:         bool,
	rows:          int,
	gemm:          [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	hc_norm:       vk.Compute_Pipeline,
	x_in:          vk.Buffer,
	res:           vk.Buffer,
	normed:        vk.Buffer,
	normed_down:   vk.Buffer,
	raw:           vk.Buffer,
	proj:          vk.Buffer,
	ones:          vk.Buffer,
	gate:          vk.Buffer,
	mixed:         vk.Buffer,
	query:         vk.Buffer,
	key:           vk.Buffer,
	value:         vk.Buffer,
	index_query:   vk.Buffer,
}

@(private)
Qwen4_Mtp_Vk_Buffers :: struct {
	// Dense weights, device-local, tail padded.
	eh_proj:      vk.Buffer,
	attn_q:       vk.Buffer,
	attn_k:       vk.Buffer,
	attn_v:       vk.Buffer,
	attn_out:     vk.Buffer,
	idx_q:        vk.Buffer,
	idx_k:        vk.Buffer,
	hc_attn_down: vk.Buffer,
	hc_attn_up:   vk.Buffer,
	hc_ffn_down:  vk.Buffer,
	hc_ffn_up:    vk.Buffer,
	hc_head_down: vk.Buffer,
	hc_head_up:   vk.Buffer,
	sh_gate:      vk.Buffer,
	sh_up:        vk.Buffer,
	sh_down:      vk.Buffer,
	router:       vk.Buffer,
	router_logits: vk.Buffer,
	router_ids:   vk.Buffer,
	router_weights: vk.Buffer,
	output:       vk.Buffer,
	norm_hc_attn:   vk.Buffer,
	norm_hc_ffn:    vk.Buffer,
	norm_hc_head:   vk.Buffer,
	norm_attn_q:  vk.Buffer,
	norm_attn_k:  vk.Buffer,
	norm_idx_q:   vk.Buffer,
	norm_idx_k:   vk.Buffer,
	// Caches, indexed by absolute position. `kv_kinds` selects their memory.
	k_cache:      vk.Buffer,
	v_cache:      vk.Buffer,
	index_keys:   vk.Buffer,
	pool_keys:    vk.Buffer,
	pool_scores:  vk.Buffer,
	token_list:   vk.Buffer,
	// The upload staging chunk. It is destroyed at the end of init and is zero
	// in every ready state; only the host-crossing activations below stay
	// host-visible in steady state.
	staging:      vk.Buffer,
	// Host-visible activations: the host writes `x_in`, `gate_scalar`,
	// `cpu_partial` and `shortlist_ids`, and reads `mixed_ffn` between the two
	// submissions (its `mixed_ffn_readback` mirror in hybrid mode, where
	// `mixed_ffn` itself stays device-local for the GPU experts). `res`,
	// `logits` and `argmax_partials` are read after the second submission
	// only as described on `qwen4_mtp_vk_step`. Every other
	// activation is device-local and never crosses to the host.
	x_in:         vk.Buffer,
	res:          vk.Buffer,
	ones:         vk.Buffer,
	dummy:        vk.Buffer,
	normed_attn:  vk.Buffer,
	normed_ffn:   vk.Buffer,
	normed_head:  vk.Buffer,
	normed_down:  vk.Buffer,
	raw_attn:     vk.Buffer,
	raw_ffn:      vk.Buffer,
	raw_head:     vk.Buffer,
	proj_attn:    vk.Buffer,
	proj_ffn:     vk.Buffer,
	proj_head:    vk.Buffer,
	gate_attn:    vk.Buffer,
	gate_ffn:     vk.Buffer,
	gate_head:    vk.Buffer,
	mixed_attn:   vk.Buffer,
	mixed_ffn:    vk.Buffer,
	mixed_ffn_readback: vk.Buffer,
	head_vec:     vk.Buffer,
	query:        vk.Buffer,
	key:          vk.Buffer,
	value:        vk.Buffer,
	index_query:  vk.Buffer,
	attn_context: vk.Buffer,
	attn_layer:   vk.Buffer,
	ffn_layer:    vk.Buffer,
	sh_gate_out:  vk.Buffer,
	sh_up_out:    vk.Buffer,
	sh_act:       vk.Buffer,
	sh_out:       vk.Buffer,
	cpu_partial:  vk.Buffer,
	gate_scalar:  vk.Buffer,
	shortlist_ids: vk.Buffer,
	logits:       vk.Buffer,
	// One 8-byte [ordered key, index] partial per argmax workgroup, written
	// by `lfm3_argmax.comp` at the end of S2. Persistently mapped and
	// host-coherent, so the greedy finish reads only these partials (at most
	// the vocabulary's worth: 1944 bytes at 248K) instead of the logits.
	argmax_partials: vk.Buffer,
}

// Qwen4_Mtp_Vk_State is one block-40 drafter: device buffers, KV and indexer
// caches, router, host routed-expert scratch, and position cursor.
// It borrows the GGUF mapping through its weights, which must outlive it.
Qwen4_Mtp_Vk_State :: struct {
	allocator:          mem.Allocator,
	kv_batch:           Qwen4_Mtp_Kv_Batch,
	// Keeps the per-token KV prefill (`TERNSHIFT_QWEN4_MTP_KV_PER_TOKEN=1`).
	kv_batch_disabled:  bool,
	ctx:                vk.Compute_Context,
	ctx_owned:          bool,
	// Borrowed executor LoRA runtime (or a test runtime). It is nil when no
	// adapter is attached; the spec executor clears it on adapter swaps only
	// after queues are drained.
	lora:               ^Qwen4_Vk_LoRA_Runtime,
	// Adapter identity that produced the MTP KV/indexer cache. A populated
	// cache rejects a changed runtime or generation until `qwen4_mtp_vk_reset`.
	lora_cache_runtime:    ^Qwen4_Vk_LoRA_Runtime,
	lora_cache_generation: u64,
	ready:              bool,
	output_owned:       bool,
	output_dtype:       tensor.DType,
	dims:               Qwen4_Mtp_Vk_Dims,
	block:              Qwen4_Block_Weights,
	hnorm_host:         []f32,
	enorm_host:         []f32,
	router_mode:        Qwen4_Router_Mode,
	router_quantized:   Qwen4_Router_Cpu_Quantized,
	router_scratch:     cpu.Scratch,
	gpu:                Qwen4_Mtp_Gpu_State,
	fitq:               Qwen4_Mtp_Vk_Fitq,
	shared_gate_inp:    []f32,
	pipes:              Qwen4_Mtp_Vk_Pipelines,
	bufs:               Qwen4_Mtp_Vk_Buffers,
	owned:              [dynamic]vk.Buffer,
	submit:             vk.Command_Resources,
	// Second slot for hybrid drafts: combine, LM head and argmax are recorded
	// here while `submit` still runs the resident hits and shared expert.
	submit_post:        vk.Command_Resources,
	kv_prefill_budget:  vk.Submit_Budget,
	prefill_skipped:    bool,
	kv_prefill_timing:  vk.Submission_Sample,
	arena:              vk.Descriptor_Arena,
	sets:               [dynamic]Qwen4_Mtp_Vk_Set,
	moe:                Qwen4_Moe_Cpu_Scratch,
	route_ids:          [QWEN4_MTP_VK_MAX_TOP_K]i32,
	route_weights:      [QWEN4_MTP_VK_MAX_TOP_K]f32,
	route_logits:       [QWEN4_MTP_VK_MAX_EXPERTS]f32,
	route_refs:         [QWEN4_MTP_VK_MAX_TOP_K]Qwen4_Moe_Cpu_Expert_Ref,
	// max_seq is the logical ceiling (the largest position the drafter may
	// address); capacity is the physical cache size, which starts at the
	// trunk's initial window and doubles on demand like the trunk's.
	max_seq:            int,
	capacity:           int,
	// owner_executor is the trunk that drives this drafter's prefill hook on
	// the shared device; cache growth drains its pending work first. Set by
	// qwen4_vk_spec_init; nil for a standalone drafter.
	owner_executor:     ^Qwen4_Vk_Hybrid_Executor,
	kv_paged:           bool,
	// kv_kinds is the memory of each buffer of `mtp_cache_buffers`.
	kv_kinds:           [4]vk.Buffer_Kind,
	kv_pages:           [dynamic]vk.Buffer,
	pos:                int,
	drafts:             u64,
	shortlist_capacity: int,
	vram_device_bytes:  u64,
	vram_host_bytes:    u64,
	err:                Qwen4_Mtp_Vk_Error,
	vk_error:           vk.Vk_Error,
}

// Shared layout of qwen4_hc.comp (operation) and qwen4_hc_fused.comp (mode).
@(private)
Qwen4_Mtp_Vk_HC_Params :: struct #packed {
	op:       u32,
	streams:  u32,
	width:    u32,
	low_rank: u32,
	eps:      f32,
}

@(private)
Qwen4_Mtp_Vk_QSA_Params :: Qwen4_Vk_Hybrid_Qsa_Params

@(private)
Qwen4_Mtp_Vk_Swiglu_Params :: struct #packed {
	count: u32,
}

@(private)
Qwen4_Mtp_Vk_Combine_Params :: struct #packed {
	width:           u32,
	gpu_experts:     u32,
	has_cpu_partial: u32,
}

@(private)
Qwen4_Mtp_Vk_Shortlist_Params :: struct #packed {
	shortlist_len: u32,
	cols:          u32,
	reserved:      [4]u32,
}

// Layout of the partial argmax push constants.
@(private)
Qwen4_Mtp_Vk_Argmax_Params :: struct #packed {
	count:    u32,
	groups:   u32,
	stride:   u32,
	reserved: u32,
}

#assert(size_of(Qwen4_Mtp_Vk_HC_Params) == 20)
#assert(size_of(Qwen4_Mtp_Vk_Combine_Params) == 12)
#assert(size_of(Qwen4_Mtp_Vk_Shortlist_Params) == 24)
#assert(size_of(Qwen4_Mtp_Vk_Argmax_Params) == 16)

// Qwen4_Mtp_Vk_Bind is one storage binding by handle, offset and range.
// Qwen4_Mtp_Vk_Set is one cached descriptor set, found by its pipeline and the
// exact buffer windows it binds.
@(private)
Qwen4_Mtp_Vk_Set :: struct {
	pipe:  ^vk.Compute_Pipeline,
	count: int,
	binds: [QWEN4_MTP_VK_MAX_BINDINGS]Qwen4_Mtp_Vk_Bind,
	set:   vulkan.DescriptorSet,
}

@(private)
Qwen4_Mtp_Vk_Bind :: struct {
	buffer: vulkan.Buffer,
	offset: u64,
	range:  u64,
}

// qwen4_mtp_vk_error_string names a failure.
qwen4_mtp_vk_error_string :: proc(err: Qwen4_Mtp_Vk_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Invalid_Argument:
		return "invalid MTP Vulkan argument"
	case .Unsupported_Device:
		return "Vulkan device must support 64-lane subgroups and 1024-invocation workgroups"
	case .Unsupported_Weights:
		return "blk.40 weights are not in the dtypes or shapes the MTP Vulkan path supports"
	case .Out_Of_Memory:
		return "host allocation failed"
	case .Position_Overflow:
		return "MTP position exceeds the cache capacity"
	case .Shortlist_Invalid:
		return "shortlist exceeds its capacity or names a token outside the vocabulary"
	case .Non_Finite_Logits:
		return "MTP draft has no finite logits"
	case .Descriptor_Cache_Full:
		return "MTP descriptor set cache capacity exhausted"
	case .Vulkan:
		return "Vulkan operation failed"
	}
	return "unknown error"
}

// qwen4_mtp_vk_init loads the block-40 tensors into device buffers, creates the
// caches and activations for `max_seq` positions, and loads the kernels. `pool`
// sizes the host routed-expert workers and may be nil (single-threaded).
//
// On failure `state` is zeroed and everything acquired is released.
// After initialization, do not move `state`: FITQ buffer ranges point into it.
qwen4_mtp_vk_init :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	weights: ^Qwen4_Mtp_Weights,
	max_seq: int,
	pool: ^tensor.Thread_Pool,
	options := Qwen4_Mtp_Vk_Options{},
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Qwen4_Mtp_Vk_Error) {
	if state == nil || weights == nil || max_seq <= 0 {
		return .Invalid_Argument
	}
	state^ = {}
	dims, dims_err := qwen4_mtp_vk_dims(&weights.cfg)
	if dims_err != .None {
		return dims_err
	}

	built := state
	built.allocator = allocator
	built.kv_batch_disabled = os.get_env("TERNSHIFT_QWEN4_MTP_KV_PER_TOKEN", context.temp_allocator) != ""
	built.dims = dims
	built.block = weights.block
	built.output_dtype = .F32 if weights.is_fitq else weights.output.dtype
	built.fitq.enabled = weights.is_fitq
	built.max_seq = max_seq
	// Physical capacity starts at the trunk's initial window; the drafter
	// grows on demand (`qwen4_mtp_vk_ensure_capacity`) up to the ceiling.
	usage := vk.vram_usage()
	effective_budget := options.vram_budget > 0 ? options.vram_budget : usage.vram_hard_limit_bytes
	built.capacity = qwen4_mtp_vk_initial_capacity(max_seq, options.initial_capacity, effective_budget)
	built.kv_batch.rows = qwen4_mtp_kv_prefill_rows(effective_budget)
	if weights.block.ffn_gate_inp.dtype == .F32 && weights.block.nextn_eh_proj.dtype == .Q5_K &&
	   (options.router_mode == .Q8_0_GPU || options.router_mode == .Q8_0_Host) {
		built.router_mode = options.router_mode
	}
	built.shortlist_capacity = dims.vocab
	if options.shortlist_capacity > 0 {
		built.shortlist_capacity = options.shortlist_capacity
	}
	defer if err != .None {
		qwen4_mtp_vk_destroy(built, loc)
	}

	if options.ctx != nil {
		built.ctx = options.ctx^
		built.ctx.submission_owner = options.ctx
	} else {
		if vk_err := vk.vk_init(&built.ctx); vk_err != .None {
			built.vk_error = vk_err
			return .Vulkan
		}
		built.ctx_owned = true
	}
	if vk.inference_device_issue(&built.ctx.caps) != "" {
		return .Unsupported_Device
	}
	if weights.is_fitq {
		if !qwen4_mtp_vk_fitq_block_supported(weights, dims) {
			return .Unsupported_Weights
		}
	} else if !qwen4_mtp_vk_block_supported(&built.block, dims) || !qwen4_mtp_projection_ok(weights.output) ||
		weights.output.rows != dims.vocab || weights.output.cols != dims.width {
		return .Unsupported_Weights
	}
	kinds := qwen4_kv_cache_kinds(&built.ctx)
	built.kv_kinds = {kinds[.K], kinds[.V], kinds[.Index_Raw], kinds[.Index_Pool]}
	built.kv_paged = options.kv_paged && built.ctx.caps.sparse_buffers && built.capacity < max_seq
	for size in mtp_cache_sizes(dims, max_seq, true) {
		if size > u64(built.ctx.caps.max_storage_buffer_range) {
			built.kv_paged = false
		}
	}
	if weights.is_fitq {
		if options.gpu.resident_experts < 0 {
			return .Invalid_Argument
		}
		built.gpu.bank.count = min(max(options.gpu.resident_experts, 0), dims.experts)
		built.gpu.active = dims.top_k_experts
		built.gpu.persist = options.gpu.persist_heat
	} else if gpu_err := qwen4_mtp_gpu_configure(built, options.gpu); gpu_err != .None {
		return gpu_err
	}
	if !weights.is_fitq && usage.vram_hard_limit_bytes > 0 && built.gpu.active > 0 {
		BANK_HEADROOM_BYTES :: u64(16 << 20)
		remaining := vk.vram_remaining(usage)
		reserve := options.vram_reserve + BANK_HEADROOM_BYTES
		if reserve >= remaining {
			remaining = 0
		} else {
			remaining -= reserve
		}
		fixed_with_kv := qwen4_mtp_vk_fixed_device_bytes(dims, &built.block, built.capacity, true, built.kv_batch.rows, true, paged = built.kv_paged, kinds = built.kv_kinds)
		if remaining < fixed_with_kv {
			built.kv_batch.rows = 0
		}
		fixed := qwen4_mtp_vk_fixed_device_bytes(dims, &built.block, built.capacity, true, built.kv_batch.rows, true, paged = built.kv_paged, kinds = built.kv_kinds)
		if remaining <= fixed {
			built.gpu = {}
			built.kv_batch.rows = 0
		} else {
			fitted := qwen4_mtp_gpu_fit_bank(
				dims,
				built.gpu.project_dtypes,
				built.gpu.bank.count,
				u64(built.ctx.caps.max_storage_buffer_range),
				remaining - fixed,
			)
			if fitted.count == 0 {
				built.gpu = {}
				built.kv_batch.rows = 0
			} else {
				built.gpu.bank = fitted
				if built.gpu.active < dims.top_k_experts {
					built.gpu.active = min(built.gpu.active, fitted.count)
				}
			}
		}
	}
	built.owned = make([dynamic]vk.Buffer, 0, 96, allocator, loc)
	built.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, QWEN4_MTP_VK_MAX_SETS, allocator, loc)

	if load_err := qwen4_mtp_vk_load_pipelines(built); load_err != .None {
		return load_err
	}
	if upload_err := qwen4_mtp_vk_upload(built, weights, options); upload_err != .None {
		return upload_err
	}
	if alloc_err := qwen4_mtp_vk_allocate(built, pool, loc); alloc_err != .None {
		return alloc_err
	}
	built.submit.phase = .MTP
	built.submit_post.phase = .MTP
	last_result := built.ctx.last_result
	built.kv_prefill_timing.queries, _ = vk.create_timestamp_queries(&built.ctx, 2)
	built.ctx.last_result = last_result
	built.ready = true
	return .None
}

// qwen4_mtp_vk_destroy releases every buffer, pipeline and host scratch the
// state owns, and the private context if it created one. Safe on a zeroed state.
qwen4_mtp_vk_destroy :: proc(state: ^Qwen4_Mtp_Vk_State, loc := #caller_location) {
	if state == nil || vk.submission_wait_failed(&state.ctx) {
		return
	}
	if state.ctx.device != nil {
		qwen4_mtp_gpu_save_heat(state)
		residency_sync_destroy(&state.gpu.heat_sync)
		qwen4_mtp_vk_fitq_destroy(state)
		_ = vk.destroy_command_resources(&state.ctx, &state.submit_post)
		_ = vk.destroy_command_resources(&state.ctx, &state.submit)
		vk.destroy_timestamp_queries(&state.ctx, &state.kv_prefill_timing.queries)
		vk.descriptor_arena_destroy(&state.ctx, &state.arena)
		for &buffer in state.owned {
			vk.destroy_buffer(&state.ctx, &buffer)
		}
		if state.kv_paged {
			for buffer in mtp_cache_buffers(state) {
				vk.destroy_buffer(&state.ctx, buffer)
			}
			for &page in state.kv_pages {
				vk.free_backing(&state.ctx, &page)
			}
		}
		for &pipe in state.pipes.gemv {
			vk.destroy_compute_pipeline(&state.ctx, &pipe)
		}
		for &pipe in state.gpu.project {
			vk.destroy_compute_pipeline(&state.ctx, &pipe)
		}
		pipelines := [?]^vk.Compute_Pipeline{
			&state.pipes.gemv_m_q4,
			&state.pipes.gemv_m_q5,
			&state.pipes.route,
			&state.pipes.hc,
			&state.pipes.hc_fused,
			&state.pipes.qsa,
			&state.pipes.qsa_score,
			&state.pipes.qsa_select,
			&state.pipes.qsa_split,
			&state.pipes.swiglu,
			&state.pipes.combine,
			&state.pipes.shortlist,
			&state.pipes.argmax,
			&state.gpu.input_pipe,
			&state.gpu.route_pipe,
			&state.gpu.finish_pipe,
		}
		for pipe in pipelines {
			vk.destroy_compute_pipeline(&state.ctx, pipe)
		}
		for &pipe in state.kv_batch.gemm {
			vk.destroy_compute_pipeline(&state.ctx, &pipe)
		}
		vk.destroy_compute_pipeline(&state.ctx, &state.kv_batch.hc_norm)
	}
	if state.moe.allocator.procedure != nil {
		qwen4_moe_cpu_scratch_destroy(&state.moe, loc)
	}
	qwen4_router_cpu_quantized_destroy(&state.router_quantized)
	cpu.scratch_destroy(&state.router_scratch)
	residency_profile_destroy(&state.gpu.heat)
	delete(state.gpu.heat_path, state.allocator)
	delete(state.owned)
	delete(state.kv_pages)
	delete(state.sets)
	if state.ctx.device != nil && state.ctx_owned {
		vk.vk_destroy(&state.ctx)
	}
	state^ = {}
}

// qwen4_mtp_vk_reset clears the cursor. Cache contents are overwritten by the
// next draft, so nothing is zeroed.
qwen4_mtp_vk_reset :: proc(state: ^Qwen4_Mtp_Vk_State) {
	if state != nil {
		state.pos = 0
		state.kv_prefill_budget = {}
		state.prefill_skipped = false
		state.lora_cache_runtime = nil
		state.lora_cache_generation = 0
	}
}

// qwen4_mtp_vk_rewind moves the cursor back to `pos`, which discards the rejected
// draft suffix after speculative verification. It returns false and changes
// nothing when `pos` is outside `0..=state.pos`.
qwen4_mtp_vk_rewind :: proc(state: ^Qwen4_Mtp_Vk_State, pos: int) -> bool {
	if state == nil || !state.ready || pos < 0 || pos > state.pos {
		return false
	}
	state.pos = pos
	return true
}

// qwen4_mtp_vk_build_shortlist fills `dst` with a deterministic shortlist: the
// distinct recent tokens (newest first), then the lowest vocabulary ids in order,
// until `dst` is full. It returns how many ids were written; pass `dst[:n]`.
qwen4_mtp_vk_build_shortlist :: proc(dst: []u32, recent: []i32, vocab: int) -> int {
	count := 0
	if vocab <= 0 {
		return 0
	}
	for index := len(recent) - 1; index >= 0 && count < len(dst); index -= 1 {
		token := recent[index]
		if token < 0 || int(token) >= vocab || qwen4_mtp_vk_contains(dst[:count], u32(token)) {
			continue
		}
		dst[count] = u32(token)
		count += 1
	}
	recent_count := count
	for id in 0 ..< vocab {
		if count >= len(dst) {
			break
		}
		if !qwen4_mtp_vk_contains(dst[:recent_count], u32(id)) {
			dst[count] = u32(id)
			count += 1
		}
	}
	return count
}

// qwen4_mtp_vk_forward_step runs one draft: nextn fusion of the trunk state with
// the embedding of the current input token, the block, and the head.
//
// An empty `shortlist_ids` selects the exact full-vocabulary head. A non-empty
// shortlist computes only those rows, and `draft_token` is the entry with the
// largest logit. `h_nextn` is the residual after the block, before the head
// mixer, which is what the next step consumes. The result slices alias mapped
// device memory: forming them reads no device bytes, and `draft_token` comes
// from the GPU argmax partials written at the end of the second submission, so
// no host scan of the logits happens here either. Callers that only need the
// greedy token should prefer `qwen4_mtp_vk_step` with nil output slices.
qwen4_mtp_vk_forward_step :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	pool: ^tensor.Thread_Pool,
	h_trunk, next_embedding: []f32,
	shortlist_ids: []u32 = nil,
) -> (result: Qwen4_Mtp_Vk_Result, err: Qwen4_Mtp_Vk_Error) {
	result, err = qwen4_mtp_vk_run_step(state, pool, h_trunk, next_embedding, shortlist_ids, nil, nil)
	if err != .None {
		return {}, err
	}
	// Slice headers only: the mapped bytes themselves are untouched until the
	// caller reads them, and remain valid until the next step on this state.
	result.h_nextn = mtp_host_f32(state.bufs.res, state.dims.hidden)
	if len(shortlist_ids) == 0 {
		result.logits = mtp_host_f32(state.bufs.logits, state.dims.vocab)
	} else {
		result.logits = mtp_host_f32(state.bufs.logits, len(shortlist_ids))
	}
	return result, .None
}

// qwen4_mtp_vk_step runs one draft like `qwen4_mtp_vk_forward_step`, copying
// device outputs only into the caller slices that are explicitly requested.
//
// The fast greedy path passes `logits_out == nil` and `h_nextn_out == nil`:
// the step then reads only the 8-byte argmax partials (one per workgroup) the
// GPU wrote into mapped memory at the end of the second submission, and never
// touches the uncached logits buffer or the residual buffer from the host, so
// `h_nextn` stays resident in VRAM for an optional chained draft. In shortlist
// mode the returned `draft_token` is `shortlist_ids[argmax_index]`.
//
// A non-nil `logits_out` must hold exactly one value per computed logit (the
// vocabulary in full mode, one per shortlist entry otherwise) and receives a
// copy of the logits, for parity checks and probabilistic rejection sampling.
// A non-nil `h_nextn_out` must hold the flattened residual (`hidden` floats)
// and receives a copy of it. The returned slices alias these caller buffers.
qwen4_mtp_vk_step :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	pool: ^tensor.Thread_Pool,
	h_trunk, next_embedding: []f32,
	logits_out: []f32 = nil,
	h_nextn_out: []f32 = nil,
	shortlist_ids: []u32 = nil,
) -> (result: Qwen4_Mtp_Vk_Result, err: Qwen4_Mtp_Vk_Error) {
	return qwen4_mtp_vk_run_step(state, pool, h_trunk, next_embedding, shortlist_ids, logits_out, h_nextn_out)
}

// qwen4_mtp_vk_run_step is the shared core of both entry points above. The
// output slices are copied only when non-nil; a nil slice leaves the matching
// mapped buffer unread by the host after the second submission.
@(private)
qwen4_mtp_vk_run_step :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	pool: ^tensor.Thread_Pool,
	h_trunk, next_embedding: []f32,
	shortlist_ids: []u32,
	logits_out: []f32,
	h_nextn_out: []f32,
	reuse_hidden := false,
	packed_embedding: []u8 = nil,
	catchup_h: []f32 = nil,
	catchup_tokens: []i32 = nil,
	token_embd: Tensor_View = {},
	skip_argmax := false,
	reuse_shortlist := false,
) -> (result: Qwen4_Mtp_Vk_Result, err: Qwen4_Mtp_Vk_Error) {
	tracy.zone("qwen4.mtp_step", state != nil ? Maybe(u64)(u64(state.pos+len(catchup_tokens))) : nil)
	if state == nil || !state.ready || (skip_argmax && logits_out == nil) {
		return {}, .Invalid_Argument
	}
	defer vk.mem_sample(&state.ctx)
	dims := state.dims
	if (packed_embedding == nil && len(next_embedding) != dims.width) ||
	   (packed_embedding != nil && (state.gpu.active == 0 || len(packed_embedding) != tensor.dtype_byte_size(.IQ4_NL, dims.width))) ||
	   (reuse_hidden && (state.gpu.active == 0 || state.pos == 0)) ||
	   (!reuse_hidden && len(h_trunk) != dims.hidden) {
		return {}, .Invalid_Argument
	}
	catchup_count := len(catchup_tokens)
	if catchup_count > 0 && (state.gpu.active == 0 || reuse_hidden || catchup_count >= QWEN4_MTP_KV_BATCH_MAX ||
	   len(catchup_h) < catchup_count*dims.hidden) {
		return {}, .Invalid_Argument
	}
	if state.pos+catchup_count >= state.capacity {
		return {}, .Position_Overflow
	}
	if len(shortlist_ids) > state.shortlist_capacity {
		return {}, .Shortlist_Invalid
	}
	for id in shortlist_ids {
		if int(id) >= dims.vocab {
			return {}, .Shortlist_Invalid
		}
	}
	logit_count := dims.vocab
	if len(shortlist_ids) > 0 {
		logit_count = len(shortlist_ids) * quant.FITQ_TILE_SIDE if state.fitq.enabled else len(shortlist_ids)
	}
	if logits_out != nil && len(logits_out) != logit_count {
		return {}, .Invalid_Argument
	}
	if h_nextn_out != nil && len(h_nextn_out) != dims.hidden {
		return {}, .Invalid_Argument
	}
	if !qwen4_mtp_vk_lora_cache_begin(state) ||
	   !qwen4_mtp_vk_lora_eh_preflight(state, dims.streams) ||
	   !qwen4_mtp_vk_lora_head_preflight(state, len(shortlist_ids)) {
		return {}, .Invalid_Argument
	}

	state.err = .None
	b := &state.bufs
	width := dims.width
	streams := dims.streams
	hidden := dims.hidden
	low_rank := dims.low_rank
	gpu := &state.gpu
	gpu_moe := gpu.active > 0

	cmd, cmd_err := vk.cmd_begin_reuse(&state.ctx, &state.submit)
	if cmd_err != .None {
		return {}, qwen4_mtp_vk_fail(state, cmd_err)
	}
	if catchup_count > 0 {
		// Stage catch-up h_rows and packed embeddings in slots 1..catchup_count
		// of gpu.raw_input (slot 0 stays reserved for draft step 0 below).
		slot_stride := hidden + width
		raw := mtp_host_f32(gpu.raw_input, (catchup_count+1)*slot_stride)
		for i in 0 ..< catchup_count {
			base := (i+1)*slot_stride
			copy(raw[base:][:hidden], catchup_h[i*hidden:][:hidden])
			staged := false
			if state.fitq.enabled {
				qwen4_fitq_embed_row(state.fitq.token_embd, int(catchup_tokens[i]), width, raw[base+hidden:][:width])
				staged = true
			} else {
				staged = mtp_stage_embedding(raw[base+hidden:][:width], token_embd, catchup_tokens[i])
			}
			if !staged {
				vk.cmd_abandon_reuse(&cmd)
				return {}, .Invalid_Argument
			}
		}
		for i in 0 ..< catchup_count {
			base := u32((i+1)*slot_stride)
			qwen4_mtp_vk_record_kv_one(
				state, &cmd, state.pos+i,
				mtp_whole(gpu.raw_input), base,
				mtp_whole(gpu.raw_input), base+u32(hidden),
				!state.fitq.enabled && token_embd.dtype == .IQ4_NL,
				leading_barrier = false,
			)
		}
	}
	vk.cmd_trace_layer(&cmd, nil)
	pos := state.pos + catchup_count
	if gpu_moe {
		qwen4_mtp_gpu_record_input(state, &cmd, h_trunk, next_embedding, reuse_hidden, packed_embedding, leading_barrier = false)
	} else {
		x := mtp_host_f32(b.x_in, streams*2*width)
		cpu.rms_norm(x[:width], next_embedding, state.enorm_host, dims.eps)
		for stream in 1 ..< streams {
			copy(x[stream*2*width:][:width], x[:width])
		}
		sum_sq: f64
		for value in h_trunk[:hidden] {
			v := f64(value)
			sum_sq += v * v
		}
		scale := f32(1.0 / math.sqrt_f64(sum_sq/f64(hidden) + f64(dims.eps)))
		for stream in 0 ..< streams {
			dst := x[stream*2*width+width:][:width]
			src := h_trunk[stream*width:][:width]
			norm_w := state.hnorm_host[stream*width:][:width]
			for index in 0 ..< width {
				dst[index] = src[index] * scale * norm_w[index]
			}
		}
	}
	block := &state.block
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_eh(state, &cmd)
		mtp_barrier(&cmd)
		vk.cmd_trace_layer(&cmd, state.dims.layer)
		qwen4_mtp_vk_fitq_record_hc_premix(state, &cmd, true, false)
		mtp_barrier(&cmd)
		qwen4_mtp_vk_fitq_record_qsa_proj(state, &cmd, pos, false)
	} else {
		mtp_gemv_m(state, &cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(b.x_in), mtp_whole(b.res), width, 2*width, streams)
		mtp_eh_proj_lora(state, &cmd, b.x_in, b.res, streams)
		mtp_barrier(&cmd)
		vk.cmd_trace_layer(&cmd, state.dims.layer)
		mtp_hc_premix(state, &cmd, {block.hc_attn_down_inject.dtype, block.hc_attn_up.dtype}, b.norm_hc_attn, b.normed_attn, b.hc_attn_down, low_rank+streams, b.hc_attn_up, b.raw_attn, b.proj_attn, b.gate_attn, b.mixed_attn)
		mtp_barrier(&cmd)

		head_dim := dims.head_dim
		mtp_gemv(
			state,
			&cmd,
			block.attn_q.dtype,
			mtp_whole(b.attn_q),
			mtp_whole(b.mixed_attn),
			mtp_whole(b.query),
			2*dims.n_heads*head_dim,
			width,
			0,
		)
		mtp_gemv(state, &cmd, block.attn_k.dtype, mtp_whole(b.attn_k), mtp_whole(b.mixed_attn), mtp_whole(b.key), dims.kv_dim, width, 0)
		mtp_gemv(state, &cmd, block.attn_v.dtype, mtp_whole(b.attn_v), mtp_whole(b.mixed_attn), mtp_whole(b.value), dims.kv_dim, width, 0)
		mtp_gemv(state, &cmd, block.indexer_q_proj.dtype, mtp_whole(b.idx_q), mtp_whole(b.mixed_attn), mtp_whole(b.index_query), dims.idx_heads*dims.idx_dim, width, 0)
		mtp_gemv(state, &cmd, block.indexer_k_proj.dtype, mtp_whole(b.idx_k), mtp_whole(b.mixed_attn), mtp_whole(b.index_keys), dims.idx_dim, width, pos*dims.idx_dim)
	}
	mtp_barrier(&cmd)
	qsa := qwen4_mtp_vk_qsa_params(state, pos)
	mtp_qsa_dispatch(state, &cmd, &qsa, 0, u32(dims.n_heads+dims.n_kv), 1)
	mtp_barrier(&cmd)
	mtp_qsa_dispatch(state, &cmd, &qsa, 1, u32(dims.idx_heads+1), 1)
	mtp_barrier(&cmd)
	mtp_qsa_attention(state, &cmd, &qsa)
	mtp_barrier(&cmd)
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_dense(state, &cmd, state.fitq.attn_output, &b.attn_context, 0, &b.attn_layer, 0)
	} else {
		mtp_gemv(state, &cmd, block.attn_output.dtype, mtp_whole(b.attn_out), mtp_whole(b.attn_context), mtp_whole(b.attn_layer), width, dims.n_heads*dims.head_dim, 0)
	}
	mtp_barrier(&cmd)
	mtp_hc_post(state, &cmd, b.res, mtp_whole(b.attn_layer), mtp_part(b.raw_attn, u64(low_rank*size_of(f32)), u64(streams*size_of(f32))))
	mtp_barrier(&cmd)
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_hc_premix(state, &cmd, false, false)
	} else {
		mtp_hc_premix(state, &cmd, {block.hc_ffn_down_inject.dtype, block.hc_ffn_up.dtype}, b.norm_hc_ffn, b.normed_ffn, b.hc_ffn_down, low_rank+streams, b.hc_ffn_up, b.raw_ffn, b.proj_ffn, b.gate_ffn, b.mixed_ffn)
	}
	mtp_barrier(&cmd)
	hybrid := qwen4_mtp_hybrid(state)
	gpu_count := gpu.active
	cpu_experts := 0
	drafter_hits, drafter_misses: int
	when !tracy.ENABLED {
		_ = drafter_hits
		_ = drafter_misses
	}
	if gpu_moe && !hybrid {
		qwen4_mtp_gpu_record_route(state, &cmd)
		when tracy.ENABLED {
			drafter_hits = gpu.active
		}
	} else {
		if hybrid {
			mtp_copy_for_host(&cmd, b.mixed_ffn, b.mixed_ffn_readback, u64(width*size_of(f32)))
		}
		if hybrid || state.router_mode == .Q8_0_GPU {
			router_dtype := block.ffn_gate_inp.dtype if hybrid else tensor.DType.Q8_0
			mtp_gemv(state, &cmd, router_dtype, mtp_whole(b.router), mtp_whole(b.mixed_ffn), mtp_whole(b.router_logits), dims.experts, width, 0)
			mtp_barrier(&cmd)
			params := Qwen4_Vk_Hybrid_Route_Params{
				experts = u32(dims.experts),
				top_k = u32(dims.top_k_experts),
				renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR,
			}
			binds := [3]Qwen4_Mtp_Vk_Bind{mtp_whole(b.router_logits), mtp_whole(b.router_ids), mtp_whole(b.router_weights)}
			mtp_dispatch(state, &cmd, &state.pipes.route, binds[:], &params, size_of(params), 1, 1)
		}
		vk.cmd_barrier_host_read(&cmd)
		if submit_err := mtp_submit(state, &cmd); submit_err != .None {
			return {}, submit_err
		}
		route_err: Qwen4_Mtp_Vk_Error
		cpu_experts, route_err = qwen4_mtp_vk_host_route(state, pool)
		if route_err != .None {
			return {}, route_err
		}
		if !hybrid {
			// Without a resident bank the GPU has nothing to overlap with.
			if routed_err := qwen4_mtp_vk_host_routed(state, pool, cpu_experts); routed_err != .None {
				return {}, routed_err
			}
		}
		gpu_count = gpu.hits
		when tracy.ENABLED {
			if gpu_moe {
				drafter_hits = gpu.hits
				drafter_misses = cpu_experts
			}
		}
		cmd, cmd_err = vk.cmd_begin_reuse(&state.ctx, &state.submit)
		if cmd_err != .None {
			return {}, qwen4_mtp_vk_fail(state, cmd_err)
		}
		vk.cmd_trace_layer(&cmd, state.dims.layer)
	}
	if gpu_count > 0 {
		if state.fitq.enabled {
			qwen4_mtp_vk_fitq_record_experts(state, &cmd, gpu_count)
		} else {
			qwen4_mtp_gpu_record_experts(state, &cmd, gpu_count)
		}
	}

	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_dense(state, &cmd, state.fitq.sh_gate, &b.mixed_ffn, 0, &b.sh_gate_out, 0)
		mtp_barrier(&cmd)
		qwen4_mtp_vk_fitq_record_dense(state, &cmd, state.fitq.sh_up, &b.mixed_ffn, 0, &b.sh_up_out, 0)
		mtp_barrier(&cmd)
		mtp_swiglu(state, &cmd, mtp_whole(b.sh_gate_out), mtp_whole(b.sh_up_out), mtp_whole(b.sh_act), dims.shared_ff)
		mtp_barrier(&cmd)
		qwen4_mtp_vk_fitq_record_dense(state, &cmd, state.fitq.sh_down, &b.sh_act, 0, &b.sh_out, 0)
	} else {
		mtp_gemv(state, &cmd, block.ffn_gate_shexp.dtype, mtp_whole(b.sh_gate), mtp_whole(b.mixed_ffn), mtp_whole(b.sh_gate_out), dims.shared_ff, width, 0)
		mtp_gemv(state, &cmd, block.ffn_up_shexp.dtype, mtp_whole(b.sh_up), mtp_whole(b.mixed_ffn), mtp_whole(b.sh_up_out), dims.shared_ff, width, 0)
		mtp_barrier(&cmd)
		mtp_swiglu(state, &cmd, mtp_whole(b.sh_gate_out), mtp_whole(b.sh_up_out), mtp_whole(b.sh_act), dims.shared_ff)
		mtp_barrier(&cmd)
		mtp_gemv(state, &cmd, block.ffn_down_shexp.dtype, mtp_whole(b.sh_down), mtp_whole(b.sh_act), mtp_whole(b.sh_out), width, dims.shared_ff, 0)
	}
	split_hybrid := hybrid && cpu_experts > 0
	if split_hybrid {
		// Queue the resident hits and the shared expert now, without waiting:
		// the CPU misses run while the GPU computes them, and the rest of the
		// draft goes into the second slot, ordered behind this one on the queue.
		if state.err != .None {
			vk.cmd_abandon_reuse(&cmd)
			return {}, state.err
		}
		if submit_err := vk.cmd_end_and_submit_reuse(&state.ctx, &cmd, &state.submit); submit_err != .None {
			return {}, qwen4_mtp_vk_fail(state, submit_err)
		}
		cmd, cmd_err = vk.cmd_begin_reuse(&state.ctx, &state.submit_post)
		if cmd_err != .None {
			return {}, qwen4_mtp_vk_fail(state, cmd_err)
		}
		vk.cmd_trace_layer(&cmd, state.dims.layer)
	}
	mtp_barrier(&cmd)
	has_cpu_partial := !gpu_moe || split_hybrid
	combine_gpu_count := (1 if gpu_count > 0 else 0) if state.fitq.enabled else gpu_count
	combine := Qwen4_Mtp_Vk_Combine_Params{width = u32(width), gpu_experts = u32(combine_gpu_count), has_cpu_partial = u32(has_cpu_partial)}
	combine_binds := [6]Qwen4_Mtp_Vk_Bind{mtp_whole(b.dummy), mtp_whole(b.dummy), mtp_whole(b.sh_out), mtp_whole(b.gate_scalar), mtp_whole(b.cpu_partial), mtp_whole(b.ffn_layer)}
	if gpu_moe {
		combine_binds[0] = mtp_whole(gpu.outputs)
		combine_binds[1] = mtp_whole(b.ones) if state.fitq.enabled else mtp_whole(gpu.weights)
		if !has_cpu_partial {
			combine_binds[4] = mtp_whole(b.dummy)
		}
	}
	mtp_dispatch(
		state,
		&cmd,
		&state.pipes.combine,
		combine_binds[:],
		&combine,
		size_of(combine),
		u32((width+63)/64),
		1,
	)
	mtp_barrier(&cmd)
	mtp_hc_post(state, &cmd, b.res, mtp_whole(b.ffn_layer), mtp_part(b.raw_ffn, u64(low_rank*size_of(f32)), u64(streams*size_of(f32))))
	mtp_barrier(&cmd)
	vk.cmd_trace_layer(&cmd, nil)
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_hc_premix(state, &cmd, false, true)
	} else {
		mtp_hc_premix(state, &cmd, {block.nextn_hc_head_down.dtype, block.nextn_hc_head_up.dtype}, b.norm_hc_head, b.normed_head, b.hc_head_down, low_rank, b.hc_head_up, b.raw_head, b.proj_head, b.gate_head, b.head_vec, head = true)
	}
	mtp_barrier(&cmd)

	// The LM head, exact over the full vocabulary or over the shortlist.
	shortlist_len := len(shortlist_ids)
	if state.fitq.enabled {
		if shortlist_len > 0 && vk.fitq_gemv_shortlist_supported(state.fitq.output.code) {
			if !reuse_shortlist {
				copy(mtp_host_u32(b.shortlist_ids, shortlist_len), shortlist_ids)
			}
			logit_count = shortlist_len * quant.FITQ_TILE_SIDE
			qwen4_mtp_vk_fitq_record_head(state, &cmd, shortlist_len)
		} else {
			shortlist_len = 0
			logit_count = dims.vocab
			qwen4_mtp_vk_fitq_record_head(state, &cmd, 0)
		}
	} else if shortlist_len == 0 {
		mtp_gemv(state, &cmd, state.output_dtype, mtp_whole(b.output), mtp_whole(b.head_vec), mtp_whole(b.logits), dims.vocab, width, 0)
	} else {
		if !reuse_shortlist {
			copy(mtp_host_u32(b.shortlist_ids, shortlist_len), shortlist_ids)
		}
		params := Qwen4_Mtp_Vk_Shortlist_Params{shortlist_len = u32(shortlist_len), cols = u32(width)}
		shortlist_binds := [4]Qwen4_Mtp_Vk_Bind{mtp_whole(b.output), mtp_whole(b.head_vec), mtp_whole(b.logits), mtp_whole(b.shortlist_ids)}
		qwen4_trace_matrix(&cmd, state.output_dtype, shortlist_len, width, 1)
		mtp_dispatch(
			state,
			&cmd,
			&state.pipes.shortlist,
			shortlist_binds[:],
			&params,
			size_of(params),
			u32((shortlist_len+QWEN4_MTP_VK_ROWS_PER_LANE-1)/QWEN4_MTP_VK_ROWS_PER_LANE),
			1,
		)
	}
	if !qwen4_mtp_vk_lora_apply_output(state, &cmd, shortlist_len) {
		vk.cmd_abandon_reuse(&cmd)
		return {}, state.err
	}
	if !skip_argmax {
		mtp_barrier(&cmd)
		mtp_argmax_dispatch(state, &cmd, logit_count)
		if gpu_moe {
			mtp_barrier(&cmd)
			finish := Qwen4_Mtp_Gpu_Finish_Params{
				groups = u32(qwen4_mtp_vk_argmax_groups(logit_count)),
				logit_count = u32(logit_count),
			}
			binds := [3]Qwen4_Mtp_Vk_Bind{mtp_whole(b.logits), mtp_whole(b.argmax_partials), mtp_whole(gpu.winner)}
			mtp_dispatch(state, &cmd, &gpu.finish_pipe, binds[:], &finish, size_of(finish), 1, 1)
		}
	}
	vk.cmd_barrier_host_read(&cmd)
	if split_hybrid {
		if submit_err := mtp_submit_hybrid_post(state, &cmd, pool, cpu_experts); submit_err != .None {
			return {}, submit_err
		}
	} else if submit_err := mtp_submit(state, &cmd); submit_err != .None {
		return {}, submit_err
	}

	if skip_argmax {
		if gpu_moe && mtp_host_u32(gpu.heat_buffer, dims.experts+1)[dims.experts] != 0 {
			return {}, .Non_Finite_Logits
		}
		result = Qwen4_Mtp_Vk_Result{
			draft_token  = -1,
			argmax_index = -1,
			draft_prob   = 1.0,
		}
	} else {
		partials: []u32
		draft_prob: f32 = 1.0
		if gpu_moe {
			if mtp_host_u32(gpu.heat_buffer, dims.experts+1)[dims.experts] != 0 {
				return {}, .Non_Finite_Logits
			}
			winner := mtp_host_u32(gpu.winner, 4)
			partials = winner[:2]
			draft_prob = transmute(f32)winner[2]
		} else {
			partials = mtp_host_u32(b.argmax_partials, qwen4_mtp_vk_argmax_groups(logit_count)*2)
		}
		argmax_index, argmax_value := qwen4_argmax_partials(partials)
		if argmax_index < 0 {
			fmt.eprintfln("Qwen4 MTP draft has no finite logits. position=%d logits=%d shortlist=%d", pos, logit_count, shortlist_len)
			return {}, .Non_Finite_Logits
		}
		draft_token := argmax_index
		if shortlist_len > 0 {
			if state.fitq.enabled {
				draft_token = i32(shortlist_ids[argmax_index / quant.FITQ_TILE_SIDE]*quant.FITQ_TILE_SIDE + u32(argmax_index % quant.FITQ_TILE_SIDE))
			} else {
				draft_token = i32(shortlist_ids[argmax_index])
			}
		}
		result = Qwen4_Mtp_Vk_Result{
			draft_token  = draft_token,
			argmax_index = int(argmax_index),
			argmax_value = argmax_value,
			draft_prob   = draft_prob,
		}
	}
	if logits_out != nil {
		copy(logits_out, mtp_host_f32(b.logits, logit_count))
		result.logits = logits_out
	}
	if h_nextn_out != nil {
		copy(h_nextn_out, mtp_host_f32(b.res, hidden))
		result.h_nextn = h_nextn_out
	}
	state.pos = pos + 1
	state.drafts += 1
	when tracy.ENABLED {
		if gpu_moe {
			tracy.plot("drafter.hits", f64(drafter_hits))
			tracy.plot("drafter.misses", f64(drafter_misses))
		}
	}
	return result, .None
}

// qwen4_mtp_vk_argmax_groups is the workgroup count `argmax_partial` needs
// for `count` logits: one partial per workgroup of LANES * PER_THREAD.
@(private)
qwen4_mtp_vk_argmax_groups :: proc(count: int) -> int {
	if count <= 0 {
		return 0
	}
	per_group := QWEN4_MTP_VK_ARGMAX_LANES * QWEN4_MTP_VK_ARGMAX_PER_THREAD
	return (count + per_group - 1) / per_group
}

// mtp_argmax_dispatch records the GPU argmax over the first `count` entries of
// the logits buffer, writing one 8-byte [ordered key, index] partial per
// workgroup into the mapped partials buffer.
@(private)
mtp_argmax_dispatch :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, count: int) {
	if count <= 0 || count > int(max(u32)) {
		state.err = .Invalid_Argument
		return
	}
	groups := qwen4_mtp_vk_argmax_groups(count)
	params := Qwen4_Mtp_Vk_Argmax_Params{
		count  = u32(count),
		groups = u32(groups),
		stride = u32(QWEN4_MTP_VK_ARGMAX_LANES * QWEN4_MTP_VK_ARGMAX_PER_THREAD),
	}
	binds := [2]Qwen4_Mtp_Vk_Bind{mtp_whole(state.bufs.logits), mtp_whole(state.bufs.argmax_partials)}
	mtp_dispatch(state, cmd, &state.pipes.argmax, binds[:], &params, size_of(params), u32(groups), 1)
}

// qwen4_mtp_vk_ordered_key_to_f32 inverts the shader's monotone key:
// key(f) = bits < 0 ? ~bits : bits | 0x80000000.
@(private)
qwen4_mtp_vk_ordered_key_to_f32 :: proc(key: u32) -> f32 {
	bits := key & 0x7fffffff
	if key & 0x80000000 == 0 {
		bits = ~key
	}
	return transmute(f32)bits
}

// qwen4_mtp_vk_argmax is the host reference scan. Production drafts take the
// GPU argmax above; tests use this to cross-check it against copied logits.
@(private)
qwen4_mtp_vk_argmax :: proc(values: []f32) -> int {
	best := 0
	for value, index in values[1:] {
		if value > values[best] {
			best = index + 1
		}
	}
	return best
}

@(private)
qwen4_mtp_vk_contains :: proc(ids: []u32, value: u32) -> bool {
	for id in ids {
		if id == value {
			return true
		}
	}
	return false
}

@(private)
qwen4_mtp_vk_fail :: proc(state: ^Qwen4_Mtp_Vk_State, err: vk.Vk_Error) -> Qwen4_Mtp_Vk_Error {
	state.vk_error = err
	state.err = .Vulkan
	return .Vulkan
}

@(private)
qwen4_mtp_vk_qsa_params :: proc(state: ^Qwen4_Mtp_Vk_State, pos: int) -> Qwen4_Mtp_Vk_QSA_Params {
	d := state.dims
	return Qwen4_Mtp_Vk_QSA_Params{
		operation   = 0,
		seq_len     = u32(pos + 1),
		pos_offset  = u32(pos),
		token_count = 1,
		max_seq     = u32(state.max_seq),
		n_head      = u32(d.n_heads),
		n_head_kv   = u32(d.n_kv),
		head_dim    = u32(d.head_dim),
		idx_heads   = u32(d.idx_heads),
		idx_dim     = u32(d.idx_dim),
		kpool       = u32(d.kpool),
		top_k       = u32(d.top_k),
		pool_top_k  = u32(d.top_k / d.kpool),
		n_rot       = u32(d.rope_dim),
		freq_base   = d.freq_base,
		eps         = d.eps,
		scale       = 1.0 / math.sqrt_f32(f32(d.head_dim)),
	}
}

// qwen4_mtp_vk_dims validates the configuration used by the GPU drafter.
@(private)
qwen4_mtp_vk_dims :: proc(cfg: ^Qwen4_Config) -> (dims: Qwen4_Mtp_Vk_Dims, err: Qwen4_Mtp_Vk_Error) {
	dims = Qwen4_Mtp_Vk_Dims{
		width         = cfg.embedding_length,
		streams       = cfg.hc_count,
		low_rank      = cfg.hc_low_rank,
		n_heads       = cfg.head_count,
		n_kv          = cfg.head_count_kv,
		head_dim      = cfg.key_length,
		rope_dim      = cfg.rope_dim,
		idx_heads     = cfg.indexer_head_count,
		idx_dim       = cfg.indexer_key_length,
		top_k         = cfg.indexer_top_k,
		vocab         = cfg.vocab_size,
		experts       = cfg.expert_count,
		top_k_experts = cfg.expert_used_count,
		ff            = cfg.expert_ff_len,
		shared_ff     = cfg.shared_ff_len,
		layer         = cfg.trunk_block_count,
		freq_base     = cfg.rope_freq_base,
		eps           = cfg.rms_epsilon,
	}
	for ratio in cfg.compress_ratios {
		if ratio > 1 {
			dims.kpool = int(ratio)
			break
		}
	}
	dims.hidden = dims.width * dims.streams
	dims.kv_dim = dims.n_kv * dims.head_dim
	if dims.width <= 0 || dims.width%256 != 0 || dims.streams != 4 || dims.low_rank <= 0 ||
		dims.n_heads <= 0 || dims.n_kv <= 0 || dims.n_heads%dims.n_kv != 0 ||
		dims.head_dim != 256 || dims.idx_heads <= 0 || dims.idx_dim <= 0 || dims.idx_dim > 256 ||
		dims.idx_dim%2 != 0 || dims.rope_dim <= 0 || dims.rope_dim%2 != 0 ||
		dims.rope_dim > dims.head_dim || dims.rope_dim > dims.idx_dim || dims.kpool < 2 ||
		dims.top_k < dims.kpool || dims.vocab <= 0 || dims.top_k_experts <= 0 ||
		dims.top_k_experts > QWEN4_MTP_VK_MAX_TOP_K || dims.experts < dims.top_k_experts ||
		dims.experts > QWEN4_MTP_VK_MAX_EXPERTS || dims.ff <= 0 || dims.shared_ff <= 0 ||
		dims.shared_ff%256 != 0 || dims.ff%256 != 0 || dims.kv_dim <= 0 {
		return {}, .Unsupported_Weights
	}
	return dims, .None
}

@(private)
qwen4_mtp_projections :: proc(block: ^Qwen4_Block_Weights) -> [16]Tensor_View {
	return {
		block.nextn_eh_proj, block.attn_q, block.attn_k, block.attn_v, block.attn_output,
		block.hc_attn_down_inject, block.hc_attn_up, block.hc_ffn_down_inject, block.hc_ffn_up,
		block.nextn_hc_head_down, block.nextn_hc_head_up, block.ffn_gate_shexp, block.ffn_up_shexp,
		block.ffn_down_shexp, block.indexer_q_proj, block.indexer_k_proj,
	}
}

@(private)
qwen4_mtp_vk_block_supported :: proc(block: ^Qwen4_Block_Weights, dims: Qwen4_Mtp_Vk_Dims) -> bool {
	hidden := dims.hidden
	shapes_ok :=
		block.nextn_eh_proj.rows == dims.width && block.nextn_eh_proj.cols == 2*dims.width &&
		block.attn_q.rows == 2*dims.n_heads*dims.head_dim && block.attn_q.cols == dims.width &&
		block.attn_k.rows == dims.kv_dim && block.attn_k.cols == dims.width &&
		block.attn_v.rows == dims.kv_dim && block.attn_v.cols == dims.width &&
		block.attn_output.rows == dims.width && block.attn_output.cols == dims.n_heads*dims.head_dim &&
		block.indexer_q_proj.rows == dims.idx_heads*dims.idx_dim && block.indexer_q_proj.cols == dims.width &&
		block.indexer_k_proj.rows == dims.idx_dim && block.indexer_k_proj.cols == dims.width &&
		block.hc_attn_down_inject.rows == dims.low_rank+dims.streams && block.hc_attn_down_inject.cols == hidden &&
		block.hc_attn_up.rows == hidden && block.hc_attn_up.cols == dims.low_rank &&
		block.hc_ffn_down_inject.rows == dims.low_rank+dims.streams && block.hc_ffn_down_inject.cols == hidden &&
		block.hc_ffn_up.rows == hidden && block.hc_ffn_up.cols == dims.low_rank &&
		block.nextn_hc_head_down.rows == dims.low_rank && block.nextn_hc_head_down.cols == hidden &&
		block.nextn_hc_head_up.rows == hidden && block.nextn_hc_head_up.cols == dims.low_rank &&
		block.ffn_gate_shexp.rows == dims.shared_ff && block.ffn_gate_shexp.cols == dims.width &&
		block.ffn_up_shexp.rows == dims.shared_ff && block.ffn_up_shexp.cols == dims.width &&
		block.ffn_down_shexp.rows == dims.width && block.ffn_down_shexp.cols == dims.shared_ff &&
		block.ffn_gate_inp.rows == dims.experts && block.ffn_gate_inp.cols == dims.width &&
		block.ffn_gate_inp_shexp.cols == dims.width
	if !shapes_ok {
		return false
	}
	for view in qwen4_mtp_projections(block) {
		if !qwen4_mtp_projection_ok(view) {
			return false
		}
	}
	for view, index in ([3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}) {
		cols := dims.ff if index == 2 else dims.width
		rows := dims.width if index == 2 else dims.ff
		if view.cols != cols || view.rows != rows*dims.experts || expert_slice_count(view) != dims.experts ||
		   !qwen4_mtp_projection_ok(view) {
			return false
		}
	}
	return qwen4_mtp_projection_ok(block.ffn_gate_inp) && block.ffn_gate_inp_shexp.dtype == .F32
}

@(private)
qwen4_mtp_projection_ok :: proc(view: Tensor_View) -> bool {
	return qwen4_vk_hybrid_gemv_view_ok(view, view.rows, view.cols) &&
		len(view.data) == view.rows*tensor_view_row_bytes(view)
}

// qwen4_mtp_vk_host_mixed is the host view of `mixed_ffn`: the readback
// mirror in hybrid mode, where `mixed_ffn` itself is device-local.
@(private)
qwen4_mtp_vk_host_mixed :: proc(state: ^Qwen4_Mtp_Vk_State) -> []f32 {
	if state.bufs.mixed_ffn_readback.mapped != nil {
		return mtp_host_f32(state.bufs.mixed_ffn_readback, state.dims.width)
	}
	return mtp_host_f32(state.bufs.mixed_ffn, state.dims.width)
}

// qwen4_mtp_vk_host_experts routes on the host and runs every CPU expert
// before returning; hybrid drafts call its two halves around the GPU work.
@(private)
qwen4_mtp_vk_host_experts :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool) -> Qwen4_Mtp_Vk_Error {
	count, err := qwen4_mtp_vk_host_route(state, pool)
	if err != .None {
		return err
	}
	return qwen4_mtp_vk_host_routed(state, pool, count)
}

// qwen4_mtp_vk_host_route reads or computes the top-k route and the shared
// gate scalar, fills `route_refs` with the experts the CPU must run (the bank
// misses in hybrid mode, which also stages the GPU hits) and returns their count.
@(private)
qwen4_mtp_vk_host_route :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool) -> (int, Qwen4_Mtp_Vk_Error) {
	tracy.zone("qwen4.mtp_route")
	b := &state.bufs
	dims := state.dims
	width := dims.width
	mixed_ffn := qwen4_mtp_vk_host_mixed(state)
	top := dims.top_k_experts
	non_finite: bool
	hybrid := qwen4_mtp_hybrid(state)
	if hybrid || state.router_mode == .Q8_0_GPU {
		mem.copy(&state.route_ids[0], b.router_ids.mapped, top*size_of(i32))
		for expert in state.route_ids[:top] {
			if expert == -1 {
				return 0, .Non_Finite_Logits
			}
			if expert < 0 || int(expert) >= dims.experts {
				return 0, .Invalid_Argument
			}
		}
		mem.copy(&state.route_weights[0], b.router_weights.mapped, top*size_of(f32))
	} else if state.router_mode == .Q8_0_Host {
		if !qwen4_router_cpu_quantized_route_batch(
			&state.router_quantized, mixed_ffn, 1, top, state.route_ids[:top],
			state.route_weights[:top], state.route_logits[:dims.experts], &state.router_scratch, pool, &non_finite,
		) {
			return 0, .Non_Finite_Logits if non_finite else .Invalid_Argument
		}
	} else {
		if !qwen4_router_route_stored(
			state.block.ffn_gate_inp, mixed_ffn, 1, top,
			state.route_ids[:top], state.route_weights[:top], state.route_logits[:dims.experts], pool, &non_finite,
		) {
			return 0, .Non_Finite_Logits if non_finite else .Invalid_Argument
		}
	}
	gate_dot: f32
	for value, index in state.shared_gate_inp[:width] {
		gate_dot += value * mixed_ffn[index]
	}
	if (transmute(u32)gate_dot & 0x7f80_0000) == 0x7f80_0000 {
		return 0, .Non_Finite_Logits
	}
	mtp_host_f32(b.gate_scalar, 1)[0] = gate_dot
	if hybrid {
		if state.fitq.enabled {
			return qwen4_mtp_vk_fitq_split_routes(state), .None
		}
		return qwen4_mtp_split_routes(state), .None
	}
	for slot in 0 ..< top {
		state.route_refs[slot] = {expert_id = int(state.route_ids[slot]), weight = state.route_weights[slot]}
	}
	return top, .None
}

// qwen4_mtp_vk_host_routed runs the first `count` experts of `route_refs` on
// the CPU into `cpu_partial`. A zero count leaves the partial untouched: the
// combine then skips it.
@(private)
qwen4_mtp_vk_host_routed :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool, count: int) -> Qwen4_Mtp_Vk_Error {
	tracy.zone("qwen4.cpu_experts", u64(state.dims.layer))
	if count == 0 && qwen4_mtp_hybrid(state) {
		return .None
	}
	if state.fitq.enabled {
		return qwen4_mtp_vk_fitq_host_routed(state, pool, count)
	}
	width := state.dims.width
	cpu_partial := mtp_host_f32(state.bufs.cpu_partial, width)
	mem.zero_slice(cpu_partial)
	routed_ok := qwen4_moe_cpu_run_decode(
		&state.moe, &state.block, state.dims.layer, qwen4_mtp_vk_host_mixed(state),
		state.route_refs[:count], cpu_partial, pool,
	)
	return .None if routed_ok else .Invalid_Argument
}

// qwen4_mtp_vk_shortlist_shader names the indexed GEMV that computes only the
// shortlisted LM-head rows. Every GEMV format has one, so the shortlist works
// for any output.weight format the full head supports.
@(private)
qwen4_mtp_vk_shortlist_shader :: proc(dtype: tensor.DType) -> string {
	return qwen4_matrix_shader("gemv_indexed", dtype)
}

@(private)
qwen4_mtp_vk_load_pipelines :: proc(state: ^Qwen4_Mtp_Vk_State) -> Qwen4_Mtp_Vk_Error {
	names := [?]string{
		"gemv_m_q5_k.spv",
		"hc.spv",
		"hc_fused.spv",
		"attn_qsa.spv",
		"swiglu.spv",
		"moe_combine.spv",
		qwen4_mtp_vk_shortlist_shader(state.output_dtype),
		"argmax_partial.spv",
		"moe_route_batch.spv",
		"norm_dual_embedding.spv",
		"moe_route_resident.spv",
		"argmax_finish.spv",
		"gemv_m_q4_k.spv",
		"qsa_score_drafter.spv",
		"qsa_select.spv",
		"attn_qsa_split.spv",
	}
	bindings := [len(names)]int{3, 9, 9, 16, 3, 6, 4, 2, 3, 5, 6, 3, 3, 16, 16, 16}
	push := [len(names)]u32{
		size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params),
		size_of(Qwen4_Mtp_Vk_HC_Params),
		size_of(Qwen4_Mtp_Vk_HC_Params),
		size_of(Qwen4_Mtp_Vk_QSA_Params),
		size_of(Qwen4_Mtp_Vk_Swiglu_Params),
		size_of(Qwen4_Mtp_Vk_Combine_Params),
		size_of(Qwen4_Mtp_Vk_Shortlist_Params),
		size_of(Qwen4_Mtp_Vk_Argmax_Params),
		size_of(Qwen4_Vk_Hybrid_Route_Params),
		size_of(Qwen4_Mtp_Gpu_Input_Params),
		size_of(Qwen4_Mtp_Gpu_Route_Params),
		size_of(Qwen4_Mtp_Gpu_Finish_Params),
		size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params),
		size_of(Qwen4_Mtp_Vk_QSA_Params),
		size_of(Qwen4_Mtp_Vk_QSA_Params),
		size_of(Qwen4_Mtp_Vk_QSA_Params),
	}
	pipes := [len(names)]^vk.Compute_Pipeline{
		&state.pipes.gemv_m_q5,
		&state.pipes.hc,
		&state.pipes.hc_fused,
		&state.pipes.qsa,
		&state.pipes.swiglu,
		&state.pipes.combine,
		&state.pipes.shortlist,
		&state.pipes.argmax,
		&state.pipes.route,
		&state.gpu.input_pipe,
		&state.gpu.route_pipe,
		&state.gpu.finish_pipe,
		&state.pipes.gemv_m_q4,
		&state.pipes.qsa_score,
		&state.pipes.qsa_select,
		&state.pipes.qsa_split,
	}
	gpu_moe := state.gpu.active > 0
	needed := bit_set[tensor.DType]{state.output_dtype}
	if gpu_moe && !state.fitq.enabled {
		needed += {.F32, state.block.ffn_gate_inp.dtype}
		for dtype in state.gpu.project_dtypes {
			target := &state.gpu.project[int(dtype)]
			if target.pipeline == 0 {
				mtp_load_matrix(state, target, qwen4_matrix_shader("gemv_expert", dtype, "_down"), 4, size_of(Qwen4_Vk_Hybrid_Batched_Down_Params)) or_return
			}
		}
	} else if state.fitq.enabled {
		needed += {.F32, .BF16}
	} else if state.router_mode == .Q8_0_GPU {
		needed += {.Q8_0}
	}
	for name, index in names {
		pipe_target := pipes[index]
		if (pipe_target == &state.pipes.route && !qwen4_mtp_hybrid(state) && (gpu_moe || state.router_mode != .Q8_0_GPU)) ||
		   (pipe_target == &state.gpu.route_pipe && (!gpu_moe || qwen4_mtp_hybrid(state))) ||
		   (state.fitq.enabled && (pipe_target == &state.pipes.shortlist || pipe_target == &state.pipes.gemv_m_q4 || pipe_target == &state.pipes.gemv_m_q5)) ||
		   (!gpu_moe && (pipe_target == &state.gpu.input_pipe || pipe_target == &state.gpu.finish_pipe)) {
			continue
		}
		mtp_load_matrix(state, pipe_target, name, bindings[index], push[index]) or_return
	}
	if !state.fitq.enabled {
		for view in qwen4_mtp_projections(&state.block) {
			needed += {view.dtype}
		}
	}
	for dtype in needed {
		name := "gemv_f32.spv" if dtype == .F32 else qwen4_matrix_shader("gemv", dtype)
		mtp_load_matrix(state, &state.pipes.gemv[int(dtype)], name, 3, size_of(Qwen4_Vk_Hybrid_Gemv_Params)) or_return
	}
	return .None
}

@(private)
mtp_load_matrix :: proc(state: ^Qwen4_Mtp_Vk_State, target: ^vk.Compute_Pipeline, name: string, bindings: int, push: u32) -> Qwen4_Mtp_Vk_Error {
	shader, load_err := vk.load_shader(name, state.allocator, &state.ctx)
	if load_err != .None {
		state.vk_error = load_err
		return .Vulkan
	}
	defer vk.destroy_shader(&shader, state.allocator)
	pipe, pipe_err := vk.create_compute_pipeline(&state.ctx, shader, bindings, push)
	if pipe_err != .None {
		state.vk_error = pipe_err
		return .Vulkan
	}
	target^ = pipe
	return .None
}

@(private)
mtp_alloc :: proc(state: ^Qwen4_Mtp_Vk_State, dst: ^vk.Buffer, size: u64, kind: vk.Buffer_Kind) {
	if state.err != .None {
		return
	}
	buffer, err := vk.create_buffer(&state.ctx, size, kind)
	if err != .None {
		state.vk_error = err
		state.err = .Vulkan
		return
	}
	if _, append_err := append(&state.owned, buffer); append_err != nil {
		vk.destroy_buffer(&state.ctx, &buffer)
		state.err = .Out_Of_Memory
		return
	}
	dst^ = buffer
	if kind == .Device_Local {
		state.vram_device_bytes += size
	} else {
		state.vram_host_bytes += size
	}
}

// mtp_upload uploads `bytes` into a new device-local buffer through the
// staging chunk, then zeroes the quantized tail word.
@(private)
mtp_upload :: proc(state: ^Qwen4_Mtp_Vk_State, dst: ^vk.Buffer, bytes: []u8) {
	vk.copy_scope("copy.weights_upload")
	if state.err != .None {
		return
	}
	mtp_alloc(state, dst, u64(len(bytes)) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES, .Device_Local)
	if state.err != .None {
		return
	}
	staging := &state.bufs.staging
	offset := 0
	for offset < len(bytes) {
		count := min(len(bytes)-offset, int(staging.size))
		mem.copy(staging.mapped, raw_data(bytes[offset:]), count)
		if err := vk.copy_buffer(&state.ctx, dst, staging, u64(count), u64(offset)); err != .None {
			qwen4_mtp_vk_fail(state, err)
			return
		}
		offset += count
	}
	mem.zero(staging.mapped, QWEN4_MTP_VK_WEIGHT_TAIL_BYTES)
	if err := vk.copy_buffer(&state.ctx, dst, staging, QWEN4_MTP_VK_WEIGHT_TAIL_BYTES, u64(len(bytes))); err != .None {
		qwen4_mtp_vk_fail(state, err)
	}
}

// mtp_gpu_view_bytes is the device size of one MTP weight view: the raw
// size for every dtype except Q8_0, whose device buffers hold the
// 36-byte-block GPU layout.
@(private)
mtp_gpu_view_bytes :: proc(view: Tensor_View) -> u64 {
	if view.dtype == .Q8_0 {
		if gpu, ok := quant.q8_0_gpu_byte_size(len(view.data)); ok {
			return u64(gpu)
		}
		return 0
	}
	return u64(len(view.data))
}

// mtp_upload_q8_raw uploads a raw 34-byte Q8_0 payload into a new
// device-local buffer in the 36-byte GPU layout, repacking whole blocks
// through the staging chunk, then zeroes the quantized tail word.
@(private)
mtp_upload_q8_raw :: proc(state: ^Qwen4_Mtp_Vk_State, dst: ^vk.Buffer, raw: []u8) {
	vk.copy_scope("copy.weights_upload")
	if state.err != .None {
		return
	}
	gpu, ok := quant.q8_0_gpu_byte_size(len(raw))
	if !ok {
		state.err = .Unsupported_Weights
		return
	}
	mtp_alloc(state, dst, u64(gpu) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES, .Device_Local)
	if state.err != .None {
		return
	}
	staging := &state.bufs.staging
	per_chunk := int(staging.size) / quant.Q8_0_GPU_BLOCK_BYTES
	if per_chunk <= 0 {
		state.err = .Unsupported_Weights
		return
	}
	blocks := len(raw) / size_of(quant.Block_Q8_0)
	raw_stride := size_of(quant.Block_Q8_0)
	for first := 0; first < blocks; first += per_chunk {
		count := min(per_chunk, blocks - first)
		chunk := raw[first * raw_stride:(first + count) * raw_stride]
		dst_bytes := slice.from_ptr((^u8)(staging.mapped), count * quant.Q8_0_GPU_BLOCK_BYTES)
		if !quant.repack_q8_0_for_gpu_into(dst_bytes, chunk) {
			state.err = .Unsupported_Weights
			return
		}
		if err := vk.copy_buffer(&state.ctx, dst, staging, u64(count * quant.Q8_0_GPU_BLOCK_BYTES), u64(first * quant.Q8_0_GPU_BLOCK_BYTES)); err != .None {
			qwen4_mtp_vk_fail(state, err)
			return
		}
	}
	mem.zero(staging.mapped, QWEN4_MTP_VK_WEIGHT_TAIL_BYTES)
	if err := vk.copy_buffer(&state.ctx, dst, staging, QWEN4_MTP_VK_WEIGHT_TAIL_BYTES, u64(gpu)); err != .None {
		qwen4_mtp_vk_fail(state, err)
	}
}

// mtp_upload_view uploads one weight view, repacking Q8_0 views into the
// GPU layout and copying every other dtype unchanged.
@(private)
mtp_upload_view :: proc(state: ^Qwen4_Mtp_Vk_State, dst: ^vk.Buffer, view: Tensor_View) {
	if view.dtype == .Q8_0 {
		mtp_upload_q8_raw(state, dst, view.data)
		return
	}
	mtp_upload(state, dst, view.data)
}

@(private)
qwen4_mtp_vk_upload :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	weights: ^Qwen4_Mtp_Weights,
	options: Qwen4_Mtp_Vk_Options,
) -> Qwen4_Mtp_Vk_Error {
	if weights.is_fitq {
		return qwen4_mtp_vk_fitq_upload(state, weights, options)
	}
	vk.mem_use(.Drafter)
	b := &state.bufs
	block := &state.block
	mtp_alloc(state, &b.staging, QWEN4_MTP_VK_STAGING_CHUNK_BYTES, .Staging)
	mtp_upload_view(state, &b.eh_proj, block.nextn_eh_proj)
	mtp_upload_view(state, &b.attn_q, block.attn_q)
	mtp_upload_view(state, &b.attn_k, block.attn_k)
	mtp_upload_view(state, &b.attn_v, block.attn_v)
	mtp_upload_view(state, &b.attn_out, block.attn_output)
	mtp_upload_view(state, &b.idx_q, block.indexer_q_proj)
	mtp_upload_view(state, &b.idx_k, block.indexer_k_proj)
	mtp_upload_view(state, &b.hc_attn_down, block.hc_attn_down_inject)
	mtp_upload_view(state, &b.hc_attn_up, block.hc_attn_up)
	mtp_upload_view(state, &b.hc_ffn_down, block.hc_ffn_down_inject)
	mtp_upload_view(state, &b.hc_ffn_up, block.hc_ffn_up)
	mtp_upload_view(state, &b.hc_head_down, block.nextn_hc_head_down)
	mtp_upload_view(state, &b.hc_head_up, block.nextn_hc_head_up)
	mtp_upload_view(state, &b.sh_gate, block.ffn_gate_shexp)
	mtp_upload_view(state, &b.sh_up, block.ffn_up_shexp)
	mtp_upload_view(state, &b.sh_down, block.ffn_down_shexp)
	if options.shared_output != nil {
		expected := mtp_gpu_view_bytes(weights.output) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
		if options.shared_output.handle == 0 || options.shared_output.size < expected {
			return .Unsupported_Weights
		}
		b.output = options.shared_output^
	} else {
		mtp_upload_view(state, &b.output, weights.output)
		state.output_owned = true
	}

	mtp_upload(state, &b.norm_hc_attn, block.hc_attn_norm.data)
	mtp_upload(state, &b.norm_hc_ffn, block.hc_ffn_norm.data)
	mtp_upload(state, &b.norm_hc_head, block.nextn_hc_head_norm.data)
	mtp_upload(state, &b.norm_attn_q, block.attn_q_norm.data)
	mtp_upload(state, &b.norm_attn_k, block.attn_k_norm.data)
	mtp_upload(state, &b.norm_idx_q, block.indexer_q_norm.data)
	mtp_upload(state, &b.norm_idx_k, block.indexer_k_norm.data)
	if state.err != .None {
		return state.err
	}

	hnorm, hnorm_ok := tensor_view_f32(block.nextn_hnorm)
	enorm, enorm_ok := tensor_view_f32(block.nextn_enorm)
	router, router_ok := tensor_view_f32(block.ffn_gate_inp)
	shared_gate, shared_ok := tensor_view_f32(block.ffn_gate_inp_shexp)
	if !hnorm_ok || !enorm_ok || (block.ffn_gate_inp.dtype == .F32 && !router_ok) || !shared_ok {
		return .Unsupported_Weights
	}
	state.hnorm_host = hnorm
	state.enorm_host = enorm
	state.shared_gate_inp = shared_gate
	if state.gpu.active > 0 {
		if err := qwen4_mtp_gpu_upload(state, weights, router, shared_gate); err != .None {
			return err
		}
	} else if state.router_mode == .Q8_0_GPU || state.router_mode == .Q8_0_Host {
		table, table_err := qwen4_router_cpu_quantized_init(router, state.dims.width, state.dims.experts, state.allocator)
		if table_err == .Invalid_Argument {
			return .Unsupported_Weights
		}
		if table_err != nil {
			return .Out_Of_Memory
		}
		if state.router_mode == .Q8_0_GPU {
			mtp_upload_q8_raw(state, &b.router, mem.slice_to_bytes(table.blocks))
			qwen4_router_cpu_quantized_destroy(&table)
			mtp_drop_tensor_pages(block.ffn_gate_inp)
		} else {
			state.router_quantized = table
			if scratch_err := cpu.scratch_init(&state.router_scratch, state.dims.width, 1, state.allocator); scratch_err != nil {
				return .Out_Of_Memory
			}
		}
	}
	if state.err != .None {
		return state.err
	}

	// Steady state starts here: the 64 MiB upload staging chunk goes back to
	// the driver, and the GGUF pages of every dense tensor just uploaded are
	// dropped from the mapping (the host still reads the nextn norms, the
	// router gate, the shared-gate vector and the routed experts, so their
	// pages stay).
	mtp_release_staging(state)
	mtp_drop_uploaded_pages(state, weights, options)
	return .None
}

// mtp_release_staging destroys the upload staging chunk and unregisters it,
// so steady-state host-visible memory holds only the crossing activations.
@(private)
mtp_release_staging :: proc(state: ^Qwen4_Mtp_Vk_State) {
	staging := &state.bufs.staging
	if staging.handle == 0 {
		return
	}
	handle := staging.handle
	size := staging.size
	vk.destroy_buffer(&state.ctx, staging)
	state.vram_host_bytes -= size
	for &owned in state.owned {
		if owned.handle == handle {
			owned = state.owned[len(state.owned)-1]
			pop(&state.owned)
			break
		}
	}
}

// mtp_drop_uploaded_pages hands the fully-contained pages of every dense
// blk.40 tensor that now lives on the device back to the kernel. Boundary
// pages are kept: they can share a page with a host-read neighbour (the router
// gate or a routed expert), and dropping them would only buy a refault.
@(private)
mtp_drop_uploaded_pages :: proc(state: ^Qwen4_Mtp_Vk_State, weights: ^Qwen4_Mtp_Weights, options: Qwen4_Mtp_Vk_Options) {
	_ = state
	block := &weights.block
	dense := [?]Tensor_View{
		block.nextn_eh_proj,
		block.attn_q,
		block.attn_k,
		block.attn_v,
		block.attn_output,
		block.indexer_q_proj,
		block.indexer_k_proj,
		block.hc_attn_down_inject,
		block.hc_attn_up,
		block.hc_ffn_down_inject,
		block.hc_ffn_up,
		block.nextn_hc_head_down,
		block.nextn_hc_head_up,
		block.ffn_gate_shexp,
		block.ffn_up_shexp,
		block.ffn_down_shexp,
		block.hc_attn_norm,
		block.hc_ffn_norm,
		block.nextn_hc_head_norm,
		block.attn_q_norm,
		block.attn_k_norm,
		block.indexer_q_norm,
		block.indexer_k_norm,
	}
	for view in dense {
		mtp_drop_tensor_pages(view)
	}
	if options.shared_output == nil {
		mtp_drop_tensor_pages(weights.output)
	}
}

// mtp_drop_tensor_pages issues MADV_DONTNEED over the page-aligned interior of
// one file-backed tensor payload. The pages are clean page cache, so dropping
// them costs no I/O if a later host pass refaults one.
@(private)
mtp_drop_tensor_pages :: proc(view: Tensor_View) {
	when ODIN_OS == .Linux {
		PAGE :: 4096
		MADV_DONTNEED :: 4
		if len(view.data) == 0 {
			return
		}
		base := uintptr(raw_data(view.data))
		start := (base + PAGE - 1) & ~uintptr(PAGE - 1)
		end := (base + uintptr(len(view.data))) & ~uintptr(PAGE - 1)
		if end > start {
			linux.syscall(linux.SYS_madvise, start, end - start, MADV_DONTNEED)
		}
	} else {
		_ = view
	}
}

@(private)
qwen4_mtp_vk_allocate :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool, loc := #caller_location) -> Qwen4_Mtp_Vk_Error {
	vk.mem_use(.Drafter)
	d := state.dims
	b := &state.bufs
	mtp_allocate_caches(state) or_return
	mtp_alloc(state, &b.pool_scores, mtp_qsa_scratch_bytes(d, state.capacity), .Device_Local)
	mtp_alloc(state, &b.token_list, u64(qwen4_vk_qsa_list_words(state.capacity, d.kpool)*size_of(u32)), .Device_Local)

	// Only the activations the host crosses between the two submissions are
	// host-visible; everything else is device-local scratch.
	// host-visible; everything else is device-local scratch.
	gpu_moe := state.gpu.active > 0
	host_experts := !gpu_moe || qwen4_mtp_hybrid(state)
	host_f32 := [?]struct {
		buffer: ^vk.Buffer,
		count:  int,
		kind:   vk.Buffer_Kind,
	}{
		{&b.x_in, d.streams * 2 * d.width, .Device_Local if gpu_moe else .Staging},
		{&b.res, d.hidden, .Readback},
		{&b.ones, d.low_rank, .Staging},
		{&b.mixed_ffn, d.width, .Readback if !gpu_moe else .Device_Local},
		{&b.gate_scalar, 4, .Staging if host_experts else .Device_Local},
		{&b.dummy, int(QWEN4_MTP_VK_DUMMY_BYTES)/size_of(f32), .Staging},
	}
	for entry in host_f32 {
		mtp_alloc(state, entry.buffer, u64(entry.count*size_of(f32)), entry.kind)
	}
	device_f32 := [?]struct {
		buffer: ^vk.Buffer,
		count:  int,
	}{
		{&b.normed_attn, d.hidden},
		{&b.normed_ffn, d.hidden},
		{&b.normed_head, d.hidden},
		{&b.normed_down, d.hidden},
		{&b.raw_attn, d.low_rank + d.streams},
		{&b.raw_ffn, d.low_rank + d.streams},
		{&b.raw_head, d.low_rank},
		{&b.proj_attn, d.low_rank},
		{&b.proj_ffn, d.low_rank},
		{&b.proj_head, d.low_rank},
		{&b.gate_attn, d.hidden},
		{&b.gate_ffn, d.hidden},
		{&b.gate_head, d.hidden},
		{&b.mixed_attn, d.width},
		{&b.head_vec, d.width},
		{&b.query, 2 * d.n_heads * d.head_dim},
		{&b.key, d.kv_dim},
		{&b.value, d.kv_dim},
		{&b.index_query, d.idx_heads * d.idx_dim},
		{&b.attn_context, d.n_heads * d.head_dim},
		{&b.attn_layer, d.width},
		{&b.ffn_layer, d.width},
		{&b.sh_gate_out, d.shared_ff},
		{&b.sh_up_out, d.shared_ff},
		{&b.sh_act, d.shared_ff},
		{&b.sh_out, d.width},
	}
	for entry in device_f32 {
		mtp_alloc(state, entry.buffer, u64(entry.count*size_of(f32)), .Device_Local)
	}
	if gpu_moe {
		qwen4_mtp_gpu_allocate(state)
		mtp_kv_batch_allocate(state)
	}
	if host_experts {
		mtp_alloc(state, &b.cpu_partial, u64(d.width)*size_of(f32), .Staging)
	}
	if host_experts && gpu_moe {
		// Hybrid: the host reads this mirror of the device-local `mixed_ffn`.
		mtp_alloc(state, &b.mixed_ffn_readback, u64(d.width)*size_of(f32), .Readback)
	}
	if !gpu_moe && state.router_mode == .Q8_0_GPU {
		mtp_alloc(state, &b.router_logits, u64(d.experts*size_of(f32)), .Device_Local)
	}
	if host_experts && (gpu_moe || state.router_mode == .Q8_0_GPU) {
		mtp_alloc(state, &b.router_ids, u64(d.top_k_experts*size_of(i32)), .Readback)
		mtp_alloc(state, &b.router_weights, u64(d.top_k_experts*size_of(f32)), .Readback)
	}
	mtp_alloc(state, &b.shortlist_ids, u64(state.shortlist_capacity*size_of(u32)), .Staging)
	mtp_alloc(state, &b.logits, u64(d.vocab*size_of(f32)), .Readback)
	// One 8-byte partial per argmax workgroup over the widest logit count the
	// state can compute (full vocabulary or a maximum shortlist). Host-visible
	// (`vk.Readback`, HOST_CACHED when available), persistently mapped.
	argmax_count := max(d.vocab, state.shortlist_capacity)
	mtp_alloc(state, &b.argmax_partials, u64(qwen4_mtp_vk_argmax_groups(argmax_count)*2*size_of(u32)), .Device_Local if gpu_moe else .Readback)
	if state.err != .None {
		return state.err
	}

	ones := mtp_host_f32(b.ones, d.low_rank)
	for &value in ones {
		value = 1
	}

	pool_threads := 1
	if pool != nil && pool.num_threads > 0 {
		pool_threads = pool.num_threads
	}
	if host_experts && !state.fitq.enabled && !qwen4_moe_cpu_scratch_init(
		&state.moe,
		d.width,
		d.ff,
		d.top_k_experts,
		1,
		pool_threads,
		d.experts,
		d.layer+1,
		state.allocator,
		loc,
	) {
		return .Out_Of_Memory
	}

	arena, arena_err := vk.descriptor_arena_create(
		&state.ctx,
		QWEN4_MTP_VK_MAX_SETS,
		QWEN4_MTP_VK_MAX_SETS*QWEN4_MTP_VK_MAX_BINDINGS,
	)
	if arena_err != .None {
		state.vk_error = arena_err
		return .Vulkan
	}
	state.arena = arena
	return .None
}

@(private)
mtp_cache_buffers :: proc(state: ^Qwen4_Mtp_Vk_State) -> [4]^vk.Buffer {
	bufs := &state.bufs
	return {&bufs.k_cache, &bufs.v_cache, &bufs.index_keys, &bufs.pool_keys}
}

@(private)
mtp_cache_sizes :: proc(dims: Qwen4_Mtp_Vk_Dims, rows: int, paged: bool) -> [4]u64 {
	if rows == 0 {
		return {}
	}
	kv := u64(rows*dims.kv_dim)*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT
	index := u64(dims.idx_dim)*size_of(f32)
	sizes := [4]u64{kv, kv, u64(rows)*index, u64(max(1, rows/max(1, dims.kpool)))*index}
	if paged {
		for &size in sizes {
			size = qwen4_vk_hybrid_align_up(size, vk.SPARSE_MAX_ALIGNMENT)
		}
	}
	return sizes
}

@(private)
mtp_back_caches :: proc(state: ^Qwen4_Mtp_Vk_State, first, end: int) -> Qwen4_Mtp_Vk_Error {
	before := mtp_cache_sizes(state.dims, first, true)
	after := mtp_cache_sizes(state.dims, end, true)
	if _, err := append(&state.kv_pages, vk.Buffer{}, vk.Buffer{}); err != nil {
		state.err = .Out_Of_Memory
		return state.err
	}
	pages := state.kv_pages[len(state.kv_pages)-2:]
	ranges: [2][4]vk.Backed_Range
	counts: [2]int
	for kind, at in QWEN4_KV_KINDS {
		for buffer, index in mtp_cache_buffers(state) {
			if buffer.kind == kind && after[index] > before[index] {
				ranges[at][counts[at]] = {buffer, before[index], after[index]-before[index]}
				counts[at] += 1
			}
		}
		if counts[at] == 0 {
			continue
		}
		err: vk.Vk_Error
		pages[at], err = vk.back_ranges(&state.ctx, ranges[at][:counts[at]])
		if err != .None {
			// A block that the buffers still use stays in the list.
			if at == 0 || counts[0] == 0 || vk.unback_ranges(&state.ctx, ranges[0][:counts[0]], &pages[0]) == .None {
				resize(&state.kv_pages, len(state.kv_pages)-2)
			}
			return qwen4_mtp_vk_fail(state, err)
		}
	}
	state.vram_device_bytes += pages[0].size
	state.vram_host_bytes += pages[1].size
	return .None
}

@(private)
mtp_allocate_caches :: proc(state: ^Qwen4_Mtp_Vk_State) -> Qwen4_Mtp_Vk_Error {
	rows := state.kv_paged ? state.max_seq : state.capacity
	sizes := mtp_cache_sizes(state.dims, rows, state.kv_paged)
	for buffer, index in mtp_cache_buffers(state) {
		if state.kv_paged {
			created, err := vk.create_unbacked_buffer(&state.ctx, sizes[index], state.kv_kinds[index])
			if err != .None {
				return qwen4_mtp_vk_fail(state, err)
			}
			buffer^ = created
		} else {
			mtp_alloc(state, buffer, sizes[index], state.kv_kinds[index])
		}
	}
	if state.kv_paged {
		state.kv_pages.allocator = state.allocator
		return mtp_back_caches(state, 0, state.capacity)
	}
	return state.err
}

// qwen4_mtp_vk_cache_bytes_for is the total device-local footprint of the
// drafter's growing KV, indexer, pool and token-list caches at `capacity`.
@(private)
qwen4_mtp_vk_cache_bytes_for :: proc(dims: Qwen4_Mtp_Vk_Dims, capacity: int, paged := false, kinds: [4]vk.Buffer_Kind = {}) -> u64 {
	if capacity <= 0 {
		return 0
	}
	kpool := max(dims.kpool, 1)
	total: u64
	for size, index in mtp_cache_sizes(dims, capacity, paged) {
		if kinds[index] == .Device_Local {
			total += size
		}
	}
	return total + mtp_qsa_scratch_bytes(dims, capacity) +
		u64(qwen4_vk_qsa_list_words(capacity, kpool)*size_of(u32))
}

// qwen4_mtp_vk_cache_row_bytes is the per-position VRAM footprint of the drafter's
// growing caches, used to decide whether geometric doubling fits in budget.
@(private)
qwen4_mtp_vk_cache_row_bytes :: proc(dims: Qwen4_Mtp_Vk_Dims, kinds: [4]vk.Buffer_Kind = {}) -> u64 {
	kpool := u64(max(dims.kpool, 1))
	idx_bytes := u64(dims.idx_dim)*size_of(f32)
	kv_bytes := u64(dims.kv_dim)*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT
	total := u64(size_of(f32) + size_of(u32))
	for bytes, index in ([4]u64{kv_bytes, kv_bytes, idx_bytes, (idx_bytes + kpool - 1)/kpool}) {
		if kinds[index] == .Device_Local {
			total += bytes
		}
	}
	return total
}

// Sparse caches keep their handles. Other caches need a copy of the live rows.
@(private)
qwen4_mtp_vk_ensure_capacity :: proc(state: ^Qwen4_Mtp_Vk_State, needed: int) -> Qwen4_Mtp_Vk_Error {
	vk.copy_scope("copy.kv_grow")
	vk.mem_use(.Drafter)
	if state == nil || !state.ready || needed <= state.capacity {
		return .None
	}
	if needed > state.max_seq {
		return .Position_Overflow
	}
	if state.submit.in_flight {
		if err := vk.cmd_wait_reuse(&state.ctx, &state.submit); err != .None {
			return qwen4_mtp_vk_fail(state, err)
		}
	}
	if state.submit_post.in_flight {
		if err := vk.cmd_wait_reuse(&state.ctx, &state.submit_post); err != .None {
			return qwen4_mtp_vk_fail(state, err)
		}
	}
	executor := state.owner_executor
	if executor != nil {
		if err := qwen4_vk_hybrid_wait_pending(executor); err != .None {
			state.err = .Vulkan
			return .Vulkan
		}
		if err := qwen4_vk_hybrid_drain_promotions(executor); err != .None {
			state.err = .Vulkan
			return .Vulkan
		}
		if executor.batch != nil {
			if err := qwen4_vk_hybrid_batch_wait_pending(executor); err != .None {
				state.err = .Vulkan
				return .Vulkan
			}
			qwen4_vk_hybrid_batch_destroy(executor)
		}
	}
	d := state.dims
	b := &state.bufs
	old_capacity := state.capacity
	free_bytes: u64
	known: bool
	if executor != nil && !executor.slab_limit_pinned && executor.plan_budget_bytes > 0 {
		occupied := saturating_add(executor.residency.dense_bytes, executor.residency.kv_ssm_bytes)
		occupied = saturating_add(occupied, RESIDENCY_HEADROOM_BYTES)
		free_bytes = executor.plan_budget_bytes - min(executor.plan_budget_bytes, occupied)
		known = true
	} else if usage := vk.vram_usage(); usage.vram_hard_limit_bytes > 0 {
		free_bytes = vk.vram_remaining(usage)
		known = true
	}
	capacity := qwen4_vk_hybrid_kv_grow_rows(old_capacity, needed, state.max_seq, qwen4_mtp_vk_cache_row_bytes(d, state.kv_kinds), free_bytes, known)
	if state.kv_paged {
		align := QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS
		capacity = min(state.max_seq, (needed+align-1)/align*align)
	}
	if capacity < needed || capacity <= old_capacity {
		state.err = .Out_Of_Memory
		return .Out_Of_Memory
	}
	state.err = .None
	old_bytes := qwen4_mtp_vk_cache_bytes_for(d, old_capacity, state.kv_paged, state.kv_kinds)
	new_bytes := qwen4_mtp_vk_cache_bytes_for(d, capacity, state.kv_paged, state.kv_kinds)
	delta := new_bytes > old_bytes ? new_bytes - old_bytes : 0
	prev_kv_ssm_bytes: u64
	shrunk := false
	if executor != nil {
		prev_kv_ssm_bytes = executor.residency.kv_ssm_bytes
		peak := state.kv_paged ? delta+b.pool_scores.size+b.token_list.size : new_bytes
		peak_kv_ssm_bytes := saturating_add(prev_kv_ssm_bytes, peak)
		if peak_kv_ssm_bytes > prev_kv_ssm_bytes && !executor.slab_limit_pinned && executor.plan_budget_bytes > 0 {
			executor.residency.kv_ssm_bytes = peak_kv_ssm_bytes
			if _, shrink_err := qwen4_vk_hybrid_shrink_slab_pool(executor, executor.plan_budget_bytes); shrink_err != .None {
				executor.residency.kv_ssm_bytes = prev_kv_ssm_bytes
				state.err = .Vulkan
				return .Vulkan
			}
			shrunk = true
		}
	}
	restore_executor_on_fail :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, shrunk: bool, prev_kv_ssm_bytes: u64) {
		if executor == nil || !shrunk {
			return
		}
		executor.residency.kv_ssm_bytes = prev_kv_ssm_bytes
		qwen4_vk_hybrid_regrow_slab_pool(executor)
	}
	new_k, new_v, new_idx, new_pool, new_scores, new_list: vk.Buffer
	replacements := [4]^vk.Buffer{&new_k, &new_v, &new_idx, &new_pool}
	if !state.kv_paged {
		for size, index in mtp_cache_sizes(d, capacity, false) {
			mtp_alloc(state, replacements[index], size, state.kv_kinds[index])
		}
	}
	mtp_alloc(state, &new_scores, mtp_qsa_scratch_bytes(d, capacity), .Device_Local)
	mtp_alloc(state, &new_list, u64(qwen4_vk_qsa_list_words(capacity, d.kpool)*size_of(u32)), .Device_Local)
	mtp_forget :: proc(state: ^Qwen4_Mtp_Vk_State, buffer: ^vk.Buffer) {
		handle := buffer.handle
		size := buffer.size
		kind := buffer.kind
		vk.destroy_buffer(&state.ctx, buffer)
		if kind == .Device_Local {
			state.vram_device_bytes -= min(state.vram_device_bytes, size)
		} else {
			state.vram_host_bytes -= min(state.vram_host_bytes, size)
		}
		for owned, index in state.owned {
			if owned.handle == handle {
				state.owned[index] = state.owned[len(state.owned)-1]
				pop(&state.owned)
				break
			}
		}
	}
	if state.err != .None {
		// mtp_alloc already appended the survivors to `owned`; release them.
		for buffer in ([6]^vk.Buffer{&new_k, &new_v, &new_idx, &new_pool, &new_scores, &new_list}) {
			if buffer.handle != 0 {
				mtp_forget(state, buffer)
			}
		}
		restore_executor_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return state.err
	}
	// Clear pool/list buffers before copying the live prefix so unread tail
	// slots never contain stale device memory.
	for buffer in ([3]^vk.Buffer{&new_pool, &new_scores, &new_list}) {
		if buffer.handle == 0 {
			continue
		}
		if err := vk.zero_buffer(&state.ctx, buffer); err != .None {
			state.vk_error = err
			state.err = .Vulkan
			for cand in ([6]^vk.Buffer{&new_k, &new_v, &new_idx, &new_pool, &new_scores, &new_list}) {
				if cand.handle != 0 {
					mtp_forget(state, cand)
				}
			}
			restore_executor_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return state.err
		}
	}
	filled := min(state.pos, state.capacity)
	kv_elems := u64(filled*d.kv_dim)*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT
	idx_elems := u64(filled*d.idx_dim*size_of(f32))
	pool_elems := u64(max(1, filled/d.kpool)*d.idx_dim*size_of(f32))
	pairs := [6]struct{dst, src: ^vk.Buffer, bytes: u64}{
		{&new_k, &b.k_cache, kv_elems},
		{&new_v, &b.v_cache, kv_elems},
		{&new_idx, &b.index_keys, idx_elems},
		{&new_pool, &b.pool_keys, pool_elems},
		{&new_scores, &b.pool_scores, u64(max(1, filled/d.kpool)*size_of(f32))},
		{&new_list, &b.token_list, u64(qwen4_vk_qsa_list_words(state.capacity, d.kpool)*size_of(u32))},
	}
	for pair in pairs {
		if pair.bytes == 0 || pair.dst.handle == 0 {
			continue
		}
		if err := vk.copy_buffer(&state.ctx, pair.dst, pair.src, pair.bytes, 0, 0); err != .None {
			state.vk_error = err
			state.err = .Vulkan
			for buffer in ([6]^vk.Buffer{&new_k, &new_v, &new_idx, &new_pool, &new_scores, &new_list}) {
				if buffer.handle != 0 {
					mtp_forget(state, buffer)
				}
			}
			restore_executor_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return state.err
		}
	}
	if state.kv_paged {
		if err := mtp_back_caches(state, old_capacity, capacity); err != .None {
			mtp_forget(state, &new_scores)
			mtp_forget(state, &new_list)
			restore_executor_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return err
		}
	} else {
		for buffer, index in mtp_cache_buffers(state) {
			mtp_forget(state, buffer)
			buffer^ = replacements[index]^
		}
	}
	mtp_forget(state, &b.pool_scores)
	mtp_forget(state, &b.token_list)
	if executor != nil {
		executor.mtp_kv_growth_bytes = saturating_add(executor.mtp_kv_growth_bytes, delta)
		executor.residency.kv_ssm_bytes = saturating_add(prev_kv_ssm_bytes, delta)
		if shrunk {
			qwen4_vk_hybrid_regrow_slab_pool(executor)
		}
	}
	b.pool_scores, b.token_list = new_scores, new_list
	state.capacity = capacity
	clear(&state.sets)
	if reset_err := vk.descriptor_arena_reset(&state.ctx, &state.arena); reset_err != .None {
		state.vk_error = reset_err
		state.err = .Vulkan
		return .Vulkan
	}
	return .None
}

// The dispatch helpers below record into one command buffer. Each records
// nothing once `state.err` is set, so a failure surfaces from `mtp_submit`.

@(private)
mtp_host_f32 :: proc(buffer: vk.Buffer, count: int) -> []f32 {
	return (cast([^]f32)buffer.mapped)[:count]
}

@(private)
mtp_host_u32 :: proc(buffer: vk.Buffer, count: int) -> []u32 {
	return (cast([^]u32)buffer.mapped)[:count]
}

@(private)
mtp_whole :: proc(buffer: vk.Buffer) -> Qwen4_Mtp_Vk_Bind {
	return {buffer = buffer.handle, offset = 0, range = buffer.size}
}

@(private)
mtp_part :: proc(buffer: vk.Buffer, offset, range: u64) -> Qwen4_Mtp_Vk_Bind {
	return {buffer = buffer.handle, offset = offset, range = range}
}

@(private)
mtp_barrier :: proc(cmd: ^vk.Command) {
	vk.cmd_barrier_compute(cmd)
}

// mtp_submit ends the reusable command buffer, submits it and blocks on its
// reused fence.
@(private)
mtp_submit :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command) -> Qwen4_Mtp_Vk_Error {
	tracy.zone("qwen4.mtp_submit")
	if state.err != .None {
		vk.cmd_abandon_reuse(cmd)
		return state.err
	}
	err := vk.cmd_end_and_submit_reuse(&state.ctx, cmd, &state.submit)
	if err == .None {
		err = vk.cmd_wait_reuse(&state.ctx, &state.submit)
	}
	if err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	return .None
}

// mtp_submit_hybrid_post ends the recorded combine/head buffer in the second
// slot, runs the CPU misses while the GPU-hit submission in `submit` is still
// executing, then submits the combine and blocks on both slots. The pair counts
// as one fence, so a hybrid draft still reports two.
@(private)
mtp_submit_hybrid_post :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, pool: ^tensor.Thread_Pool, cpu_experts: int) -> Qwen4_Mtp_Vk_Error {
	tracy.zone("qwen4.mtp_post")
	if state.err != .None {
		vk.cmd_abandon_reuse(cmd)
		return state.err
	}
	if err := vk.cmd_end_reuse(&state.ctx, cmd, &state.submit_post); err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	if routed_err := qwen4_mtp_vk_host_routed(state, pool, cpu_experts); routed_err != .None {
		// The ended buffer is never submitted; the next `cmd_begin_reuse` resets it.
		return routed_err
	}
	// Host writes to `cpu_partial` and `gate_scalar` happen before this submit,
	// which makes them visible to it; the queue orders it after `submit`.
	err := vk.cmd_submit_reuse(&state.ctx, &state.submit_post)
	if err == .None {
		err = vk.cmd_wait_reuse(&state.ctx, &state.submit_post)
	}
	if err == .None {
		err = vk.cmd_wait_reuse(&state.ctx, &state.submit)
	}
	if err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	return .None
}

// mtp_copy_for_host records a copy of the first `size` bytes of the
// device-local `src` (written by earlier dispatches) into the host-visible
// `dst`. The caller's `cmd_barrier_host_read` makes it readable on the host.
@(private)
mtp_copy_for_host :: proc(cmd: ^vk.Command, src, dst: vk.Buffer, size: u64) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(cmd.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
	region := vulkan.BufferCopy{size = vulkan.DeviceSize(size)}
	vk.gpu_zone(cmd.ctx, cmd.buffer, "copy.mtp_readback", size)
	vulkan.CmdCopyBuffer(cmd.buffer, src.handle, dst.handle, 1, &region)
}

// mtp_bind_set returns the descriptor set for `pipe` over exactly `binds`.
// Every binding is a fixed buffer window, so a set is allocated and written the
// first time it is asked for and served from `state.sets` ever after.
@(private)
mtp_bind_set :: proc(state: ^Qwen4_Mtp_Vk_State, pipe: ^vk.Compute_Pipeline, binds: []Qwen4_Mtp_Vk_Bind) -> vulkan.DescriptorSet {
	if state.err != .None {
		return 0
	}
	if len(binds) != pipe.bindings || len(binds) > QWEN4_MTP_VK_MAX_BINDINGS {
		state.err = .Invalid_Argument
		return 0
	}
	for bind in binds {
		if bind.buffer == 0 || bind.range == 0 {
			state.err = .Invalid_Argument
			return 0
		}
	}
	for &entry in state.sets {
		if entry.pipe == pipe && entry.count == len(binds) && mem.compare_ptrs(&entry.binds[0], &binds[0], len(binds)*size_of(Qwen4_Mtp_Vk_Bind)) == 0 {
			return entry.set
		}
	}
	if len(state.sets) >= QWEN4_MTP_VK_MAX_SETS {
		state.err = .Descriptor_Cache_Full
		return 0
	}
	set, alloc_err := vk.descriptor_arena_allocate(&state.ctx, &state.arena, pipe)
	if alloc_err != .None {
		state.vk_error = alloc_err
		state.err = .Vulkan
		return 0
	}
	infos: [QWEN4_MTP_VK_MAX_BINDINGS]vulkan.DescriptorBufferInfo
	writes: [QWEN4_MTP_VK_MAX_BINDINGS]vulkan.WriteDescriptorSet
	for bind, index in binds {
		infos[index] = vulkan.DescriptorBufferInfo{
			buffer = bind.buffer,
			offset = vulkan.DeviceSize(bind.offset),
			range  = vulkan.DeviceSize(bind.range),
		}
		writes[index] = vulkan.WriteDescriptorSet{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = set,
			dstBinding      = u32(index),
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &infos[index],
		}
	}
	vulkan.UpdateDescriptorSets(state.ctx.device, u32(len(binds)), &writes[0], 0, nil)
	entry := Qwen4_Mtp_Vk_Set{pipe = pipe, count = len(binds), set = set}
	copy(entry.binds[:], binds)
	if _, append_err := append(&state.sets, entry); append_err != nil {
		state.err = .Out_Of_Memory
		return 0
	}
	return set
}

// mtp_bind_pipeline binds the pipeline, its cached set and the push constants.
// It returns false, recording nothing, once `state.err` is set.
@(private)
mtp_bind_pipeline :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	pipe: ^vk.Compute_Pipeline,
	binds: []Qwen4_Mtp_Vk_Bind,
	push: rawptr,
	push_size: int,
) -> bool {
	if state.err != .None {
		return false
	}
	set := mtp_bind_set(state, pipe, binds)
	if state.err != .None {
		return false
	}
	vk.cmd_bind_pipeline(cmd, pipe)
	descriptor := set
	vulkan.CmdBindDescriptorSets(cmd.buffer, .COMPUTE, pipe.layout, 0, 1, &descriptor, 0, nil)
	vk.cmd_push_constants(cmd, pipe, push, u32(push_size))
	return true
}

@(private)
mtp_dispatch :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	pipe: ^vk.Compute_Pipeline,
	binds: []Qwen4_Mtp_Vk_Bind,
	push: rawptr,
	push_size: int,
	groups_x, groups_y: u32,
) {
	if groups_x == 0 {
		return
	}
	if mtp_bind_pipeline(state, cmd, pipe, binds, push, push_size) {
		vk.cmd_dispatch(cmd, groups_x, groups_y)
	}
}

@(private)
mtp_gemv :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	kernel: tensor.DType,
	weight, activation, output: Qwen4_Mtp_Vk_Bind,
	n, k, output_offset: int,
	silu_rows := 0,
) {
	if state.err != .None {
		return
	}
	pipe := &state.pipes.gemv[int(kernel)]
	params, plan, ok := qwen4_vk_hybrid_gemv_plan(kernel, n, k, output_offset, state.ctx.caps.max_compute_workgroup_count, subgroup_size = state.ctx.caps.subgroup_size)
	if !ok || pipe.pipeline == 0 {
		state.err = .Invalid_Argument
		return
	}
	if silu_rows > 0 {
		if !qwen4_vk_hybrid_gemv_supports_fused_silu(kernel, silu_rows) {
			state.err = .Unsupported_Weights
			return
		}
		if kernel == .F32 {
			params.lanes_per_row_log2 = u32(silu_rows)
		} else {
			params.lanes_per_row_log2 |= u32(silu_rows) << 8
		}
	}
	binds := [3]Qwen4_Mtp_Vk_Bind{weight, activation, output}
	if mtp_bind_pipeline(state, cmd, pipe, binds[:], &params, size_of(params)) {
		qwen4_trace_matrix(cmd, kernel, n, k, 1)
		vk.cmd_dispatch_gemv(cmd, plan)
	}
}

@(private)
mtp_gemv_m :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	dtype: tensor.DType,
	weight, activation, output: Qwen4_Mtp_Vk_Bind,
	n, k, m: int,
) {
	if state.err != .None {
		return
	}
	if dtype != .Q4_K && dtype != .Q5_K {
		stride := u64(k)*size_of(f32)
		for stream in 0..<m {
			row := Qwen4_Mtp_Vk_Bind{activation.buffer, activation.offset+u64(stream)*stride, stride}
			mtp_gemv(state, cmd, dtype, weight, row, output, n, k, stream*n)
		}
		return
	}
	base, plan, ok := qwen4_vk_hybrid_gemv_plan(dtype, n, k, 0, state.ctx.caps.max_compute_workgroup_count, subgroup_size = state.ctx.caps.subgroup_size)
	if !ok || m <= 0 || m > 5 {
		state.err = .Invalid_Argument
		return
	}
	params := Qwen4_Vk_Hybrid_Batch_Gemv_M_Params{
		n                  = base.n,
		k                  = base.k,
		output_offset      = 0,
		lanes_per_row_log2 = base.lanes_per_row_log2,
		m                  = u32(m),
		x_offset           = 0,
	}
	binds := [3]Qwen4_Mtp_Vk_Bind{weight, activation, output}
	pipe := &state.pipes.gemv_m_q4 if dtype == .Q4_K else &state.pipes.gemv_m_q5
	if mtp_bind_pipeline(state, cmd, pipe, binds[:], &params, size_of(params)) {
		qwen4_trace_matrix(cmd, dtype, n, k, m)
		vk.cmd_dispatch_gemv(cmd, plan)
	}
}

// qwen4_mtp_vk_record_kv_one records only the KV and indexer cache write for
// one exact target (h_trunk, next_token) pair at absolute position `pos`.
@(private)
qwen4_mtp_vk_record_kv_one :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	pos: int,
	hidden_bind: Qwen4_Mtp_Vk_Bind,
	hidden_offset: u32,
	embed_bind: Qwen4_Mtp_Vk_Bind,
	embed_offset: u32,
	packed_embedding: bool,
	leading_barrier := true,
) {
	gpu := &state.gpu
	b := &state.bufs
	dims := state.dims
	width := dims.width
	streams := dims.streams
	low_rank := dims.low_rank
	in_params := Qwen4_Mtp_Gpu_Input_Params{
		width            = u32(width),
		streams          = u32(streams),
		eps              = dims.eps,
		packed_embedding = u32(packed_embedding),
		hidden_offset    = hidden_offset,
		embed_offset     = embed_offset,
	}
	in_binds := [5]Qwen4_Mtp_Vk_Bind{
		hidden_bind,
		embed_bind,
		mtp_whole(gpu.hidden_norm),
		mtp_whole(gpu.embed_norm),
		mtp_whole(b.x_in),
	}
	vk.cmd_trace_layer(cmd, nil)
	if leading_barrier {
		mtp_barrier(cmd)
	}
	mtp_dispatch(state, cmd, &gpu.input_pipe, in_binds[:], &in_params, size_of(in_params), 1, 1)
	mtp_barrier(cmd)
	block := &state.block
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_eh(state, cmd)
		mtp_barrier(cmd)
		vk.cmd_trace_layer(cmd, state.dims.layer)
		qwen4_mtp_vk_fitq_record_hc_premix(state, cmd, true, false)
		mtp_barrier(cmd)
		qwen4_mtp_vk_fitq_record_qsa_proj(state, cmd, pos, true)
		mtp_barrier(cmd)
		qsa := qwen4_mtp_vk_qsa_params(state, pos)
		mtp_qsa_dispatch(state, cmd, &qsa, 0, u32(dims.n_heads+dims.n_kv), 1)
		mtp_barrier(cmd)
		mtp_qsa_dispatch(state, cmd, &qsa, 1, u32(dims.idx_heads+1), 1)
		mtp_barrier(cmd)
		return
	}
	mtp_gemv_m(state, cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(b.x_in), mtp_whole(b.res), width, 2*width, streams)
	mtp_eh_proj_lora(state, cmd, b.x_in, b.res, streams)
	mtp_barrier(cmd)
	vk.cmd_trace_layer(cmd, state.dims.layer)
	mtp_hc_premix(state, cmd, {block.hc_attn_down_inject.dtype, block.hc_attn_up.dtype}, b.norm_hc_attn, b.normed_attn, b.hc_attn_down, low_rank+streams, b.hc_attn_up, b.raw_attn, b.proj_attn, b.gate_attn, b.mixed_attn)
	mtp_barrier(cmd)
	mtp_gemv(state, cmd, block.attn_k.dtype, mtp_whole(b.attn_k), mtp_whole(b.mixed_attn), mtp_whole(b.key), dims.kv_dim, width, 0)
	mtp_gemv(state, cmd, block.attn_v.dtype, mtp_whole(b.attn_v), mtp_whole(b.mixed_attn), mtp_whole(b.value), dims.kv_dim, width, 0)
	mtp_gemv(state, cmd, block.indexer_k_proj.dtype, mtp_whole(b.idx_k), mtp_whole(b.mixed_attn), mtp_whole(b.index_keys), dims.idx_dim, width, pos*dims.idx_dim)
	mtp_barrier(cmd)
	qsa := qwen4_mtp_vk_qsa_params(state, pos)
	mtp_qsa_dispatch(state, cmd, &qsa, 0, u32(dims.n_heads+dims.n_kv), 1)
	mtp_barrier(cmd)
	mtp_qsa_dispatch(state, cmd, &qsa, 1, u32(dims.idx_heads+1), 1)
	mtp_barrier(cmd)
}

@(private)
mtp_stage_embedding :: proc(dst: []f32, view: Tensor_View, token: i32) -> bool {
	if len(dst) != view.cols || token < 0 || int(token) >= view.rows ||
	   !qwen4_matrix_dtype(view.dtype) || view.cols <= 0 || view.cols%tensor.dtype_block_elements(view.dtype) != 0 {
		return false
	}
	stride := tensor_view_row_bytes(view)
	if stride <= 0 || int(token) >= len(view.data)/stride {
		return false
	}
	if view.dtype == .IQ4_NL {
		copy(mem.slice_to_bytes(dst), view.data[int(token)*stride:][:stride])
	} else {
		cpu.embed_row(view.data, view.dtype, int(token), view.cols, dst)
	}
	return true
}

// mtp_prefill_grow grows the physical caches to `needed` rows before a
// prefill write, draining the shared device first (the prefix copy reads the
// old buffers). A no-op when the caches already hold the range; the caller's
// bound check still guards writes past the logical ceiling.
@(private)
mtp_prefill_grow :: proc(state: ^Qwen4_Mtp_Vk_State, needed: int) -> Qwen4_Mtp_Vk_Error {
	if needed <= state.capacity {
		return .None
	}
	if executor := state.owner_executor; executor != nil {
		if err := qwen4_vk_hybrid_wait_pending(executor); err != .None {
			return .Vulkan
		}
		if err := qwen4_vk_hybrid_drain_promotions(executor); err != .None {
			return .Vulkan
		}
	}
	return qwen4_mtp_vk_ensure_capacity(state, needed)
}

@(private)
mtp_prefill_rows :: proc(state: ^Qwen4_Mtp_Vk_State, remaining: int, row_work: u64, max_rows := QWEN4_MTP_KV_BATCH_MAX) -> int {
	budget := &state.kv_prefill_budget
	policy := vk.submit_policy(state.ctx.low_priority)
	if budget.class_max == 0 || budget.policy != policy || budget.class_max != row_work*u64(max_rows) {
		seed := vk.prefill_seed_work(state.ctx.low_priority)
		budget^ = vk.submit_budget_init(policy, seed, row_work * u64(max_rows))
	}
	return vk.submit_budget_rows(budget^, min(remaining, max_rows), 0, row_work)
}

@(private)
mtp_prefill_submit :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	command: ^vk.Command,
	rows: int,
	row_work: u64,
) -> Qwen4_Mtp_Vk_Error {
	if err := vk.cmd_end_and_submit_reuse(&state.ctx, command, &state.submit); err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	if err := vk.cmd_wait_reuse(&state.ctx, &state.submit); err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	vk.submit_budget_observe(&state.kv_prefill_budget, row_work, rows, state.kv_prefill_timing.duration)
	return .None
}

// qwen4_mtp_vk_prefill_kv_gpu populates MTP KV and indexer cells
// `start_pos ..< start_pos + len(next_tokens)` directly from device-resident
// trunk hidden rows `h_buf[h_row_base ..]` without running MoE or the LM head.
@(private)
qwen4_mtp_vk_prefill_kv_gpu :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	h_buf: ^vk.Buffer,
	h_row_base: int,
	next_tokens: []i32,
	token_embd: Tensor_View,
	start_pos: int,
) -> Qwen4_Mtp_Vk_Error {
	vk.copy_scope("copy.hidden_readback")
	vk.mem_use(.Drafter)
	tracy.zone("qwen4.mtp_prefill")
	if state == nil || !state.ready || state.gpu.active == 0 || len(next_tokens) == 0 {
		return .None
	}
	dims := state.dims
	// A long prompt can outgrow the initial caches. `mtp_prefill_grow` calls
	// `qwen4_mtp_vk_ensure_capacity`, which destroys `executor.batch` and frees
	// `h_buf`'s backing VkBuffer, so copy the live residual rows to host memory
	// first and delegate to `qwen4_mtp_vk_append_kv_host` instead of binding a
	// destroyed buffer.
	if start_pos+len(next_tokens) > state.capacity {
		h_row_bytes := u64(dims.hidden) * size_of(f32)
		if h_buf == nil || h_buf.handle == 0 || h_row_base < 0 ||
		   start_pos != state.pos || start_pos < 0 || start_pos+len(next_tokens) > state.max_seq {
			return .Invalid_Argument
		}
		if u64(h_row_base) > h_buf.size/h_row_bytes ||
		   u64(len(next_tokens)) > h_buf.size/h_row_bytes - u64(h_row_base) {
			return .Invalid_Argument
		}
		stage_rows := min(len(next_tokens), QWEN4_MTP_KV_PREFILL_ROWS)
		stage, stage_err := vk.create_buffer(&state.ctx, u64(stage_rows)*h_row_bytes, .Readback)
		if stage_err != .None {
			return qwen4_mtp_vk_fail(state, stage_err)
		}
		defer vk.destroy_buffer(&state.ctx, &stage)
		host_rows, alloc_err := make([]f32, len(next_tokens)*dims.hidden, state.allocator)
		if alloc_err != nil {
			return .Out_Of_Memory
		}
		defer delete(host_rows, state.allocator)
		for copied := 0; copied < len(next_tokens); {
			take := min(stage_rows, len(next_tokens)-copied)
			copy_bytes := u64(take) * h_row_bytes
			src_off := u64(h_row_base+copied) * h_row_bytes
			if err := vk.copy_buffer(&state.ctx, &stage, h_buf, copy_bytes, 0, src_off); err != .None {
				return qwen4_mtp_vk_fail(state, err)
			}
			mem.copy(&host_rows[copied*dims.hidden], stage.mapped, int(copy_bytes))
			copied += take
		}
		return qwen4_mtp_vk_append_kv_host(state, host_rows, next_tokens, token_embd, start_pos)
	}
	if h_buf == nil || h_buf.handle == 0 || h_row_base < 0 ||
	   start_pos != state.pos || start_pos < 0 || start_pos+len(next_tokens) > state.capacity {
		return .Invalid_Argument
	}
	gpu := &state.gpu
	embed_stride := dims.width
	row_work := u64(dims.hidden) * u64(dims.width)
	// Batch the chunk when the batched KV pipelines are ready. Index-key cache
	// rows are selected by the GEMM push constant, not by a binding offset, so
	// no storage-buffer offset alignment is required.
	batched := state.kv_batch.ready && !state.kv_batch_disabled
	max_rows := batched ? state.kv_batch.rows : QWEN4_MTP_KV_BATCH_MAX
	prefill_tokens := dims.streams
	if batched {
		prefill_tokens = min(len(next_tokens), max_rows)*dims.streams
	}
	if !qwen4_mtp_vk_lora_cache_begin(state) ||
	   !qwen4_mtp_vk_lora_eh_preflight(state, prefill_tokens) {
		return .Invalid_Argument
	}
	state.err = .None
	state.submit.timing = &state.kv_prefill_timing
	defer state.submit.timing = nil
	for offset := 0; offset < len(next_tokens); {
		chunk := mtp_prefill_rows(state, len(next_tokens)-offset, row_work, max_rows)
		raw := mtp_host_f32(gpu.raw_input, chunk*embed_stride)
		for i in 0 ..< chunk {
			staged := false
			if state.fitq.enabled {
				qwen4_fitq_embed_row(state.fitq.token_embd, int(next_tokens[offset+i]), embed_stride, raw[i*embed_stride:][:embed_stride])
				staged = true
			} else {
				staged = mtp_stage_embedding(raw[i*embed_stride:][:embed_stride], token_embd, next_tokens[offset+i])
			}
			if !staged {
				return .Invalid_Argument
			}
		}
		cmd, cmd_err := vk.cmd_begin_reuse(&state.ctx, &state.submit)
		if cmd_err != .None {
			return qwen4_mtp_vk_fail(state, cmd_err)
		}
		state.kv_prefill_timing.duration = {}
		if batched {
			qwen4_mtp_vk_record_kv_batch(
				state, &cmd, start_pos+offset, chunk,
				mtp_whole(h_buf^), u32((h_row_base+offset)*dims.hidden),
				mtp_whole(gpu.raw_input), 0,
				token_embd.dtype == .IQ4_NL,
			)
		}
		for i in 0 ..< (batched ? 0 : chunk) {
			qwen4_mtp_vk_record_kv_one(
				state, &cmd, start_pos+offset+i,
				mtp_whole(h_buf^), u32((h_row_base+offset+i)*dims.hidden),
				mtp_whole(gpu.raw_input), u32(i*embed_stride),
				token_embd.dtype == .IQ4_NL,
				leading_barrier = false,
			)
		}
		if state.err != .None {
			vk.cmd_abandon_reuse(&cmd)
			return state.err
		}
		mtp_prefill_submit(state, &cmd, chunk, row_work) or_return
		offset += chunk
	}
	state.pos = start_pos + len(next_tokens)
	return .None
}

// qwen4_mtp_vk_append_kv_host populates MTP KV and indexer cells from host
// trunk hidden rows `h_rows` paired with `next_tokens` at `start_pos`.
@(private)
qwen4_mtp_vk_append_kv_host :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	h_rows: []f32,
	next_tokens: []i32,
	token_embd: Tensor_View,
	start_pos: int,
) -> Qwen4_Mtp_Vk_Error {
	tracy.zone("qwen4.mtp_prefill")
	if state == nil || !state.ready || state.gpu.active == 0 || len(next_tokens) == 0 {
		return .None
	}
	// A long prompt can outgrow the initial caches: grow (with the device
	// idle) before validating the write range.
	if grow_err := mtp_prefill_grow(state, start_pos+len(next_tokens)); grow_err != .None {
		return grow_err
	}
	dims := state.dims
	if len(h_rows) < len(next_tokens)*dims.hidden || start_pos != state.pos ||
	   start_pos < 0 || start_pos+len(next_tokens) > state.capacity {
		return .Invalid_Argument
	}
	gpu := &state.gpu
	batched := state.kv_batch.ready && !state.kv_batch_disabled && len(next_tokens) >= 2
	max_rows := batched ? min(state.kv_batch.rows, QWEN4_MTP_KV_BATCH_MAX) : QWEN4_MTP_KV_BATCH_MAX
	slot_stride := dims.hidden + dims.width
	row_work := u64(dims.hidden) * u64(dims.width)
	prefill_tokens := min(len(next_tokens), max_rows)*dims.streams if batched else dims.streams
	if !qwen4_mtp_vk_lora_cache_begin(state) ||
	   !qwen4_mtp_vk_lora_eh_preflight(state, prefill_tokens) {
		return .Invalid_Argument
	}
	state.err = .None
	state.submit.timing = &state.kv_prefill_timing
	defer state.submit.timing = nil
	for offset := 0; offset < len(next_tokens); {
		chunk := mtp_prefill_rows(state, len(next_tokens)-offset, row_work, max_rows)
		use_batch := batched && chunk >= 2
		raw := mtp_host_f32(gpu.raw_input, chunk*slot_stride)
		if use_batch {
			embed_base := chunk*dims.hidden
			for i in 0 ..< chunk {
				copy(raw[i*dims.hidden:][:dims.hidden], h_rows[(offset+i)*dims.hidden:][:dims.hidden])
				staged := false
				if state.fitq.enabled {
					qwen4_fitq_embed_row(state.fitq.token_embd, int(next_tokens[offset+i]), dims.width, raw[embed_base+i*dims.width:][:dims.width])
					staged = true
				} else {
					staged = mtp_stage_embedding(raw[embed_base+i*dims.width:][:dims.width], token_embd, next_tokens[offset+i])
				}
				if !staged {
					return .Invalid_Argument
				}
			}
		} else {
			for i in 0 ..< chunk {
				base := i*slot_stride
				copy(raw[base:][:dims.hidden], h_rows[(offset+i)*dims.hidden:][:dims.hidden])
				staged := false
				if state.fitq.enabled {
					qwen4_fitq_embed_row(state.fitq.token_embd, int(next_tokens[offset+i]), dims.width, raw[base+dims.hidden:][:dims.width])
					staged = true
				} else {
					staged = mtp_stage_embedding(raw[base+dims.hidden:][:dims.width], token_embd, next_tokens[offset+i])
				}
				if !staged {
					return .Invalid_Argument
				}
			}
		}
		cmd, cmd_err := vk.cmd_begin_reuse(&state.ctx, &state.submit)
		if cmd_err != .None {
			return qwen4_mtp_vk_fail(state, cmd_err)
		}
		state.kv_prefill_timing.duration = {}
		if use_batch {
			qwen4_mtp_vk_record_kv_batch(
				state, &cmd, start_pos+offset, chunk,
				mtp_whole(gpu.raw_input), 0,
				mtp_whole(gpu.raw_input), u32(chunk*dims.hidden),
				token_embd.dtype == .IQ4_NL,
			)
		} else {
			for i in 0 ..< chunk {
				base := u32(i*slot_stride)
				qwen4_mtp_vk_record_kv_one(
					state, &cmd, start_pos+offset+i,
					mtp_whole(gpu.raw_input), base,
					mtp_whole(gpu.raw_input), base+u32(dims.hidden),
					token_embd.dtype == .IQ4_NL,
					leading_barrier = false,
				)
			}
		}
		if state.err != .None {
			vk.cmd_abandon_reuse(&cmd)
			return state.err
		}
		mtp_prefill_submit(state, &cmd, chunk, row_work) or_return
		offset += chunk
	}
	state.pos = start_pos + len(next_tokens)
	return .None
}

@(private)
mtp_swiglu :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, gate, up, out: Qwen4_Mtp_Vk_Bind, count: int) {
	params := Qwen4_Mtp_Vk_Swiglu_Params{count = u32(count)}
	binds := [3]Qwen4_Mtp_Vk_Bind{gate, up, out}
	mtp_dispatch(state, cmd, &state.pipes.swiglu, binds[:], &params, size_of(params), u32((count+63)/64), 1)
}

// mtp_hc_norm writes both HC activation scales, one workgroup per stream.
@(private)
mtp_hc_norm :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, residual, norm, normed: vk.Buffer) {
	d := state.dims
	params := Qwen4_Mtp_Vk_HC_Params{op = 8, streams = u32(d.streams), width = u32(d.width), low_rank = u32(d.low_rank), eps = d.eps}
	dummy := mtp_whole(state.bufs.dummy)
	binds := [9]Qwen4_Mtp_Vk_Bind{mtp_whole(residual), mtp_whole(norm), dummy, dummy, mtp_whole(normed), mtp_whole(state.bufs.normed_down), dummy, dummy, dummy}
	mtp_dispatch(state, cmd, &state.pipes.hc, binds[:], &params, size_of(params), u32(d.streams), 1)
}

// mtp_hc_post injects the mixer output into every residual stream with
// 2*sigmoid(hc_state[stream]), as qwen4_hc_fused.comp mode 1 does.
@(private)
mtp_hc_post :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, residual: vk.Buffer, input, hc_state: Qwen4_Mtp_Vk_Bind) {
	d := state.dims
	params := Qwen4_Mtp_Vk_HC_Params{op = 1, streams = u32(d.streams), width = u32(d.width), low_rank = u32(d.low_rank), eps = d.eps}
	dummy := mtp_whole(state.bufs.dummy)
	binds := [9]Qwen4_Mtp_Vk_Bind{mtp_whole(residual), dummy, dummy, dummy, dummy, dummy, dummy, hc_state, input}
	mtp_dispatch(state, cmd, &state.pipes.hc_fused, binds[:], &params, size_of(params), 1, u32((d.width+255)/256))
}

// mtp_qsa_split_groups is the grid of attn_qsa_split.bento for `positions` positions
// in view. Zero: attn_qsa operation 4 attends instead.
@(private)
mtp_qsa_split_groups :: proc(d: Qwen4_Mtp_Vk_Dims, positions: int) -> (heads, splits: int) {
	if QWEN4_VK_F32_KV || d.head_dim != 256 || d.n_kv <= 0 || d.n_heads%(8*d.n_kv) != 0 {
		return 0, 0
	}
	return d.n_heads/8, qwen4_vk_hybrid_qsa_decode_splits(min(positions, d.top_k+d.kpool-1))
}

// mtp_qsa_scratch_bytes sizes the buffer of the pool scores, which the partial
// outputs of the split attention use after the selection.
@(private)
mtp_qsa_scratch_bytes :: proc(d: Qwen4_Mtp_Vk_Dims, capacity: int) -> u64 {
	_, splits := mtp_qsa_split_groups(d, capacity)
	return u64(max(1, capacity/max(d.kpool, 1), splits*d.n_heads*(d.head_dim+2)))*size_of(f32)
}

// mtp_qsa_attention scores and selects the pools and attends for the row of `qsa`.
@(private)
mtp_qsa_attention :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, qsa: ^Qwen4_Mtp_Vk_QSA_Params) {
	d := state.dims
	positions := int(qsa.seq_len)
	if positions > d.top_k {
		pools := positions/d.kpool
		if qwen4_vk_qsa_lane_score(d.idx_heads, d.idx_dim) {
			groups, _ := qwen4_vk_qsa_lane_score_grid(pools, 1)
			mtp_qsa_dispatch(state, cmd, qsa, 2, groups, 1, pipe = &state.pipes.qsa_score)
		} else {
			mtp_qsa_dispatch(state, cmd, qsa, 2, u32(pools), 1)
		}
		mtp_barrier(cmd)
		mtp_qsa_dispatch(state, cmd, qsa, 3, 1, 1, pipe = &state.pipes.qsa_select)
		mtp_barrier(cmd)
	}
	heads, splits := mtp_qsa_split_groups(d, positions)
	if splits == 0 {
		mtp_qsa_dispatch(state, cmd, qsa, 4, u32(d.n_heads), 1)
		return
	}
	mtp_qsa_dispatch(state, cmd, qsa, QWEN4_VK_HYBRID_QSA_SPLIT_OP, u32(heads), 1, u32(splits), &state.pipes.qsa_split)
	mtp_barrier(cmd)
	mtp_qsa_dispatch(state, cmd, qsa, 14, u32(d.n_heads), 1, 4)
}

// mtp_qsa_dispatch records one operation of attn_qsa, or of `pipe`, a kernel with the
// same bindings.
@(private)
mtp_qsa_dispatch :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, base: ^Qwen4_Mtp_Vk_QSA_Params,
	operation: u32, groups_x, groups_y: u32, groups_z: u32 = 1, pipe: ^vk.Compute_Pipeline = nil,
) {
	if state.err != .None {
		return
	}
	b := &state.bufs
	params := base^
	params.operation = operation | QWEN4_VK_HYBRID_QSA_FLAGS
	binds := [16]Qwen4_Mtp_Vk_Bind{
		mtp_whole(b.query),
		mtp_whole(b.key),
		mtp_whole(b.value),
		mtp_whole(b.norm_attn_q),
		mtp_whole(b.norm_attn_k),
		mtp_whole(b.k_cache),
		mtp_whole(b.v_cache),
		mtp_whole(b.index_query),
		mtp_whole(b.index_keys),
		mtp_whole(b.norm_idx_q),
		mtp_whole(b.norm_idx_k),
		mtp_whole(b.pool_keys),
		mtp_whole(b.pool_scores),
		mtp_whole(b.token_list),
		mtp_whole(b.attn_context),
		mtp_whole(b.dummy),
	}
	if mtp_bind_pipeline(state, cmd, pipe if pipe != nil else &state.pipes.qsa, binds[:], &params, size_of(params)) {
		// The grid of the scores grows with the context.
		if operation == 2 {
			vk.cmd_describe_dispatch(cmd, batch = 1, ctx = u32(trace_round_ctx(int(params.seq_len), 1)))
		}
		vk.cmd_dispatch(cmd, groups_x, groups_y, groups_z)
	}
}

// mtp_hc_premix runs the HC norm, down projection, SiLU, up projection,
// and stream mix. `down_rows` is low_rank+streams for
// the attention and FFN mixers, which also emit the inject logits into the
// tail of `raw`, and low_rank for the head mixer.
@(private)
mtp_hc_premix :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	dtypes: [2]tensor.DType,
	norm, normed, down_w: vk.Buffer,
	down_rows: int,
	up_w, raw, proj, gate, mixed: vk.Buffer,
	head := false,
) {
	d := state.dims
	mtp_hc_norm(state, cmd, state.bufs.res, norm, normed)
	mtp_barrier(cmd)
	head_down_lora := head && qwen4_mtp_vk_lora_target_active(state, .Hc_Head_Down)
	fused_silu := !head_down_lora && qwen4_vk_hybrid_gemv_supports_fused_silu(dtypes[0], d.low_rank)
	mtp_gemv(state, cmd, dtypes[0], mtp_whole(down_w), mtp_whole(state.bufs.normed_down), mtp_whole(raw), down_rows, d.hidden, 0, d.low_rank if fused_silu else 0)
	if head_down_lora {
		raw_buf := raw
		qwen4_mtp_vk_lora_apply(
			state, cmd, .Hc_Head_Down,
			&state.bufs.normed_down, 0, d.hidden,
			&raw_buf, 0, d.low_rank,
			1,
		)
	}
	mtp_barrier(cmd)
	up_input := mtp_part(raw, 0, u64(d.low_rank*size_of(f32)))
	if !fused_silu {
		mtp_swiglu(state, cmd, up_input, mtp_whole(state.bufs.ones), mtp_whole(proj), d.low_rank)
		mtp_barrier(cmd)
		up_input = mtp_whole(proj)
	}
	mtp_gemv(state, cmd, dtypes[1], mtp_whole(up_w), up_input, mtp_whole(gate), d.hidden, d.low_rank, 0)
	if head && qwen4_mtp_vk_lora_target_active(state, .Hc_Head_Up) {
		raw_buf := raw
		proj_buf := proj
		gate_buf := gate
		up_lora_src := &raw_buf if fused_silu else &proj_buf
		qwen4_mtp_vk_lora_apply(
			state, cmd, .Hc_Head_Up,
			up_lora_src, 0, d.low_rank,
			&gate_buf, 0, d.hidden,
			1,
		)
	}
	mtp_barrier(cmd)
	mtp_hc_mix_gpu(state, cmd, gate, normed, mixed)
	mtp_barrier(cmd)
}

// mtp_hc_mix_gpu computes mixed[c] = sum_s normed[s,c] * sigmoid(gate[s,c]) /
// streams with `qwen4_hc.comp` operation 2. That operation's gate logit is a
// dot product of one up-weight row with the projection; with `low_rank = 1`,
// the gate buffer bound as the up weight and the ones buffer (whose first
// element is 1.0) as the projection, the dot is exactly `gate[row]`, so the
// operation reduces to the stream mix over the unscaled normed buffer.
@(private)
mtp_hc_mix_gpu :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, gate, normed, mixed: vk.Buffer) {
	d := state.dims
	params := Qwen4_Mtp_Vk_HC_Params{op = 2, streams = u32(d.streams), width = u32(d.width), low_rank = 1, eps = d.eps}
	dummy := mtp_whole(state.bufs.dummy)
	binds := [9]Qwen4_Mtp_Vk_Bind{dummy, dummy, dummy, mtp_whole(gate), mtp_whole(normed), mtp_whole(state.bufs.ones), mtp_whole(mixed), dummy, dummy}
	mtp_dispatch(state, cmd, &state.pipes.hc, binds[:], &params, size_of(params), u32((d.width+63)/64), 1)
}

// mtp_kv_batch_load loads the batched KV prefill pipelines. Any failure only
// leaves the per-token path in use.
@(private)
mtp_kv_batch_load :: proc(state: ^Qwen4_Mtp_Vk_State) {
	kb := &state.kv_batch
	if state.fitq.enabled {
		target := &kb.gemm[int(tensor.DType.BF16)]
		if target.pipeline == 0 && mtp_load_matrix(state, target, qwen4_matrix_shader("gemm", .BF16), 3, size_of(vk.Gemm_Params)) != .None {
			return
		}
		_ = mtp_load_matrix(state, &kb.hc_norm, "hc_rows.spv", 9, size_of(Qwen4_Mtp_Vk_HC_Params))
		return
	}
	block := &state.block
	for view in ([6]Tensor_View{block.nextn_eh_proj, block.hc_attn_down_inject, block.hc_attn_up, block.attn_k, block.attn_v, block.indexer_k_proj}) {
		target := &kb.gemm[int(view.dtype)]
		if target.pipeline == 0 && mtp_load_matrix(state, target, qwen4_matrix_shader("gemm", view.dtype), 3, size_of(vk.Gemm_Params)) != .None {
			return
		}
	}
	_ = mtp_load_matrix(state, &kb.hc_norm, "hc_rows.spv", 9, size_of(Qwen4_Mtp_Vk_HC_Params))
}

// mtp_kv_batch_capable reports whether every projection the KV prefill runs
// has a loaded GEMM for its dtype and width.
@(private)
mtp_kv_batch_capable :: proc(state: ^Qwen4_Mtp_Vk_State) -> bool {
	kb := &state.kv_batch
	d := state.dims
	if kb.hc_norm.pipeline == 0 || state.gpu.input_pipe.pipeline == 0 || d.width%4 != 0 {
		return false
	}
	if state.fitq.enabled {
		return kb.gemm[int(tensor.DType.BF16)].pipeline != 0 &&
			qwen4_vk_hybrid_batch_gemm_capable(.BF16, d.width)
	}
	block := &state.block
	checks := [?]struct{dtype: tensor.DType, cols: int}{
		{block.nextn_eh_proj.dtype, 2*d.width},
		{block.hc_attn_down_inject.dtype, d.hidden},
		{block.hc_attn_up.dtype, d.low_rank},
		{block.attn_k.dtype, d.width},
		{block.attn_v.dtype, d.width},
		{block.indexer_k_proj.dtype, d.width},
	}
	for check in checks {
		kernel, kernel_ok := qwen4_vk_hybrid_dtype_kernel(check.dtype)
		if !kernel_ok || kb.gemm[int(kernel)].pipeline == 0 || !qwen4_vk_hybrid_batch_gemm_capable(kernel, check.cols) {
			return false
		}
	}
	return true
}

// mtp_kv_batch_allocate sizes the token-major scratch for `state.kv_batch.rows`
// tokens (about 13 MiB at 64 rows, ~3.3 MiB at 16 rows under tight VRAM).
// Any allocation failure cleanly unwinds and falls back to the per-token path.
@(private)
mtp_kv_batch_allocate :: proc(state: ^Qwen4_Mtp_Vk_State) {
	vk.mem_use(.Drafter)
	kb := &state.kv_batch
	rows := kb.rows
	if rows <= 0 {
		return
	}
	mtp_kv_batch_load(state)
	if !mtp_kv_batch_capable(state) {
		return
	}
	d := state.dims
	owned_before := len(state.owned)
	device_before := state.vram_device_bytes
	host_before := state.vram_host_bytes
	prev_err := state.err
	prev_vk := state.vk_error
	// `kb.gate` is written only after `hc_attn_down` finishes reading `kb.normed_down`,
	// so they safely share one buffer (saves `rows * hidden * 4` bytes).
	buffers := [?]struct{dst: ^vk.Buffer, count: int}{
		{&kb.x_in, rows*d.streams*2*d.width},
		{&kb.res, rows*d.hidden},
		{&kb.normed, rows*d.hidden},
		{&kb.normed_down, rows*d.hidden},
		{&kb.raw, rows*d.low_rank},
		{&kb.proj, rows*d.low_rank},
		{&kb.mixed, rows*d.width},
		{&kb.query, rows*2*d.n_heads*d.head_dim},
		{&kb.key, rows*d.kv_dim},
		{&kb.value, rows*d.kv_dim},
		{&kb.index_query, rows*d.idx_heads*d.idx_dim},
	}
	for entry in buffers {
		mtp_alloc(state, entry.dst, u64(entry.count*size_of(f32)), .Device_Local)
	}
	mtp_alloc(state, &kb.ones, u64(rows*d.low_rank*size_of(f32)), .Staging)
	if state.err != .None {
		for index := len(state.owned) - 1; index >= owned_before; index -= 1 {
			vk.destroy_buffer(&state.ctx, &state.owned[index])
			pop(&state.owned)
		}
		state.vram_device_bytes = device_before
		state.vram_host_bytes = host_before
		state.err = prev_err
		state.vk_error = prev_vk
		kb.x_in, kb.res, kb.normed, kb.normed_down = {}, {}, {}, {}
		kb.raw, kb.proj, kb.gate, kb.mixed = {}, {}, {}, {}
		kb.query, kb.key, kb.value, kb.index_query, kb.ones = {}, {}, {}, {}, {}
		kb.rows = 0
		kb.ready = false
		return
	}
	kb.gate = kb.normed_down
	for &value in mtp_host_f32(kb.ones, rows*d.low_rank) {
		value = 1
	}
	if state.fitq.enabled && !qwen4_mtp_vk_fitq_kv_batch_alloc(state, rows) {
		state.err = prev_err
		state.vk_error = prev_vk
		kb.rows = 0
		kb.ready = false
		return
	}
	kb.ready = true
}

// mtp_gemm records `out[output_offset + t, r] = sum_c w[r, c] * act[t, c]` for
// `tokens` rows of token-major activations with the batched GEMM kernel of
// `dtype`. `output` is always bound whole and `output_offset` is pushed, so the
// descriptor set depends only on the buffers and not on the cache position.
@(private)
mtp_gemm :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, dtype: tensor.DType,
	weight, activation, output: Qwen4_Mtp_Vk_Bind, rows, cols, tokens: int,
	output_offset := 0,
) {
	pipe := &state.kv_batch.gemm[int(dtype)]
	if pipe.pipeline == 0 {
		state.err = .Unsupported_Weights
		return
	}
	if output_offset < 0 || output_offset > int(max(u32)) || tokens <= 0 {
		state.err = .Invalid_Argument
		return
	}
	binds := [3]Qwen4_Mtp_Vk_Bind{weight, activation, output}
	groups_x := u32((rows+127)/128)
	groups_y := u32((tokens+63)/64)
	params := vk.Gemm_Params{
		rows          = u32(rows),
		cols          = u32(cols),
		tokens        = u32(tokens),
		output_offset = u32(output_offset),
	}
	qwen4_trace_matrix(cmd, dtype, rows, cols, tokens)
	mtp_dispatch(state, cmd, pipe, binds[:], &params, size_of(params), groups_x, groups_y)
}

// qwen4_mtp_vk_record_kv_batch is `qwen4_mtp_vk_record_kv_one` for `count`
// consecutive positions starting at `pos`: hidden row `i` starts at float
// `hidden_offset + i*hidden`, its embedding at word `embed_offset + i*width`.
@(private)
qwen4_mtp_vk_record_kv_batch :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	cmd: ^vk.Command,
	pos, count: int,
	hidden_bind: Qwen4_Mtp_Vk_Bind,
	hidden_offset: u32,
	embed_bind: Qwen4_Mtp_Vk_Bind,
	embed_offset: u32,
	packed_embedding: bool,
) {
	gpu := &state.gpu
	b := &state.bufs
	kb := &state.kv_batch
	d := state.dims
	block := &state.block
	dummy := mtp_whole(b.dummy)
	in_params := Qwen4_Mtp_Gpu_Input_Params{
		width            = u32(d.width),
		streams          = u32(d.streams),
		eps              = d.eps,
		packed_embedding = u32(packed_embedding),
		hidden_offset    = hidden_offset,
		embed_offset     = embed_offset,
		hidden_stride    = u32(d.hidden),
		embed_stride     = u32(d.width),
	}
	in_binds := [5]Qwen4_Mtp_Vk_Bind{hidden_bind, embed_bind, mtp_whole(gpu.hidden_norm), mtp_whole(gpu.embed_norm), mtp_whole(kb.x_in)}
	vk.cmd_trace_layer(cmd, nil)
	mtp_dispatch(state, cmd, &gpu.input_pipe, in_binds[:], &in_params, size_of(in_params), 1, u32(count))
	mtp_barrier(cmd)
	if state.fitq.enabled {
		qwen4_mtp_vk_fitq_record_kv_batch(state, cmd, pos, count)
	} else {
		mtp_gemm(state, cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(kb.x_in), mtp_whole(kb.res), d.width, 2*d.width, count*d.streams)
		mtp_eh_proj_lora(state, cmd, kb.x_in, kb.res, count*d.streams)
		mtp_barrier(cmd)
		vk.cmd_trace_layer(cmd, state.dims.layer)
		norm_params := Qwen4_Mtp_Vk_HC_Params{op = 8, streams = u32(d.streams), width = u32(d.width), low_rank = u32(d.low_rank), eps = d.eps}
		norm_binds := [9]Qwen4_Mtp_Vk_Bind{mtp_whole(kb.res), mtp_whole(b.norm_hc_attn), dummy, dummy, mtp_whole(kb.normed), mtp_whole(kb.normed_down), dummy, dummy, dummy}
		mtp_dispatch(state, cmd, &kb.hc_norm, norm_binds[:], &norm_params, size_of(norm_params), u32(d.streams), u32(count))
		mtp_barrier(cmd)
		// Only the low-rank rows of the down/inject projection feed the mix; the
		// inject logits are not needed to fill the KV cache.
		mtp_gemm(state, cmd, block.hc_attn_down_inject.dtype, mtp_whole(b.hc_attn_down), mtp_whole(kb.normed_down), mtp_whole(kb.raw), d.low_rank, d.hidden, count)
		mtp_barrier(cmd)
		mtp_swiglu(state, cmd, mtp_whole(kb.raw), mtp_whole(kb.ones), mtp_whole(kb.proj), count*d.low_rank)
		mtp_barrier(cmd)
		mtp_gemm(state, cmd, block.hc_attn_up.dtype, mtp_whole(b.hc_attn_up), mtp_whole(kb.proj), mtp_whole(kb.gate), d.hidden, d.low_rank, count)
		mtp_barrier(cmd)
		mix_params := Qwen4_Mtp_Vk_HC_Params{op = 5, streams = u32(d.streams), width = u32(d.width), low_rank = 1, eps = d.eps}
		mix_binds := [9]Qwen4_Mtp_Vk_Bind{dummy, dummy, dummy, mtp_whole(kb.gate), mtp_whole(kb.normed), mtp_whole(kb.ones), mtp_whole(kb.mixed), dummy, dummy}
		mtp_dispatch(state, cmd, &state.pipes.hc, mix_binds[:], &mix_params, size_of(mix_params), u32((d.width+63)/64), u32(count))
		mtp_barrier(cmd)
		mtp_gemm(state, cmd, block.attn_k.dtype, mtp_whole(b.attn_k), mtp_whole(kb.mixed), mtp_whole(kb.key), d.kv_dim, d.width, count)
		mtp_gemm(state, cmd, block.attn_v.dtype, mtp_whole(b.attn_v), mtp_whole(kb.mixed), mtp_whole(kb.value), d.kv_dim, d.width, count)
		mtp_gemm(state, cmd, block.indexer_k_proj.dtype, mtp_whole(b.idx_k), mtp_whole(kb.mixed), mtp_whole(b.index_keys), d.idx_dim, d.width, count, pos)
		mtp_barrier(cmd)
	}
	qsa := qwen4_mtp_vk_qsa_params(state, pos)
	qsa.seq_len = u32(pos + count)
	qsa.token_count = u32(count)
	qsa_binds := [16]Qwen4_Mtp_Vk_Bind{
		mtp_whole(kb.query), mtp_whole(kb.key), mtp_whole(kb.value),
		mtp_whole(b.norm_attn_q), mtp_whole(b.norm_attn_k),
		mtp_whole(b.k_cache), mtp_whole(b.v_cache),
		mtp_whole(kb.index_query), mtp_whole(b.index_keys),
		mtp_whole(b.norm_idx_q), mtp_whole(b.norm_idx_k),
		mtp_whole(b.pool_keys), mtp_whole(b.pool_scores), mtp_whole(b.token_list),
		mtp_whole(b.attn_context), dummy,
	}
	for operation in 0 ..< 2 {
		params := qsa
		params.operation = u32(operation) | QWEN4_VK_HYBRID_QSA_FLAGS
		groups_x := u32(d.n_heads + d.n_kv)
		if operation == 1 {
			new_pools := (pos+count)/d.kpool - pos/d.kpool
			groups_x = u32(d.idx_heads + new_pools)
		}
		mtp_dispatch(state, cmd, &state.pipes.qsa, qsa_binds[:], &params, size_of(params), groups_x, u32(count))
		mtp_barrier(cmd)
	}
}
