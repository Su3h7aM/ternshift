package model

import "core:math"
import "core:mem"
import "core:os"
import "core:sys/linux"
import "core:time"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// Qwen4 MTP drafter on Vulkan: the single trained block 40 runs one draft token
// per call. The resident expert bank runs the entire draft in one submission.
// The host expert path uses two submissions and retains all routed experts.
//
// Residency. The block's Q4_K or Q5_K and BF16 projections, the shared expert, the nextn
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
//       (full Q6_K GEMV or the shortlist kernel), GPU argmax over the logits
//       into the mapped partials buffer                          -> wait
//
// The HC down and up projections are Q4_K or Q5_K, which the `qwen4_hc*.comp`
// shaders cannot read (they take f32 weights), so `qwen4_hc_fused.comp`
// `pre_mix` is never used here. The down and up projections run on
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

// QWEN4_MTP_VK_MAX_SETS bounds the distinct descriptor sets the state binds
// (about 75). Every binding is a fixed buffer, so each set is allocated and
// written once, the first time a dispatch uses it, and reused by every later
// step; the arena is never reset.
@(private)
QWEN4_MTP_VK_MAX_SETS :: 160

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

// qwen4_mtp_vk_shared_reserve_bytes reserves space for the Qwen4-35B
// drafter alongside an executor that already holds the Q6_K output head.
// The fixed allowance covers activation scratch, norms and alignment padding.
qwen4_mtp_vk_shared_reserve_bytes :: proc(
	weights: ^Qwen4_Mtp_Weights,
	max_seq: int,
	resident_experts := 0,
) -> (bytes: u64, err: Qwen4_Mtp_Vk_Error) {
	SCRATCH_BYTES :: u64(12 << 20)
	if weights == nil || max_seq <= 0 || resident_experts < 0 {
		return 0, .Invalid_Argument
	}
	dims := qwen4_mtp_vk_dims(&weights.cfg) or_return
	block := &weights.block
	if !qwen4_mtp_vk_block_supported(block, dims) {
		return 0, .Unsupported_Weights
	}
	cache_words := u64(max_seq)*(2*u64(dims.kv_dim) + u64(dims.idx_dim)) +
		u64(max(1, max_seq/dims.kpool))*(u64(dims.idx_dim) + 1) +
		u64(qwen4_vk_qsa_list_words(max_seq, dims.kpool))
	bank := qwen4_mtp_gpu_bank_layout(dims, qwen4_mtp_expert_dtypes(block), resident_experts, 0)
	dense_bytes := u64(len(block.indexer_q_proj.data)+len(block.indexer_k_proj.data)) + 2*QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
	for view in qwen4_mtp_k_projections(block) {
		dense_bytes += u64(len(view.data)) + QWEN4_MTP_VK_WEIGHT_TAIL_BYTES
	}
	router_bytes := u64(dims.experts+1)*u64(dims.width)*size_of(f32)
	return SCRATCH_BYTES + dense_bytes + router_bytes + cache_words*size_of(f32) + bank.bytes, .None
}

@(private)
QWEN4_MTP_VK_DUMMY_BYTES :: u64(256)

// QWEN4_MTP_VK_ARGMAX_LANES and QWEN4_MTP_VK_ARGMAX_PER_THREAD mirror LANES
// and PER_THREAD in shaders/lfm3_argmax.comp: one argmax workgroup covers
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
	Vulkan,
}

// Qwen4_Mtp_Vk_Options configures a drafter.
//
// `ctx` borrows an existing Vulkan context; its handles are copied and the
// caller keeps ownership. Without it a private context is created and destroyed
// with the state. `shared_output` borrows an `output.weight` buffer of Q6_K rows
// (vocab x width) already resident in that context. Without it the head is
// uploaded and owned here. `shortlist_capacity` bounds the shortlist length
// (default: the vocabulary size). `router_mode` enables optional Q8_0 routing
// for the legacy Q5_K host-expert drafter. GSQ-RCO and GPU experts use F32.
Qwen4_Mtp_Vk_Options :: struct {
	ctx:                ^vk.Compute_Context,
	shared_output:      ^vk.Buffer,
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
	gemv_q4:   vk.Compute_Pipeline,
	gemv_m_q4: vk.Compute_Pipeline,
	gemv_q5:   vk.Compute_Pipeline,
	gemv_m_q5: vk.Compute_Pipeline,
	gemv_q6:   vk.Compute_Pipeline,
	gemv_bf16: vk.Compute_Pipeline,
	gemv_q8:   vk.Compute_Pipeline,
	gemv_f32:  vk.Compute_Pipeline,
	route:     vk.Compute_Pipeline,
	hc:        vk.Compute_Pipeline,
	hc_fused:  vk.Compute_Pipeline,
	qsa:       vk.Compute_Pipeline,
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
	gemm:          [5]vk.Compute_Pipeline, // Q4_K, Q5_K, Q6_K, Q8_0, BF16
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
	// Caches, device-local, indexed by absolute position.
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
	// submissions. `res`, `logits` and `argmax_partials` are read after the
	// second submission only as described on `qwen4_mtp_vk_step`. Every other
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

// Qwen4_Mtp_Vk_Profile accumulates wall-clock nanoseconds over every draft since
// init. `pre_ns` and `post_ns` cover the two blocking submissions, GPU time
// included, and `fences` counts them (two per draft). `route_ns` is the host
// router time and `routed_ns` the host routed-expert time; both run between
// the submissions.
Qwen4_Mtp_Vk_Profile :: struct {
	drafts:   u64,
	fences:   u64,
	total_ns: u64,
	pre_ns:   u64,
	post_ns:  u64,
	routed_ns: u64,
	route_ns: u64,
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
	ready:              bool,
	output_owned:       bool,
	dims:               Qwen4_Mtp_Vk_Dims,
	block:              Qwen4_Block_Weights,
	hnorm_host:         []f32,
	enorm_host:         []f32,
	router_gate:        []f32,
	router_mode:        Qwen4_Router_Mode,
	router_quantized:   Qwen4_Router_Cpu_Quantized,
	router_scratch:     cpu.Scratch,
	gpu:                Qwen4_Mtp_Gpu_State,
	shared_gate_inp:    []f32,
	pipes:              Qwen4_Mtp_Vk_Pipelines,
	bufs:               Qwen4_Mtp_Vk_Buffers,
	owned:              [dynamic]vk.Buffer,
	submit:             vk.Command_Resources,
	kv_prefill_budget:  vk.Submit_Budget,
	kv_prefill_timing:  vk.Submission_Sample,
	arena:              vk.Descriptor_Arena,
	sets:               [dynamic]Qwen4_Mtp_Vk_Set,
	moe:                Qwen4_Moe_Cpu_Scratch,
	route_ids:          [QWEN4_MTP_VK_MAX_TOP_K]i32,
	route_weights:      [QWEN4_MTP_VK_MAX_TOP_K]f32,
	route_logits:       [QWEN4_MTP_VK_MAX_EXPERTS]f32,
	route_refs:         [QWEN4_MTP_VK_MAX_TOP_K]Qwen4_Moe_Cpu_Expert_Ref,
	max_seq:            int,
	pos:                int,
	shortlist_capacity: int,
	profile:            Qwen4_Mtp_Vk_Profile,
	vram_device_bytes:  u64,
	vram_host_bytes:    u64,
	err:                Qwen4_Mtp_Vk_Error,
	vk_error:           vk.Vk_Error,
}

@(private)
Qwen4_Mtp_Vk_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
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
Qwen4_Mtp_Vk_QSA_Params :: struct #packed {
	operation:   u32,
	seq_len:     u32,
	pos_offset:  u32,
	token_count: u32,
	max_seq:     u32,
	n_head:      u32,
	n_head_kv:   u32,
	head_dim:    u32,
	idx_heads:   u32,
	idx_dim:     u32,
	kpool:       u32,
	top_k:       u32,
	pool_top_k:  u32,
	n_rot:       u32,
	freq_base:   f32,
	eps:         f32,
	scale:       f32,
	// Token slice; zero means the whole batch (see qwen4_qsa_batch.bento).
	token_base:  u32,
	slice_rows:  u32,
}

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
}

// Layout of shaders/lfm3_argmax.comp push constants.
@(private)
Qwen4_Mtp_Vk_Argmax_Params :: struct #packed {
	count:    u32,
	groups:   u32,
	stride:   u32,
	reserved: u32,
}

#assert(size_of(Qwen4_Mtp_Vk_Gemv_Params) == 16)
#assert(size_of(Qwen4_Mtp_Vk_HC_Params) == 20)
#assert(size_of(Qwen4_Mtp_Vk_QSA_Params) == 76)
#assert(size_of(Qwen4_Mtp_Vk_Combine_Params) == 12)
#assert(size_of(Qwen4_Mtp_Vk_Shortlist_Params) == 8)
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

	built: Qwen4_Mtp_Vk_State
	built.allocator = allocator
	built.kv_batch_disabled = os.get_env("TERNSHIFT_QWEN4_MTP_KV_PER_TOKEN", context.temp_allocator) != ""
	built.dims = dims
	built.block = weights.block
	built.max_seq = max_seq
	if weights.block.nextn_eh_proj.dtype == .Q5_K &&
	   (options.router_mode == .Q8_0_GPU || options.router_mode == .Q8_0_Host) {
		built.router_mode = options.router_mode
	}
	built.shortlist_capacity = dims.vocab
	if options.shortlist_capacity > 0 {
		built.shortlist_capacity = options.shortlist_capacity
	}
	defer if err != .None {
		qwen4_mtp_vk_destroy(&built, loc)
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
	if !qwen4_mtp_vk_block_supported(&built.block, dims) || weights.output.dtype != .Q6_K ||
		weights.output.rows != dims.vocab || weights.output.cols != dims.width {
		return .Unsupported_Weights
	}
	if gpu_err := qwen4_mtp_gpu_configure(&built, options.gpu); gpu_err != .None {
		return gpu_err
	}
	built.owned = make([dynamic]vk.Buffer, 0, 96, allocator, loc)
	built.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, QWEN4_MTP_VK_MAX_SETS, allocator, loc)

	if load_err := qwen4_mtp_vk_load_pipelines(&built); load_err != .None {
		return load_err
	}
	if upload_err := qwen4_mtp_vk_upload(&built, weights, options); upload_err != .None {
		return upload_err
	}
	if alloc_err := qwen4_mtp_vk_allocate(&built, pool, loc); alloc_err != .None {
		return alloc_err
	}
	built.submit.phase = .MTP
	last_result := built.ctx.last_result
	built.kv_prefill_timing.queries, _ = vk.create_timestamp_queries(&built.ctx, 2)
	built.ctx.last_result = last_result
	built.ready = true
	state^ = built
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
		_ = vk.destroy_command_resources(&state.ctx, &state.submit)
		vk.destroy_timestamp_queries(&state.ctx, &state.kv_prefill_timing.queries)
		vk.descriptor_arena_destroy(&state.ctx, &state.arena)
		for &buffer in state.owned {
			vk.destroy_buffer(&state.ctx, &buffer)
		}
		pipelines := [?]^vk.Compute_Pipeline{
			&state.pipes.gemv_q4,
			&state.pipes.gemv_m_q4,
			&state.pipes.gemv_q5,
			&state.pipes.gemv_m_q5,
			&state.pipes.gemv_q6,
			&state.pipes.gemv_bf16,
			&state.pipes.gemv_q8,
			&state.pipes.gemv_f32,
			&state.pipes.route,
			&state.pipes.hc,
			&state.pipes.hc_fused,
			&state.pipes.qsa,
			&state.pipes.swiglu,
			&state.pipes.combine,
			&state.pipes.shortlist,
			&state.pipes.argmax,
			&state.gpu.input_pipe,
			&state.gpu.route_pipe,
			&state.gpu.project_q4,
			&state.gpu.project_q5,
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
) -> (result: Qwen4_Mtp_Vk_Result, err: Qwen4_Mtp_Vk_Error) {
	if state == nil || !state.ready {
		return {}, .Invalid_Argument
	}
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
	if state.pos+catchup_count >= state.max_seq {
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
		logit_count = len(shortlist_ids)
	}
	if logits_out != nil && len(logits_out) != logit_count {
		return {}, .Invalid_Argument
	}
	if h_nextn_out != nil && len(h_nextn_out) != dims.hidden {
		return {}, .Invalid_Argument
	}

	state.err = .None
	step_start := time.tick_now()
	defer state.profile.total_ns += mtp_elapsed(step_start)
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
			if !mtp_stage_embedding(raw[base+hidden:][:width], token_embd, catchup_tokens[i]) {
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
				token_embd.dtype == .IQ4_NL,
			)
		}
	}
	pos := state.pos + catchup_count
	if gpu_moe {
		qwen4_mtp_gpu_record_input(state, &cmd, h_trunk, next_embedding, reuse_hidden, packed_embedding)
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
	mtp_gemv_m(state, &cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(b.x_in), mtp_whole(b.res), width, 2*width, streams)
	mtp_barrier(&cmd)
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
	mtp_gemv(state, &cmd, .BF16, mtp_whole(b.idx_q), mtp_whole(b.mixed_attn), mtp_whole(b.index_query), dims.idx_heads*dims.idx_dim, width, 0)
	mtp_gemv(state, &cmd, .BF16, mtp_whole(b.idx_k), mtp_whole(b.mixed_attn), mtp_whole(b.index_keys), dims.idx_dim, width, pos*dims.idx_dim)
	mtp_barrier(&cmd)
	qsa := qwen4_mtp_vk_qsa_params(state, pos)
	mtp_qsa_dispatch(state, &cmd, &qsa, 0, u32(dims.n_heads+dims.n_kv), 1)
	mtp_barrier(&cmd)
	mtp_qsa_dispatch(state, &cmd, &qsa, 1, u32(dims.idx_heads+1), 1)
	mtp_barrier(&cmd)
	seq_len := pos + 1
	pool_count := seq_len / dims.kpool
	if pool_count > 0 {
		mtp_qsa_dispatch(state, &cmd, &qsa, 2, u32(pool_count), 1)
		mtp_barrier(&cmd)
	}
	mtp_qsa_dispatch(state, &cmd, &qsa, 3, 1, 1)
	mtp_barrier(&cmd)
	mtp_qsa_dispatch(state, &cmd, &qsa, 4, u32(dims.n_heads), 1)
	mtp_barrier(&cmd)
	mtp_gemv(state, &cmd, block.attn_output.dtype, mtp_whole(b.attn_out), mtp_whole(b.attn_context), mtp_whole(b.attn_layer), width, dims.n_heads*head_dim, 0)
	mtp_barrier(&cmd)
	mtp_hc_post(state, &cmd, b.res, mtp_whole(b.attn_layer), mtp_part(b.raw_attn, u64(low_rank*size_of(f32)), u64(streams*size_of(f32))))
	mtp_barrier(&cmd)
	mtp_hc_premix(state, &cmd, {block.hc_ffn_down_inject.dtype, block.hc_ffn_up.dtype}, b.norm_hc_ffn, b.normed_ffn, b.hc_ffn_down, low_rank+streams, b.hc_ffn_up, b.raw_ffn, b.proj_ffn, b.gate_ffn, b.mixed_ffn)
	mtp_barrier(&cmd)
	if gpu_moe {
		qwen4_mtp_gpu_record_experts(state, &cmd)
	} else {
		if state.router_mode == .Q8_0_GPU {
			mtp_gemv(state, &cmd, .Q8_0, mtp_whole(b.router), mtp_whole(b.mixed_ffn), mtp_whole(b.router_logits), dims.experts, width, 0)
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
		if submit_err := mtp_submit(state, &cmd, &state.profile.pre_ns); submit_err != .None {
			return {}, submit_err
		}
		if routed_err := qwen4_mtp_vk_host_experts(state, pool); routed_err != .None {
			return {}, routed_err
		}
		cmd, cmd_err = vk.cmd_begin_reuse(&state.ctx, &state.submit)
		if cmd_err != .None {
			return {}, qwen4_mtp_vk_fail(state, cmd_err)
		}
	}

	mtp_gemv(state, &cmd, block.ffn_gate_shexp.dtype, mtp_whole(b.sh_gate), mtp_whole(b.mixed_ffn), mtp_whole(b.sh_gate_out), dims.shared_ff, width, 0)
	mtp_gemv(state, &cmd, block.ffn_up_shexp.dtype, mtp_whole(b.sh_up), mtp_whole(b.mixed_ffn), mtp_whole(b.sh_up_out), dims.shared_ff, width, 0)
	mtp_barrier(&cmd)
	mtp_swiglu(state, &cmd, mtp_whole(b.sh_gate_out), mtp_whole(b.sh_up_out), mtp_whole(b.sh_act), dims.shared_ff)
	mtp_barrier(&cmd)
	mtp_gemv(state, &cmd, block.ffn_down_shexp.dtype, mtp_whole(b.sh_down), mtp_whole(b.sh_act), mtp_whole(b.sh_out), width, dims.shared_ff, 0)
	mtp_barrier(&cmd)
	combine := Qwen4_Mtp_Vk_Combine_Params{width = u32(width), gpu_experts = u32(gpu.active), has_cpu_partial = u32(!gpu_moe)}
	combine_binds := [6]Qwen4_Mtp_Vk_Bind{mtp_whole(b.dummy), mtp_whole(b.dummy), mtp_whole(b.sh_out), mtp_whole(b.gate_scalar), mtp_whole(b.cpu_partial), mtp_whole(b.ffn_layer)}
	if gpu_moe {
		combine_binds[0] = mtp_whole(gpu.outputs)
		combine_binds[1] = mtp_whole(gpu.weights)
		combine_binds[4] = mtp_whole(b.dummy)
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
	mtp_hc_premix(state, &cmd, {block.nextn_hc_head_down.dtype, block.nextn_hc_head_up.dtype}, b.norm_hc_head, b.normed_head, b.hc_head_down, low_rank, b.hc_head_up, b.raw_head, b.proj_head, b.gate_head, b.head_vec)
	mtp_barrier(&cmd)

	// The LM head, exact over the full vocabulary or over the shortlist.
	shortlist_len := len(shortlist_ids)
	if shortlist_len == 0 {
		mtp_gemv(state, &cmd, .Q6_K, mtp_whole(b.output), mtp_whole(b.head_vec), mtp_whole(b.logits), dims.vocab, width, 0)
	} else {
		copy(mtp_host_u32(b.shortlist_ids, shortlist_len), shortlist_ids)
		params := Qwen4_Mtp_Vk_Shortlist_Params{shortlist_len = u32(shortlist_len), cols = u32(width)}
		shortlist_binds := [4]Qwen4_Mtp_Vk_Bind{mtp_whole(b.output), mtp_whole(b.head_vec), mtp_whole(b.shortlist_ids), mtp_whole(b.logits)}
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
	mtp_barrier(&cmd)
	mtp_argmax_dispatch(state, &cmd, logit_count)
	if gpu_moe {
		mtp_barrier(&cmd)
		finish := Qwen4_Mtp_Gpu_Finish_Params{
			groups = u32(qwen4_mtp_vk_argmax_groups(logit_count)),
			logit_count = u32(logit_count),
		}
		binds := [3]Qwen4_Mtp_Vk_Bind{mtp_whole(b.argmax_partials), mtp_whole(gpu.winner), mtp_whole(b.logits)}
		mtp_dispatch(state, &cmd, &gpu.finish_pipe, binds[:], &finish, size_of(finish), 1, 1)
	}
	vk.cmd_barrier_host_read(&cmd)
	if submit_err := mtp_submit(state, &cmd, &state.profile.post_ns); submit_err != .None {
		return {}, submit_err
	}

	argmax_index: int
	argmax_value: f32
	draft_prob: f32 = 1.0
	if gpu_moe {
		winner := mtp_host_u32(gpu.winner, 4)
		argmax_index = int(winner[1])
		argmax_value = qwen4_mtp_vk_ordered_key_to_f32(winner[0])
		draft_prob = transmute(f32)winner[2]
	} else {
		argmax_index, argmax_value = qwen4_mtp_vk_argmax_result(state, logit_count)
	}
	draft_token := i32(argmax_index)
	if shortlist_len > 0 {
		draft_token = i32(shortlist_ids[argmax_index])
	}
	result = Qwen4_Mtp_Vk_Result{
		draft_token  = draft_token,
		argmax_index = argmax_index,
		argmax_value = argmax_value,
		draft_prob   = draft_prob,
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
	state.profile.drafts += 1
	return result, .None
}

// qwen4_mtp_vk_profile_reset clears the accumulated profile counters.
qwen4_mtp_vk_profile_reset :: proc(state: ^Qwen4_Mtp_Vk_State) {
	if state != nil {
		state.profile = {}
	}
}

@(private)
mtp_elapsed :: proc(start: time.Tick) -> u64 {
	return u64(time.duration_nanoseconds(time.tick_diff(start, time.tick_now())))
}

// qwen4_mtp_vk_argmax_groups is the workgroup count `lfm3_argmax.comp` needs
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

// qwen4_mtp_vk_argmax_result finishes the GPU argmax on the host over the
// mapped partials for `count` logits. Ordered-bit keys compare as unsigned
// integers, so the finish is a plain max over one candidate per workgroup and
// reads nothing beyond those partials. It returns the winning index into the
// logits vector and the logit value there (the key inverted back to floats).
@(private)
qwen4_mtp_vk_argmax_result :: proc(state: ^Qwen4_Mtp_Vk_State, count: int) -> (index: int, value: f32) {
	groups := qwen4_mtp_vk_argmax_groups(count)
	partials := mtp_host_u32(state.bufs.argmax_partials, groups*2)
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< groups {
		key := partials[group*2]
		if key > best_key {
			best_key = key
			best_index = partials[group*2 + 1]
		}
	}
	return int(best_index), qwen4_mtp_vk_ordered_key_to_f32(best_key)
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
qwen4_mtp_k_projections :: proc(block: ^Qwen4_Block_Weights) -> [14]Tensor_View {
	return {
		block.nextn_eh_proj, block.attn_q, block.attn_k, block.attn_v, block.attn_output,
		block.hc_attn_down_inject, block.hc_attn_up, block.hc_ffn_down_inject, block.hc_ffn_up,
		block.nextn_hc_head_down, block.nextn_hc_head_up, block.ffn_gate_shexp, block.ffn_up_shexp,
		block.ffn_down_shexp,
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
	for view in qwen4_mtp_k_projections(block) {
		if !qwen4_mtp_k_projection(view) {
			return false
		}
	}
	for view, index in ([3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}) {
		cols := dims.ff if index == 2 else dims.width
		rows := dims.width if index == 2 else dims.ff
		if view.cols != cols || view.rows != rows*dims.experts || expert_slice_count(view) != dims.experts ||
		   !qwen4_mtp_k_projection(view) {
			return false
		}
	}
	return block.indexer_q_proj.dtype == .BF16 && block.indexer_k_proj.dtype == .BF16 &&
		block.ffn_gate_inp.dtype == .F32 && block.ffn_gate_inp_shexp.dtype == .F32
}

@(private)
qwen4_mtp_k_projection :: proc(view: Tensor_View) -> bool {
	return (view.dtype == .Q4_K || view.dtype == .Q5_K) && view.cols%quant.QK_K == 0 &&
		len(view.data) == view.rows*tensor_view_row_bytes(view)
}

@(private)
qwen4_mtp_vk_host_experts :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool) -> Qwen4_Mtp_Vk_Error {
	b := &state.bufs
	dims := state.dims
	width := dims.width
	mixed_ffn := mtp_host_f32(b.mixed_ffn, width)
	top := dims.top_k_experts
	route_start := time.tick_now()
	switch state.router_mode {
	case .Q8_0_GPU:
		mem.copy(&state.route_ids[0], b.router_ids.mapped, top*size_of(i32))
		mem.copy(&state.route_weights[0], b.router_weights.mapped, top*size_of(f32))
	case .Q8_0_Host:
		if !qwen4_router_cpu_quantized_route_batch(
			&state.router_quantized, mixed_ffn, 1, top, state.route_ids[:top],
			state.route_weights[:top], state.route_logits[:dims.experts], &state.router_scratch, pool,
		) {
			return .Invalid_Argument
		}
	case .F32_Host, .F32_GPU:
		if !qwen4_router_cpu_route_batch(
			state.router_gate, mixed_ffn, 1, width, dims.experts, top,
			state.route_ids[:top], state.route_weights[:top], state.route_logits[:dims.experts], pool,
		) {
			return .Invalid_Argument
		}
	}
	gate_dot: f32
	for value, index in state.shared_gate_inp[:width] {
		gate_dot += value * mixed_ffn[index]
	}
	mtp_host_f32(b.gate_scalar, 1)[0] = gate_dot
	for slot in 0 ..< top {
		state.route_refs[slot] = {expert_id = int(state.route_ids[slot]), weight = state.route_weights[slot]}
	}
	state.profile.route_ns += mtp_elapsed(route_start)

	cpu_partial := mtp_host_f32(b.cpu_partial, width)
	mem.zero_slice(cpu_partial)
	routed_start := time.tick_now()
	routed_ok := qwen4_moe_cpu_run_decode(&state.moe, &state.block, dims.layer, mixed_ffn, state.route_refs[:top], cpu_partial, pool)
	state.profile.routed_ns += mtp_elapsed(routed_start)
	return .None if routed_ok else .Invalid_Argument
}

@(private)
qwen4_mtp_vk_load_pipelines :: proc(state: ^Qwen4_Mtp_Vk_State) -> Qwen4_Mtp_Vk_Error {
	names := [?]string{
		"gemv_q5_k.spv",
		"lfm3_gemv_m_q5_k.spv",
		"gemv_q6_k.spv",
		"gemv_bf16.spv",
		"qwen4_hc.spv",
		"qwen4_hc_fused.spv",
		"qwen4_qsa_batch.spv",
		"lfm3_swiglu.spv",
		"qwen4_moe_combine.spv",
		"qwen4_lmhead_shortlist_q6_k.spv",
		"lfm3_argmax.spv",
		"gemv_q8_0.spv",
		"qwen4_moe_route_batch.spv",
		"qwen4_mtp_input.spv",
		"qwen4_mtp_route.spv",
		"qwen4_moe_batched_down.spv",
		"qwen4_mtp_argmax_finish.spv",
		"gemv_q4_k.spv",
		"lfm3_gemv_m_q4_k.spv",
		"qwen4_gemv_f32.spv",
		"qwen4_mtp_experts_q4_k.spv",
	}
	bindings := [len(names)]int{3, 3, 3, 3, 9, 9, 16, 3, 6, 4, 2, 3, 3, 5, 6, 4, 3, 3, 3, 3, 4}
	push := [len(names)]u32{
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params),
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Mtp_Vk_HC_Params),
		size_of(Qwen4_Mtp_Vk_HC_Params),
		size_of(Qwen4_Mtp_Vk_QSA_Params),
		size_of(Qwen4_Mtp_Vk_Swiglu_Params),
		size_of(Qwen4_Mtp_Vk_Combine_Params),
		size_of(Qwen4_Mtp_Vk_Shortlist_Params),
		size_of(Qwen4_Mtp_Vk_Argmax_Params),
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Vk_Hybrid_Route_Params),
		size_of(Qwen4_Mtp_Gpu_Input_Params),
		size_of(Qwen4_Mtp_Gpu_Route_Params),
		size_of(Qwen4_Vk_Hybrid_Batched_Down_Params),
		size_of(Qwen4_Mtp_Gpu_Finish_Params),
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Vk_Hybrid_Batch_Gemv_M_Params),
		size_of(Qwen4_Mtp_Vk_Gemv_Params),
		size_of(Qwen4_Vk_Hybrid_Batched_Down_Params),
	}
	pipes := [len(names)]^vk.Compute_Pipeline{
		&state.pipes.gemv_q5,
		&state.pipes.gemv_m_q5,
		&state.pipes.gemv_q6,
		&state.pipes.gemv_bf16,
		&state.pipes.hc,
		&state.pipes.hc_fused,
		&state.pipes.qsa,
		&state.pipes.swiglu,
		&state.pipes.combine,
		&state.pipes.shortlist,
		&state.pipes.argmax,
		&state.pipes.gemv_q8,
		&state.pipes.route,
		&state.gpu.input_pipe,
		&state.gpu.route_pipe,
		&state.gpu.project_q5,
		&state.gpu.finish_pipe,
		&state.pipes.gemv_q4,
		&state.pipes.gemv_m_q4,
		&state.pipes.gemv_f32,
		&state.gpu.project_q4,
	}
	gpu_moe := state.gpu.active > 0
	project_q4, project_q5 := false, false
	if gpu_moe {
		for dtype in state.gpu.project_dtypes {
			project_q4 ||= dtype == .Q4_K
			project_q5 ||= dtype == .Q5_K
		}
	}
	for name, index in names {
		pipe_target := pipes[index]
		if (pipe_target == &state.pipes.gemv_q8 && (gpu_moe || state.router_mode != .Q8_0_GPU)) ||
		   (pipe_target == &state.pipes.gemv_f32 && !gpu_moe) ||
		   (pipe_target == &state.pipes.route && (gpu_moe || state.router_mode != .Q8_0_GPU)) ||
		   (pipe_target == &state.gpu.project_q4 && !project_q4) ||
		   (pipe_target == &state.gpu.project_q5 && !project_q5) ||
		   (!gpu_moe && (pipe_target == &state.gpu.input_pipe || pipe_target == &state.gpu.route_pipe ||
		    pipe_target == &state.gpu.finish_pipe)) {
			continue
		}
		shader, load_err := vk.load_shader(name, state.allocator, &state.ctx)
		if load_err != .None {
			state.vk_error = load_err
			return .Vulkan
		}
		pipe, pipe_err := vk.create_compute_pipeline(&state.ctx, shader, bindings[index], push[index])
		vk.destroy_shader(&shader, state.allocator)
		if pipe_err != .None {
			state.vk_error = pipe_err
			return .Vulkan
		}
		pipe_target^ = pipe
	}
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

@(private)
qwen4_mtp_vk_upload :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	weights: ^Qwen4_Mtp_Weights,
	options: Qwen4_Mtp_Vk_Options,
) -> Qwen4_Mtp_Vk_Error {
	b := &state.bufs
	block := &state.block
	mtp_alloc(state, &b.staging, QWEN4_MTP_VK_STAGING_CHUNK_BYTES, .Staging)
	mtp_upload(state, &b.eh_proj, block.nextn_eh_proj.data)
	mtp_upload(state, &b.attn_q, block.attn_q.data)
	mtp_upload(state, &b.attn_k, block.attn_k.data)
	mtp_upload(state, &b.attn_v, block.attn_v.data)
	mtp_upload(state, &b.attn_out, block.attn_output.data)
	mtp_upload(state, &b.idx_q, block.indexer_q_proj.data)
	mtp_upload(state, &b.idx_k, block.indexer_k_proj.data)
	mtp_upload(state, &b.hc_attn_down, block.hc_attn_down_inject.data)
	mtp_upload(state, &b.hc_attn_up, block.hc_attn_up.data)
	mtp_upload(state, &b.hc_ffn_down, block.hc_ffn_down_inject.data)
	mtp_upload(state, &b.hc_ffn_up, block.hc_ffn_up.data)
	mtp_upload(state, &b.hc_head_down, block.nextn_hc_head_down.data)
	mtp_upload(state, &b.hc_head_up, block.nextn_hc_head_up.data)
	mtp_upload(state, &b.sh_gate, block.ffn_gate_shexp.data)
	mtp_upload(state, &b.sh_up, block.ffn_up_shexp.data)
	mtp_upload(state, &b.sh_down, block.ffn_down_shexp.data)
	if options.shared_output != nil {
		expected := u64(weights.output.rows) * u64(tensor.dtype_byte_size(.Q6_K, weights.output.cols))
		if options.shared_output.size < expected {
			return .Unsupported_Weights
		}
		b.output = options.shared_output^
	} else {
		mtp_upload(state, &b.output, weights.output.data)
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
	if !hnorm_ok || !enorm_ok || !router_ok || !shared_ok {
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
			mtp_upload(state, &b.router, mem.slice_to_bytes(table.blocks))
			qwen4_router_cpu_quantized_destroy(&table)
			mtp_drop_tensor_pages(block.ffn_gate_inp)
		} else {
			state.router_quantized = table
			if scratch_err := cpu.scratch_init(&state.router_scratch, state.dims.width, 1, state.allocator); scratch_err != nil {
				return .Out_Of_Memory
			}
		}
	} else {
		state.router_gate = router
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
	d := state.dims
	b := &state.bufs
	pool_cap := max(1, state.max_seq/d.kpool)
	mtp_alloc(state, &b.k_cache, u64(state.max_seq*d.kv_dim*size_of(f32)), .Device_Local)
	mtp_alloc(state, &b.v_cache, u64(state.max_seq*d.kv_dim*size_of(f32)), .Device_Local)
	mtp_alloc(state, &b.index_keys, u64(state.max_seq*d.idx_dim*size_of(f32)), .Device_Local)
	mtp_alloc(state, &b.pool_keys, u64(pool_cap*d.idx_dim*size_of(f32)), .Device_Local)
	mtp_alloc(state, &b.pool_scores, u64(pool_cap*size_of(f32)), .Device_Local)
	mtp_alloc(state, &b.token_list, u64(qwen4_vk_qsa_list_words(state.max_seq, d.kpool)*size_of(u32)), .Device_Local)

	// Only the activations the host crosses between the two submissions are
	// host-visible; everything else is device-local scratch.
	gpu_moe := state.gpu.active > 0
	host_f32 := [?]struct {
		buffer: ^vk.Buffer,
		count:  int,
		kind:   vk.Buffer_Kind,
	}{
		{&b.x_in, d.streams * 2 * d.width, .Device_Local if gpu_moe else .Staging},
		{&b.res, d.hidden, .Readback},
		{&b.ones, d.low_rank, .Staging},
		{&b.mixed_ffn, d.width, .Device_Local if gpu_moe else .Readback},
		{&b.gate_scalar, 4, .Device_Local if gpu_moe else .Staging},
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
	} else {
		mtp_alloc(state, &b.cpu_partial, u64(d.width)*size_of(f32), .Staging)
	}
	if !gpu_moe && state.router_mode == .Q8_0_GPU {
		mtp_alloc(state, &b.router_logits, u64(d.experts*size_of(f32)), .Device_Local)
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
	if !gpu_moe && !qwen4_moe_cpu_scratch_init(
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
// reused fence, charging the elapsed time to `bucket` and counting the fence.
@(private)
mtp_submit :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, bucket: ^u64) -> Qwen4_Mtp_Vk_Error {
	if state.err != .None {
		vk.cmd_abandon_reuse(cmd)
		return state.err
	}
	start := time.tick_now()
	err := vk.cmd_end_and_submit_reuse(&state.ctx, cmd, &state.submit)
	if err == .None {
		err = vk.cmd_wait_reuse(&state.ctx, &state.submit)
	}
	bucket^ += mtp_elapsed(start)
	state.profile.fences += 1
	if err != .None {
		return qwen4_mtp_vk_fail(state, err)
	}
	return .None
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
	for &entry in state.sets {
		if entry.pipe == pipe && entry.count == len(binds) && mem.compare_ptrs(&entry.binds[0], &binds[0], len(binds)*size_of(Qwen4_Mtp_Vk_Bind)) == 0 {
			return entry.set
		}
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

// mtp_gemv_plan mirrors the row/lane mapping of the GEMV kernels: each
// workgroup covers `(64 >> log2) * ROWS_PER_LANE` rows, and the lane count per
// row is the largest power of two whose unit padding stays within one eighth.
@(private)
mtp_gemv_plan :: proc(unit_width, n, k, output_offset: int) -> (params: Qwen4_Mtp_Vk_Gemv_Params, rows_per_group: u32, ok: bool) {
	if n <= 0 || k <= 0 || output_offset < 0 || output_offset+n > int(max(u32)) || k%unit_width != 0 {
		return {}, 0, false
	}
	units_per_row := k / 32
	log2_lanes := 6
	for log2_lanes >= 0 {
		lanes := 1 << uint(log2_lanes)
		used := (units_per_row+lanes-1)/lanes*lanes
		if (used-units_per_row)*8 <= used {
			break
		}
		log2_lanes -= 1
	}
	if log2_lanes < 0 {
		return {}, 0, false
	}
	lanes := 1 << uint(log2_lanes)
	rows_per_group = u32(64 / lanes * QWEN4_MTP_VK_ROWS_PER_LANE)
	params = Qwen4_Mtp_Vk_Gemv_Params{
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = u32(output_offset),
		lanes_per_row_log2 = u32(log2_lanes),
	}
	return params, rows_per_group, true
}

@(private)
mtp_gemv_supports_fused_silu :: proc(kernel: tensor.DType, silu_rows: int) -> bool {
	if silu_rows <= 0 {
		return false
	}
	#partial switch kernel {
	case .F32:
		return silu_rows <= int(max(u32))
	case .BF16, .Q8_0:
		return silu_rows <= 0xFFFFFF
	}
	return false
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
	unit_width := 256
	pipe: ^vk.Compute_Pipeline
	#partial switch kernel {
	case .Q4_K:
		pipe = &state.pipes.gemv_q4
	case .Q5_K:
		pipe = &state.pipes.gemv_q5
	case .Q6_K:
		pipe = &state.pipes.gemv_q6
	case .BF16:
		pipe = &state.pipes.gemv_bf16
		unit_width = 8
	case .Q8_0:
		pipe = &state.pipes.gemv_q8
		unit_width = quant.QK8_0
	case .F32:
		pipe = &state.pipes.gemv_f32
		unit_width = 4
	case:
		state.err = .Unsupported_Weights
		return
	}
	params, rows_per_group, ok := mtp_gemv_plan(unit_width, n, k, output_offset)
	if kernel == .F32 {
		rows_per_group = 4
		params.lanes_per_row_log2 = 0
	}
	if !ok {
		state.err = .Invalid_Argument
		return
	}
	if silu_rows > 0 {
		if !mtp_gemv_supports_fused_silu(kernel, silu_rows) {
			state.err = .Unsupported_Weights
			return
		}
		if kernel == .F32 {
			params.lanes_per_row_log2 = u32(silu_rows)
		} else {
			params.lanes_per_row_log2 |= u32(silu_rows) << 8
		}
	}
	plan, plan_err := vk.gemv_plan_make(u32(n), rows_per_group, 1, state.ctx.caps.max_compute_workgroup_count)
	if plan_err != .None {
		state.err = .Invalid_Argument
		return
	}
	binds := [3]Qwen4_Mtp_Vk_Bind{weight, activation, output}
	if mtp_bind_pipeline(state, cmd, pipe, binds[:], &params, size_of(params)) {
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
	base, rows_per_group, ok := mtp_gemv_plan(256, n, k, 0)
	if !ok || m <= 0 || m > 5 {
		state.err = .Invalid_Argument
		return
	}
	plan, plan_err := vk.gemv_plan_make(u32(n), rows_per_group, 1, state.ctx.caps.max_compute_workgroup_count)
	if plan_err != .None {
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
	mtp_barrier(cmd)
	mtp_dispatch(state, cmd, &gpu.input_pipe, in_binds[:], &in_params, size_of(in_params), 1, 1)
	mtp_barrier(cmd)
	block := &state.block
	mtp_gemv_m(state, cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(b.x_in), mtp_whole(b.res), width, 2*width, streams)
	mtp_barrier(cmd)
	mtp_hc_premix(state, cmd, {block.hc_attn_down_inject.dtype, block.hc_attn_up.dtype}, b.norm_hc_attn, b.normed_attn, b.hc_attn_down, low_rank+streams, b.hc_attn_up, b.raw_attn, b.proj_attn, b.gate_attn, b.mixed_attn)
	mtp_barrier(cmd)
	mtp_gemv(state, cmd, block.attn_k.dtype, mtp_whole(b.attn_k), mtp_whole(b.mixed_attn), mtp_whole(b.key), dims.kv_dim, width, 0)
	mtp_gemv(state, cmd, block.attn_v.dtype, mtp_whole(b.attn_v), mtp_whole(b.mixed_attn), mtp_whole(b.value), dims.kv_dim, width, 0)
	mtp_gemv(state, cmd, .BF16, mtp_whole(b.idx_k), mtp_whole(b.mixed_attn), mtp_whole(b.index_keys), dims.idx_dim, width, pos*dims.idx_dim)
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
	   (view.dtype != .IQ4_NL && view.dtype != .BF16) {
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

@(private)
mtp_prefill_rows :: proc(state: ^Qwen4_Mtp_Vk_State, remaining: int, row_work: u64, max_rows := QWEN4_MTP_KV_BATCH_MAX) -> int {
	budget := &state.kv_prefill_budget
	policy := vk.submit_policy(state.ctx.low_priority)
	if budget.class_max == 0 || budget.policy != policy || budget.class_max != row_work*u64(max_rows) {
		seed := state.ctx.low_priority ? vk.BALANCED_PREFILL_WORK : vk.PERFORMANCE_PREFILL_WORK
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
	if state == nil || !state.ready || state.gpu.active == 0 || len(next_tokens) == 0 {
		return .None
	}
	if h_buf == nil || start_pos != state.pos || start_pos < 0 || start_pos+len(next_tokens) > state.max_seq {
		return .Invalid_Argument
	}
	dims := state.dims
	gpu := &state.gpu
	embed_stride := dims.width
	row_work := u64(dims.hidden) * u64(dims.width)
	state.err = .None
	state.submit.timing = &state.kv_prefill_timing
	defer state.submit.timing = nil
	// Batch the chunk when its index-key rows can be bound at their cache
	// offset; otherwise record one token at a time.
	idx_bytes := u64(dims.idx_dim*size_of(f32))
	alignment := max(state.ctx.caps.min_storage_buffer_offset_alignment, 1)
	batched := state.kv_batch.ready && idx_bytes%alignment == 0 && !state.kv_batch_disabled
	max_rows := batched ? QWEN4_MTP_KV_PREFILL_ROWS : QWEN4_MTP_KV_BATCH_MAX
	for offset := 0; offset < len(next_tokens); {
		chunk := mtp_prefill_rows(state, len(next_tokens)-offset, row_work, max_rows)
		raw := mtp_host_f32(gpu.raw_input, chunk*embed_stride)
		for i in 0 ..< chunk {
			if !mtp_stage_embedding(raw[i*embed_stride:][:embed_stride], token_embd, next_tokens[offset+i]) {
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
	if state == nil || !state.ready || state.gpu.active == 0 || len(next_tokens) == 0 {
		return .None
	}
	dims := state.dims
	if len(h_rows) < len(next_tokens)*dims.hidden || start_pos != state.pos ||
	   start_pos < 0 || start_pos+len(next_tokens) > state.max_seq {
		return .Invalid_Argument
	}
	gpu := &state.gpu
	slot_stride := dims.hidden + dims.width
	row_work := u64(dims.hidden) * u64(dims.width)
	state.err = .None
	state.submit.timing = &state.kv_prefill_timing
	defer state.submit.timing = nil
	for offset := 0; offset < len(next_tokens); {
		chunk := mtp_prefill_rows(state, len(next_tokens)-offset, row_work)
		raw := mtp_host_f32(gpu.raw_input, chunk*slot_stride)
		for i in 0 ..< chunk {
			base := i*slot_stride
			copy(raw[base:][:dims.hidden], h_rows[(offset+i)*dims.hidden:][:dims.hidden])
			if !mtp_stage_embedding(raw[base+dims.hidden:][:dims.width], token_embd, next_tokens[offset+i]) {
				return .Invalid_Argument
			}
		}
		cmd, cmd_err := vk.cmd_begin_reuse(&state.ctx, &state.submit)
		if cmd_err != .None {
			return qwen4_mtp_vk_fail(state, cmd_err)
		}
		state.kv_prefill_timing.duration = {}
		for i in 0 ..< chunk {
			base := u32(i*slot_stride)
			qwen4_mtp_vk_record_kv_one(
				state, &cmd, start_pos+offset+i,
				mtp_whole(gpu.raw_input), base,
				mtp_whole(gpu.raw_input), base+u32(dims.hidden),
				token_embd.dtype == .IQ4_NL,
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
	mtp_dispatch(state, cmd, &state.pipes.hc_fused, binds[:], &params, size_of(params), 1, 1)
}

@(private)
mtp_qsa_dispatch :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, base: ^Qwen4_Mtp_Vk_QSA_Params, operation: u32, groups_x, groups_y: u32) {
	if state.err != .None {
		return
	}
	b := &state.bufs
	params := base^
	params.operation = operation | QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG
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
	mtp_dispatch(state, cmd, &state.pipes.qsa, binds[:], &params, size_of(params), groups_x, groups_y)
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
) {
	d := state.dims
	mtp_hc_norm(state, cmd, state.bufs.res, norm, normed)
	mtp_barrier(cmd)
	fused_silu := mtp_gemv_supports_fused_silu(dtypes[0], d.low_rank)
	mtp_gemv(state, cmd, dtypes[0], mtp_whole(down_w), mtp_whole(state.bufs.normed_down), mtp_whole(raw), down_rows, d.hidden, 0, d.low_rank if fused_silu else 0)
	mtp_barrier(cmd)
	up_input := mtp_part(raw, 0, u64(d.low_rank*size_of(f32)))
	if !fused_silu {
		mtp_swiglu(state, cmd, up_input, mtp_whole(state.bufs.ones), mtp_whole(proj), d.low_rank)
		mtp_barrier(cmd)
		up_input = mtp_whole(proj)
	}
	mtp_gemv(state, cmd, dtypes[1], mtp_whole(up_w), up_input, mtp_whole(gate), d.hidden, d.low_rank, 0)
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
	names := [6]string{"gemm_q4_k.spv", "gemm_q5_k.spv", "gemm_q6_k.spv", "qwen4_gemm_q8_0.spv", "qwen4_gemm_bf16.spv", "qwen4_hc_norm.spv"}
	push := [6]u32{
		size_of(Qwen4_Vk_Hybrid_Batch_Gemm_Params16), size_of(Qwen4_Vk_Hybrid_Batch_Gemm_Params16),
		size_of(Qwen4_Vk_Hybrid_Batch_Gemm_Params16), size_of(Qwen4_Vk_Hybrid_Batch_Gemm_Params12),
		size_of(Qwen4_Vk_Hybrid_Batch_Gemm_Params12), size_of(Qwen4_Mtp_Vk_HC_Params),
	}
	for name, index in names {
		target := index < 5 ? &kb.gemm[index] : &kb.hc_norm
		shader, load_err := vk.load_shader(name, state.allocator, &state.ctx)
		if load_err != .None {
			return
		}
		pipe, pipe_err := vk.create_compute_pipeline(&state.ctx, shader, index < 5 ? 3 : 9, push[index])
		vk.destroy_shader(&shader, state.allocator)
		if pipe_err != .None {
			return
		}
		target^ = pipe
	}
}

// mtp_kv_batch_gemm_index maps a weight dtype to its GEMM pipeline slot.
@(private)
mtp_kv_batch_gemm_index :: proc(dtype: tensor.DType) -> (int, bool) {
	#partial switch dtype {
	case .Q4_K:
		return 0, true
	case .Q5_K:
		return 1, true
	case .Q6_K:
		return 2, true
	case .Q8_0:
		return 3, true
	case .BF16:
		return 4, true
	}
	return 0, false
}

// mtp_kv_batch_capable reports whether every projection the KV prefill runs
// has a loaded GEMM for its dtype and width.
@(private)
mtp_kv_batch_capable :: proc(state: ^Qwen4_Mtp_Vk_State) -> bool {
	kb := &state.kv_batch
	d := state.dims
	block := &state.block
	if kb.hc_norm.pipeline == 0 || state.gpu.input_pipe.pipeline == 0 || d.width%4 != 0 {
		return false
	}
	checks := [?]struct{dtype: tensor.DType, cols: int}{
		{block.nextn_eh_proj.dtype, 2*d.width},
		{block.hc_attn_down_inject.dtype, d.hidden},
		{block.hc_attn_up.dtype, d.low_rank},
		{block.attn_k.dtype, d.width},
		{block.attn_v.dtype, d.width},
		{.BF16, d.width},
	}
	for check in checks {
		index, ok := mtp_kv_batch_gemm_index(check.dtype)
		kernel, kernel_ok := qwen4_vk_hybrid_dtype_kernel(check.dtype)
		if !ok || !kernel_ok || kb.gemm[index].pipeline == 0 || !qwen4_vk_hybrid_batch_gemm_capable(kernel, check.cols) {
			return false
		}
	}
	return true
}

// mtp_kv_batch_allocate sizes the token-major scratch for
// QWEN4_MTP_KV_PREFILL_ROWS tokens (about 15 MiB for Qwen4-35B).
@(private)
mtp_kv_batch_allocate :: proc(state: ^Qwen4_Mtp_Vk_State) {
	mtp_kv_batch_load(state)
	if !mtp_kv_batch_capable(state) {
		return
	}
	kb := &state.kv_batch
	d := state.dims
	rows :: QWEN4_MTP_KV_PREFILL_ROWS
	buffers := [?]struct{dst: ^vk.Buffer, count: int}{
		{&kb.x_in, rows*d.streams*2*d.width},
		{&kb.res, rows*d.hidden},
		{&kb.normed, rows*d.hidden},
		{&kb.normed_down, rows*d.hidden},
		{&kb.raw, rows*d.low_rank},
		{&kb.proj, rows*d.low_rank},
		{&kb.gate, rows*d.hidden},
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
		return
	}
	for &value in mtp_host_f32(kb.ones, rows*d.low_rank) {
		value = 1
	}
	kb.ready = true
}

// mtp_gemm records `out[t, r] = sum_c w[r, c] * act[t, c]` for `tokens` rows
// of token-major activations with the batched GEMM kernel of `dtype`.
@(private)
mtp_gemm :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, dtype: tensor.DType,
	weight, activation, output: Qwen4_Mtp_Vk_Bind, rows, cols, tokens: int,
) {
	index, ok := mtp_kv_batch_gemm_index(dtype)
	if !ok {
		state.err = .Unsupported_Weights
		return
	}
	pipe := &state.kv_batch.gemm[index]
	binds := [3]Qwen4_Mtp_Vk_Bind{weight, activation, output}
	groups_x := u32((rows+127)/128)
	groups_y := u32((tokens+63)/64)
	if index < 3 {
		params := Qwen4_Vk_Hybrid_Batch_Gemm_Params16{n = u32(rows), k = u32(cols), n_tokens = u32(tokens)}
		mtp_dispatch(state, cmd, pipe, binds[:], &params, size_of(params), groups_x, groups_y)
	} else {
		params := Qwen4_Vk_Hybrid_Batch_Gemm_Params12{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
		mtp_dispatch(state, cmd, pipe, binds[:], &params, size_of(params), groups_x, groups_y)
	}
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
	mtp_barrier(cmd)
	mtp_dispatch(state, cmd, &gpu.input_pipe, in_binds[:], &in_params, size_of(in_params), 1, u32(count))
	mtp_barrier(cmd)
	mtp_gemm(state, cmd, block.nextn_eh_proj.dtype, mtp_whole(b.eh_proj), mtp_whole(kb.x_in), mtp_whole(kb.res), d.width, 2*d.width, count*d.streams)
	mtp_barrier(cmd)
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
	idx_bytes := u64(d.idx_dim*size_of(f32))
	mtp_gemm(state, cmd, .BF16, mtp_whole(b.idx_k), mtp_whole(kb.mixed), mtp_part(b.index_keys, u64(pos)*idx_bytes, u64(count)*idx_bytes), d.idx_dim, d.width, count)
	mtp_barrier(cmd)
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
		params.operation = u32(operation) | QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG
		groups_x := u32(d.n_heads + d.n_kv)
		if operation == 1 {
			new_pools := (pos+count)/d.kpool - pos/d.kpool
			groups_x = u32(d.idx_heads + new_pools)
		}
		mtp_dispatch(state, cmd, &state.pipes.qsa, qsa_binds[:], &params, size_of(params), groups_x, u32(count))
		mtp_barrier(cmd)
	}
}
