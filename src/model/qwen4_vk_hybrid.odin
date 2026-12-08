package model

import "core:c"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:reflect"
import "core:slice"
import "core:time"
import "core:sys/posix"
import "vendor:vulkan"
import cpu "../cpu"
import tensor "../tensor"
import vk "../vk"

// Qwen4 adaptive Hybrid CPU+Vulkan MoE executor.
//
// One Qwen4 trunk block routes 256 experts and applies the top eight. Those
// expert matrices are 1.8 MiB of quantized weights each, so the full 40-block
// set is 18 GiB and cannot be resident. This executor splits every routed
// selection between three tiers:
//
//   - L1 VRAM: the block's always-resident MoE weights (the F32 router, the
//     shared expert and its sigmoid gate) plus a global dynamic expert slab
//     pool sized by `Residency_Manager`. A slab holds one expert's gate, up and
//     down matrices back to back, and the pool holds them for every trunk block,
//     so a hot expert survives across layers and tokens.
//   - L2 RAM: an expert that is not resident stays in the read-only shard
//     mapping. The CPU backend reads it in place, so a miss costs no copy, no
//     allocation and no page cache churn beyond the pages it touches.
//   - L3 disk: not used by this executor. The 18 GiB per-layer embedding table
//     is the model's only disk tier and it is read through `PLE_Cold_Cache` by
//     the PLE stage; no routed expert is ever written to disk.
//
// Execution shape of one MoE block
//   - Routing runs on the host through `qwen4_router_cpu_route_batch`: the
//     block's F32 router weights stay in the shard mapping, the selection is a
//     few microseconds of AVX2 arithmetic on the `Thread_Pool`, and the host
//     already owns the ids, so no submission or fence wait is spent on them.
//   - Residency is planned from the complete route set: every selection is
//     recorded first, and only experts that are still the occupant of a live
//     slab afterwards are dispatched to Vulkan. A selection whose slab was
//     reused by a later promotion in the same route set runs on the CPU, so no
//     dispatch can ever read a slab another promotion already overwrote.
//   - Submission 1 records the shared expert and the resident routed experts,
//     submits without waiting, and the CPU streams the missed experts on the
//     `Thread_Pool` with `qwen4_moe_cpu_run_decode` while the GPU runs. The two
//     sides share no buffer except the small mapped partial and weight rows the
//     combine reads.
//   - Submission 2 (or the tail of submission 1 when no expert missed) folds the
//     routed outputs, the sigmoid-gated shared expert and the CPU partial
//     together with `qwen4_moe_combine`.
//
// The executor allocates every device buffer, descriptor set and host scratch
// buffer during init, including the fast CPU MoE workspace. A forward pass
// performs no Odin heap allocation, and the only blocking waits are the expert
// fence and the combine.
//
// A promotion copies one expert's 1.8 MiB into a slab, which on a decode path is
// a synchronous transfer in the middle of a token. `freeze_promotions` (or
// `qwen4_vk_hybrid_set_freeze_promotions`) turns the policy off once warmup has
// filled the slabs, so later tokens route every non-resident expert to the CPU
// tier instead of stalling on the upload.
//
// Both tiers are fed the block's f32 activation row. The CPU kernels quantize it
// internally, while a Vulkan GEMV multiplies dequantized weights by the f32
// values; the GPU is the more accurate of the two, so a mixed run lands between
// the CPU backend and a full-precision reference instead of staying bit-identical
// to the CPU path.
//
// L2 misses are served from the shard mapping with `MADV_RANDOM` readahead, so the
// executor issues a `POSIX_MADV_WILLNEED` over each expert matrix it is about to
// scan. The mapping itself is unchanged and nothing is copied.
//
// Device caveat: this machine's RX 580 runs RADV without
// `VK_EXT_memory_budget` usage reporting (the extension reports 0 MiB), so the
// budget is derived from the device-local heap minus the VRAM other clients hold
// (measured through `/sys/class/drm`), and every byte this executor allocates is
// accumulated in `vram_accounted_bytes` instead of trusting driver telemetry.

// QWEN4_VK_HYBRID_GEMV_COUNT is the number of quantized weight formats the
// executor dispatches.
QWEN4_VK_HYBRID_GEMV_COUNT :: 7

// QWEN4_VK_HYBRID_DENSE_COUNT is the number of always-resident MoE tensors per
// block: router, shared gate, shared up, shared down and the shared gate dot.
QWEN4_VK_HYBRID_DENSE_COUNT :: 5

// QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES is the slack every device weight range keeps
// after its last byte. The Q6_K and Q5_K kernels assemble an odd-width block
// header from 32-bit words and may read up to one word past the final block.
QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES :: 16

// QWEN4_VK_HYBRID_ALIGNMENT_FLOOR is the storage-buffer offset alignment used
// when the device reports none. Every weight region starts on a multiple of it.
QWEN4_VK_HYBRID_ALIGNMENT_FLOOR :: 256

// QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES bounds one device allocation of the slab
// pool. A single 4 GiB+ storage buffer is both needlessly fragy and, on Polaris,
// close to `maxMemoryAllocationSize`; chunking keeps every allocation small.
QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES :: u64(1 << 30)

// QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR is the fraction of the free device heap
// held back when the budget is auto-detected: 1/16, for allocator fragmentation
// and compositor growth between init and the end of the run.
QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR :: u64(16)

// QWEN4_VK_HYBRID_DRM_ROOT is the sysfs root of the DRM class.
QWEN4_VK_HYBRID_DRM_ROOT :: "/sys/class/drm"

// QWEN4_VK_HYBRID_DRM_CARDS bounds the card probes. The development machine has
// exactly one card, but scanning a fixed small range keeps this allocation-free.
QWEN4_VK_HYBRID_DRM_CARDS :: 8

// QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS ramps the RX 580 DPM state before a
// timed run: a cold Polaris sits at its idle clock for tens of milliseconds of
// first work, which would otherwise be charged to the first measured token.
QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS :: 64

// QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS is the number of private CPU MoE worker
// streams allocated with the executor. It is the thread count of the pool the
// full-model driver runs with; a forward given a smaller pool still computes
// every row, it just hands each worker more than one stream.
QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS :: 8

// Qwen4_Vk_Hybrid_Error is the closed set of executor failures. `None` means
// success.
Qwen4_Vk_Hybrid_Error :: enum {
	None,
	Invalid_Argument,
	Unsupported_Device,
	Unsupported_Weights,
	Out_Of_Memory,
	Residency_Init_Failed,
	Vulkan,
}

// Qwen4_Vk_Hybrid_Options configures an executor.
//
// `vram_total_bytes` is the whole device-local budget to plan against; an
// explicit value is used as given, while zero auto-detects the heap and subtracts
// the VRAM other clients currently hold. `reserved_vram_bytes` is L1 space the
// caller already occupies (the rest of the dense trunk, KV and GDN caches), so a
// full hybrid run can keep the whole plan inside one budget. `slab_limit` caps
// the pool at a fixed slot count instead of deriving it from the budget, which
// is what the placement tests use to pin all-VRAM, mixed and all-RAM splits.
// `profile` enables the wall-clock stage counters. `cpu_threads` sizes the fast
// CPU expert workspace and defaults to `QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS`.
// `freeze_promotions` starts with the promotion policy off, which is what a
// caller that warmed the slabs before decoding wants.
Qwen4_Vk_Hybrid_Options :: struct {
	vram_total_bytes:    u64,
	reserved_vram_bytes: u64,
	slab_limit:          int,
	cpu_threads:         int,
	profile:             bool,
	freeze_promotions:   bool,
}

// Qwen4_Vk_Hybrid_Gemv names the GEMV kernel family that consumes one weight
// dtype.
Qwen4_Vk_Hybrid_Gemv :: enum u8 {
	F32,
	BF16,
	Q8_0,
	Q4_K,
	Q5_K,
	Q6_K,
	IQ4_XS,
}

// Qwen4_Vk_Hybrid_Dense names the always-resident tensors of a block in the
// order their descriptor sets are created.
@(private)
Qwen4_Vk_Hybrid_Dense :: enum u8 {
	Router,
	Shared_Gate,
	Shared_Up,
	Shared_Down,
	Shared_Bias,
}

@(private)
Qwen4_Vk_Hybrid_Pipelines :: struct {
	gemv:    [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	route:   vk.Compute_Pipeline,
	combine: vk.Compute_Pipeline,
	swiglu:  vk.Compute_Pipeline,
}

@(private)
Qwen4_Vk_Hybrid_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
}

@(private)
Qwen4_Vk_Hybrid_Route_Params :: struct #packed {
	experts:      u32,
	top_k:        u32,
	renorm_floor: f32,
}

@(private)
Qwen4_Vk_Hybrid_Combine_Params :: struct #packed {
	width:           u32,
	gpu_experts:     u32,
	has_cpu_partial: u32,
}

@(private)
Qwen4_Vk_Hybrid_SwiGLU_Params :: struct #packed {
	count: u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_SwiGLU_Params) == 4)

// Qwen4_Vk_Hybrid_Buffers is the host-visible scratch graph. `input` is the
// block's mixed activation, the expert buffers are the routed and shared SwiGLU
// workspace, and `cpu_partial` holds the weighted contribution of every expert
// that ran on the CPU.
@(private)
Qwen4_Vk_Hybrid_Buffers :: struct {
	input:            vk.Buffer,
	router_logits:    vk.Buffer,
	selected_ids:     vk.Buffer,
	selected_weights: vk.Buffer,
	expert_gate:      vk.Buffer,
	expert_up:        vk.Buffer,
	expert_swiglu:    vk.Buffer,
	expert_outputs:   vk.Buffer,
	gpu_weights:      vk.Buffer,
	shared_out:       vk.Buffer,
	shared_gate:      vk.Buffer,
	cpu_partial:      vk.Buffer,
	output:           vk.Buffer,
}

// Qwen4_Vk_Hybrid_Layer is one block's device-resident MoE weights and the
// descriptor sets that bind them to their GEMV pipelines.
@(private)
Qwen4_Vk_Hybrid_Layer :: struct {
	weights:        [QWEN4_VK_HYBRID_DENSE_COUNT]vk.Buffer,
	sets:           [QWEN4_VK_HYBRID_DENSE_COUNT]vulkan.DescriptorSet,
	shared_gpu:     bool,
	shared_ff_len:  int,
	gate_kernel:    Qwen4_Vk_Hybrid_Gemv,
	up_kernel:      Qwen4_Vk_Hybrid_Gemv,
	down_kernel:    Qwen4_Vk_Hybrid_Gemv,
}

// Qwen4_Vk_Hybrid_Slab is one L1 expert slot: the chunk that owns it, the byte
// offset of its gate matrix inside that chunk, and the three descriptor sets its
// matrices are bound through.
@(private)
Qwen4_Vk_Hybrid_Slab :: struct {
	chunk:  int,
	offset: u64,
	gate:   vulkan.DescriptorSet,
	up:     vulkan.DescriptorSet,
	down:   vulkan.DescriptorSet,
}

// Qwen4_Vk_Hybrid_Buffer_Range is an explicit (buffer, offset, range) view used
// to build a descriptor without binding a whole arena.
@(private)
Qwen4_Vk_Hybrid_Buffer_Range :: struct {
	buffer: ^vk.Buffer,
	offset: u64,
	range:  u64,
}

// Qwen4_Vk_Hybrid_Counters is the cumulative placement accounting of the
// executor. `last_gpu_experts` and `last_cpu_experts` describe the most recent
// forward, which is what the split tests assert on.
Qwen4_Vk_Hybrid_Counters :: struct {
	tokens:            u64,
	forwards:          u64,
	gpu_experts:       u64,
	cpu_experts:       u64,
	uploads:           u64,
	evicted_slots:     u64,
	route_checks:      u64,
	route_mismatches:  u64,
	last_gpu_experts:  int,
	last_cpu_experts:  int,
}

// Qwen4_Vk_Hybrid_Profile accumulates wall-clock nanoseconds per stage. Stages
// overlap: `gpu_experts_ns` spans submission to fence completion and therefore
// includes the CPU phase it runs beside, while `wait_ns` isolates the tail the
// CPU could not cover.
Qwen4_Vk_Hybrid_Profile :: struct {
	forwards:       u64,
	route_ns:       u64,
	upload_ns:      u64,
	gpu_experts_ns: u64,
	cpu_experts_ns: u64,
	wait_ns:        u64,
	combine_ns:     u64,
	total_ns:       u64,
	trunk_ns:       u64,
	moe_ns:         u64,
	head_ns:        u64,
	logits_ns:      u64,
}

// Qwen4_Vk_Hybrid_Executor owns the Vulkan resources and preallocated host
// scratch of the hybrid MoE path. It borrows `weights`, which must outlive it,
// and keeps the routed expert payloads in that same mapping: L2 misses are read
// in place, never copied.
Qwen4_Vk_Hybrid_Executor :: struct {
	allocator:         mem.Allocator,
	ctx:               vk.Compute_Context,
	weights:           ^Qwen4_Weights,
	residency:         Residency_Manager,
	layout:            Residency_Layout,
	pipelines:         Qwen4_Vk_Hybrid_Pipelines,
	descriptor_pool:   vulkan.DescriptorPool,
	layers:            []Qwen4_Vk_Hybrid_Layer,
	slabs:             []Qwen4_Vk_Hybrid_Slab,
	slab_pool:         []vk.Buffer,
	slab_stride:       u64,
	gate_capacity:     u64,
	up_capacity:       u64,
	down_capacity:     u64,
	up_offset:         u64,
	down_offset:       u64,
	transfer_staging:  vk.Buffer,
	transfer_capacity: int,
	ff_capacity:       int,
	buffers:           Qwen4_Vk_Hybrid_Buffers,
	route_set:         vulkan.DescriptorSet,
	combine_set:       vulkan.DescriptorSet,
	swiglu_set:        vulkan.DescriptorSet,
	selected_ids_host: []u32,
	selected_weights_host: []f32,
	// Routing runs on the host: the fast router writes i32 ids, f32 weights and
	// overwrites its logits scratch with per-token probabilities.
	router_ids_host:   []i32,
	router_logits_host: []f32,
	gpu_weights_host:  []f32,
	gpu_slots_host:    []int,
	// Host scratch for `verify_route`, kept separate from the compacted GPU
	// arrays so a parity check can never disturb an in-flight placement.
	route_check_ids:     []int,
	route_check_weights: []f32,
	cpu_partial_host:  []f32,
	accesses:          []Residency_Access,
	slab_indices:      []int,
	cpu_gate:          []f32,
	cpu_up:            []f32,
	cpu_swiglu:        []f32,
	cpu_down:          []f32,
	// The fast CPU MoE tier: one pre-allocated workspace whose workers stream
	// the missed experts in a single dispatch, and the per-slot refs it consumes.
	moe_cpu:           Qwen4_Moe_Cpu_Scratch,
	cpu_refs:          []Qwen4_Moe_Cpu_Expert_Ref,
	shared_gate_host:  [1]f32,
	vram_accounted_bytes: u64,
	counters:          Qwen4_Vk_Hybrid_Counters,
	// verify_route re-runs the router on the CPU for every MoE block and counts
	// top-k disagreements. It is off by default and exists so a parity run can
	// prove the device routing agrees with the CPU before it reports
	// `route_mismatches` in the benchmark summary.
	verify_route:      bool,
	// freeze_promotions keeps the residency policy from promoting an expert, so
	// a token never blocks on a 1.8 MiB upload once the slabs are warm. Every
	// non-resident expert then runs on the CPU tier.
	freeze_promotions: bool,
	profile_enabled:   bool,
	profile:           Qwen4_Vk_Hybrid_Profile,
	last_vk_error:     vk.Vk_Error,
}

// qwen4_vk_hybrid_error_string names an initialization or forward failure.
qwen4_vk_hybrid_error_string :: proc(err: Qwen4_Vk_Hybrid_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Invalid_Argument:
		return "invalid hybrid MoE argument"
	case .Unsupported_Device:
		return "Vulkan device must support 64-lane subgroups and storage buffers"
	case .Unsupported_Weights:
		return "Qwen4 weights are not supported by the hybrid MoE path"
	case .Out_Of_Memory:
		return "host allocation failed"
	case .Residency_Init_Failed:
		return "expert residency manager initialization failed"
	case .Vulkan:
		return "Vulkan operation failed"
	}
	return "unknown error"
}

// qwen4_vk_hybrid_init loads each block's router and shared expert into
// device-local buffers, sizes the global expert slab pool from the supplied
// resource budget, and allocates every forward scratch buffer up front.
//
// A zero `vram_total_bytes` queries the device and subtracts the VRAM other
// clients hold. `weights` stays borrowed for CPU fallback and promotion uploads;
// the routed expert tensors stay in their shard mapping. On failure the executor
// is left zeroed and everything already acquired is released.
qwen4_vk_hybrid_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	options := Qwen4_Vk_Hybrid_Options{},
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || weights == nil || len(weights.blocks) != weights.cfg.trunk_block_count ||
		weights.cfg.trunk_block_count <= 0 || weights.cfg.expert_count <= 0 ||
		weights.cfg.expert_used_count <= 0 || weights.cfg.expert_used_count > weights.cfg.expert_count ||
		weights.cfg.embedding_length <= 0 || weights.cfg.expert_ff_len <= 0 ||
		weights.cfg.shared_ff_len <= 0 {
		return .Invalid_Argument
	}

	built: Qwen4_Vk_Hybrid_Executor
	built.allocator = allocator
	built.weights = weights
	built.profile_enabled = options.profile
	built.freeze_promotions = options.freeze_promotions
	defer if err != .None {
		executor.last_vk_error = built.last_vk_error
		qwen4_vk_hybrid_destroy(&built, loc)
	}

	if vk_err := vk.vk_init(&built.ctx); vk_err != .None {
		built.last_vk_error = vk_err
		return .Vulkan
	}
	if built.ctx.caps.subgroup_size != 64 {
		return .Unsupported_Device
	}
	if !qwen4_vk_hybrid_weights_supported(&built) {
		return .Unsupported_Weights
	}

	if layout_err := qwen4_vk_hybrid_prepare_layout(&built, options, loc); layout_err != .None {
		return layout_err
	}
	if pipeline_err := qwen4_vk_hybrid_load_pipelines(&built); pipeline_err != .None {
		return pipeline_err
	}
	if buffer_err := qwen4_vk_hybrid_allocate_buffers(&built, loc); buffer_err != .None {
		return buffer_err
	}
	if upload_err := qwen4_vk_hybrid_upload_dense_weights(&built); upload_err != .None {
		return upload_err
	}
	if pool_err := qwen4_vk_hybrid_create_descriptor_pool(&built); pool_err != .None {
		return pool_err
	}
	if descriptor_err := qwen4_vk_hybrid_create_descriptors(&built); descriptor_err != .None {
		return descriptor_err
	}

	// The CPU MoE workspace sizes the per-expert SwiGLU arena by the absolute
	// expert id the tiled path indexes, not by the miss count.
	threads := options.cpu_threads
	if threads <= 0 {
		threads = QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS
	}
	if !qwen4_moe_cpu_scratch_init(
		&built.moe_cpu,
		weights.cfg.embedding_length,
		weights.cfg.expert_ff_len,
		weights.cfg.expert_count,
		1,
		threads,
		weights.cfg.expert_count,
		weights.cfg.trunk_block_count,
		allocator,
		loc,
	) {
		return .Out_Of_Memory
	}

	executor^ = built
	return .None
}

// qwen4_vk_hybrid_last_vk_error reports the Vulkan failure behind the last
// `.Vulkan` result, including one from a failed init.
qwen4_vk_hybrid_last_vk_error :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> vk.Vk_Error {
	if executor == nil {
		return .None
	}
	return executor.last_vk_error
}

// qwen4_vk_hybrid_destroy releases every Vulkan object and host allocation. It
// is safe on a zero executor and after a partial initialization failure.
qwen4_vk_hybrid_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	if executor == nil {
		return
	}
	if executor.ctx.device != nil {
		if executor.descriptor_pool != 0 {
			vulkan.DestroyDescriptorPool(executor.ctx.device, executor.descriptor_pool, nil)
		}
		for &layer in executor.layers {
			for &buffer in layer.weights {
				vk.destroy_buffer(&executor.ctx, &buffer)
			}
		}
		for &buffer in executor.slab_pool {
			vk.destroy_buffer(&executor.ctx, &buffer)
		}
		qwen4_vk_hybrid_destroy_buffers(executor)
		vk.destroy_buffer(&executor.ctx, &executor.transfer_staging)
		for &pipeline in executor.pipelines.gemv {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.route)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.combine)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.swiglu)
	}
	residency_manager_destroy(&executor.residency, loc)
	qwen4_moe_cpu_scratch_destroy(&executor.moe_cpu, loc)
	delete(executor.layers, executor.allocator, loc)
	delete(executor.slabs, executor.allocator, loc)
	delete(executor.slab_pool, executor.allocator, loc)
	delete(executor.selected_ids_host, executor.allocator, loc)
	delete(executor.selected_weights_host, executor.allocator, loc)
	delete(executor.gpu_weights_host, executor.allocator, loc)
	delete(executor.gpu_slots_host, executor.allocator, loc)
	delete(executor.route_check_ids, executor.allocator, loc)
	delete(executor.route_check_weights, executor.allocator, loc)
	delete(executor.cpu_partial_host, executor.allocator, loc)
	delete(executor.accesses, executor.allocator, loc)
	delete(executor.slab_indices, executor.allocator, loc)
	delete(executor.cpu_gate, executor.allocator, loc)
	delete(executor.cpu_up, executor.allocator, loc)
	delete(executor.cpu_swiglu, executor.allocator, loc)
	delete(executor.cpu_down, executor.allocator, loc)
	delete(executor.cpu_refs, executor.allocator, loc)
	delete(executor.router_ids_host, executor.allocator, loc)
	delete(executor.router_logits_host, executor.allocator, loc)
	vk.vk_destroy(&executor.ctx)
	executor^ = {}
}

// qwen4_vk_hybrid_moe_forward runs one MoE block: routing, the shared and routed
// experts across CPU and GPU, and the routed/shared combination written to `out`.
//
// `step` is the residency clock, normally the token position. The operation
// allocates nothing and leaves `out` valid until the next call on the same
// executor.
qwen4_vk_hybrid_moe_forward :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	step: u64,
	mixed, out: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || executor.weights == nil || scratch == nil || layer < 0 ||
		layer >= len(executor.layers) {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	top_k := cfg.expert_used_count
	ff := cfg.expert_ff_len
	if len(mixed) < width || len(out) < width || scratch.max_cols < max(width, ff) ||
		scratch.max_rows < 1 || top_k > len(executor.accesses) || top_k > len(executor.cpu_refs) {
		return .Invalid_Argument
	}
	block := &executor.weights.blocks[layer]

	layer_data := &executor.layers[layer]
	total_start := qwen4_vk_hybrid_tick(executor)
	mem.copy(executor.buffers.input.mapped, raw_data(mixed[:width]), width*size_of(f32))

	// ---- router and route ------------------------------------------------
	// The router weights are a 2 MiB F32 matrix that already lives in the shard
	// mapping, so routing the token on the host is a few microseconds of AVX2
	// work instead of a submission, a fence wait and a readback per block.
	route_start := qwen4_vk_hybrid_tick(executor)
	router_weights := slice.reinterpret([]f32, block.ffn_gate_inp.data)
	if !qwen4_router_cpu_route_batch(
		router_weights,
		mixed[:width],
		1,
		width,
		cfg.expert_count,
		top_k,
		executor.router_ids_host,
		executor.selected_weights_host,
		executor.router_logits_host,
		pool,
	) {
		return .Unsupported_Weights
	}
	for slot in 0 ..< top_k {
		expert := executor.router_ids_host[slot]
		if expert < 0 || int(expert) >= cfg.expert_count {
			return .Unsupported_Weights
		}
		executor.selected_ids_host[slot] = u32(expert)
	}
	if executor.verify_route {
		qwen4_vk_hybrid_verify_route(executor, layer, mixed[:width], scratch, pool)
	}
	for &value in executor.cpu_partial_host {
		value = 0
	}
	executor.counters.forwards += 1
	qwen4_vk_hybrid_elapsed(executor, route_start, &executor.profile.route_ns)

	// ---- residency plan and promotions -----------------------------------
	upload_start := qwen4_vk_hybrid_tick(executor)
	// A promotion copies 1.8 MiB over PCIe synchronously, which is the longest
	// stall a decode token can pay. Zeroing the per-step allowance is the whole
	// freeze: the manager leaves its placement table untouched, so an expert is
	// never marked resident without its weights reaching the slab, and every
	// non-resident selection falls through to the CPU tier below.
	promotion_cap := -1
	if executor.freeze_promotions {
		promotion_cap = executor.residency.max_promotions_per_step
		executor.residency.max_promotions_per_step = 0
	}
	planned_gpu_count, plan_ok := qwen4_vk_hybrid_plan_routes(
		&executor.residency,
		layer,
		executor.selected_ids_host[:top_k],
		step,
		executor.accesses[:top_k],
		executor.slab_indices[:top_k],
	)
	if promotion_cap >= 0 {
		executor.residency.max_promotions_per_step = promotion_cap
	}
	if !plan_ok {
		return .Unsupported_Weights
	}
	cpu_refs := executor.cpu_refs[:top_k]
	gpu_count := 0
	cpu_count := 0
	for slot in 0 ..< top_k {
		expert := int(executor.selected_ids_host[slot])
		if expert < 0 || expert >= cfg.expert_count {
			return .Unsupported_Weights
		}
		slab := executor.slab_indices[slot]
		if slab < 0 {
			executor.gpu_slots_host[slot] = -1
			cpu_refs[cpu_count] = Qwen4_Moe_Cpu_Expert_Ref {
				expert_id = expert,
				weight    = executor.selected_weights_host[slot],
			}
			cpu_count += 1
			if executor.accesses[slot] != .Miss {
				executor.counters.evicted_slots += 1
			}
			continue
		}
		if slab >= len(executor.slabs) {
			return .Unsupported_Weights
		}
		if executor.accesses[slot] == .Promoted {
			if upload_err := qwen4_vk_hybrid_upload_expert(executor, layer, expert, slab); upload_err != .None {
				return upload_err
			}
			executor.counters.uploads += 1
		}
		executor.gpu_slots_host[slot] = gpu_count
		executor.gpu_weights_host[gpu_count] = executor.selected_weights_host[slot]
		gpu_count += 1
	}
	if gpu_count != planned_gpu_count {
		return .Unsupported_Weights
	}
	executor.counters.last_gpu_experts = gpu_count
	executor.counters.last_cpu_experts = cpu_count
	executor.counters.gpu_experts += u64(gpu_count)
	executor.counters.cpu_experts += u64(cpu_count)
	// The compacted routed weights and the CPU partial are read by the combine,
	// so they are published before the expert submission records its barriers.
	mem.copy(executor.buffers.gpu_weights.mapped, raw_data(executor.gpu_weights_host[:gpu_count]), gpu_count*size_of(f32))
	qwen4_vk_hybrid_elapsed(executor, upload_start, &executor.profile.upload_ns)

	// ---- GPU experts and shared expert -----------------------------------
	gpu_start := qwen4_vk_hybrid_tick(executor)
	command, command_err := vk.cmd_begin(&executor.ctx)
	if command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	qwen4_vk_hybrid_host_to_compute(&command)
	for slot in 0 ..< top_k {
		slab := executor.slab_indices[slot]
		if slab < 0 {
			continue
		}
		output_offset := executor.gpu_slots_host[slot]*width
		gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
		if !gate_ok {
			vk.cmd_cancel(&command)
			return .Unsupported_Weights
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			gate_kernel,
			executor.slabs[slab].gate,
			ff,
			width,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
		if !up_ok {
			vk.cmd_cancel(&command)
			return .Unsupported_Weights
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			up_kernel,
			executor.slabs[slab].up,
			ff,
			width,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		// gate and up both read `input` and write different buffers, so one
		// barrier before the activation is enough.
		vk.cmd_barrier_compute(&command)
		qwen4_vk_hybrid_dispatch_swiglu(executor, &command, ff)
		vk.cmd_barrier_compute(&command)
		down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
		if !down_ok {
			vk.cmd_cancel(&command)
			return .Unsupported_Weights
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			down_kernel,
			executor.slabs[slab].down,
			width,
			ff,
			output_offset,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		vk.cmd_barrier_compute(&command)
	}

	if layer_data.shared_gpu {
		shared_ff := layer_data.shared_ff_len
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			layer_data.gate_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)],
			shared_ff,
			width,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			layer_data.up_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)],
			shared_ff,
			width,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			Qwen4_Vk_Hybrid_Gemv.F32,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)],
			1,
			width,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		vk.cmd_barrier_compute(&command)
		qwen4_vk_hybrid_dispatch_swiglu(executor, &command, shared_ff)
		vk.cmd_barrier_compute(&command)
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			layer_data.down_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)],
			width,
			shared_ff,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
	}

	// With no CPU miss the combine can ride the same submission: the routed
	// outputs, the shared output and the shared gate are all device-resident.
	if cpu_count == 0 && layer_data.shared_gpu {
		qwen4_vk_hybrid_barrier_all(&command)
		if dispatch_err := qwen4_vk_hybrid_dispatch_combine(executor, &command, width, gpu_count, false); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		qwen4_vk_hybrid_compute_to_host(&command)
		if command_err = vk.cmd_end_and_submit(&command); command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
		mem.copy(raw_data(out), executor.buffers.output.mapped, width*size_of(f32))
		qwen4_vk_hybrid_elapsed(executor, gpu_start, &executor.profile.gpu_experts_ns)
		executor.counters.tokens += 1
		qwen4_vk_hybrid_elapsed(executor, total_start, &executor.profile.total_ns)
		return .None
	}

	fence, submit_err := qwen4_vk_hybrid_submit_async(executor, &command)
	if submit_err != .None {
		return submit_err
	}

	// ---- CPU misses run beside the GPU ------------------------------------
	cpu_start := qwen4_vk_hybrid_tick(executor)
	if cpu_count > 0 {
		// One dispatch streams every missed expert's gate, up and down matrices
		// once each, so the CPU tier's only cost is the DRAM traffic while the
		// GPU owns the slab-resident and shared experts.
		if !qwen4_moe_cpu_run_decode(
			&executor.moe_cpu,
			block,
			layer,
			mixed[:width],
			cpu_refs[:cpu_count],
			executor.cpu_partial_host,
			pool,
		) {
			_ = qwen4_vk_hybrid_submit_wait(executor, &command, fence)
			return .Unsupported_Weights
		}
	}
	if !layer_data.shared_gpu {
		if cpu_err := qwen4_vk_hybrid_run_cpu_shared(executor, block, mixed[:width], scratch, pool); cpu_err != .None {
			_ = qwen4_vk_hybrid_submit_wait(executor, &command, fence)
			return cpu_err
		}
	}
	qwen4_vk_hybrid_elapsed(executor, cpu_start, &executor.profile.cpu_experts_ns)

	wait_start := qwen4_vk_hybrid_tick(executor)
	if wait_err := qwen4_vk_hybrid_submit_wait(executor, &command, fence); wait_err != .None {
		return wait_err
	}
	qwen4_vk_hybrid_elapsed(executor, wait_start, &executor.profile.wait_ns)
	qwen4_vk_hybrid_elapsed(executor, gpu_start, &executor.profile.gpu_experts_ns)

	// ---- combine ----------------------------------------------------------
	combine_start := qwen4_vk_hybrid_tick(executor)
	mem.copy(executor.buffers.cpu_partial.mapped, raw_data(executor.cpu_partial_host), width*size_of(f32))
	command, command_err = vk.cmd_begin(&executor.ctx)
	if command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	qwen4_vk_hybrid_host_to_compute(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	if dispatch_err := qwen4_vk_hybrid_dispatch_combine(executor, &command, width, gpu_count, cpu_count > 0); dispatch_err != .None {
		vk.cmd_cancel(&command)
		return dispatch_err
	}
	qwen4_vk_hybrid_compute_to_host(&command)
	if command_err = vk.cmd_end_and_submit(&command); command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	mem.copy(raw_data(out), executor.buffers.output.mapped, width*size_of(f32))
	qwen4_vk_hybrid_elapsed(executor, combine_start, &executor.profile.combine_ns)
	executor.counters.tokens += 1
	qwen4_vk_hybrid_elapsed(executor, total_start, &executor.profile.total_ns)
	return .None
}

// qwen4_vk_hybrid_plan_routes applies the residency policy to a preselected route
// set and resolves the final placement.
//
// Every selection is recorded before any placement is read, and a slab is only
// accepted when it still holds that exact expert. A later promotion in the same
// route set may evict an earlier selection, and such an evicted selection must
// run on the CPU: dispatching it would read the newcomer's weights from the slab.
// `slab_indices[i]` is -1 for a CPU route and the live slab index for a GPU
// route. `ok` is false only for a nil manager or a short buffer.
qwen4_vk_hybrid_plan_routes :: proc(
	manager: ^Residency_Manager,
	layer: int,
	experts: []u32,
	step: u64,
	accesses: []Residency_Access,
	slab_indices: []int,
) -> (gpu_count: int, ok: bool) {
	if manager == nil || len(accesses) < len(experts) || len(slab_indices) < len(experts) {
		return 0, false
	}
	for expert, index in experts {
		accesses[index] = residency_record_access(manager, layer, int(expert), step)
	}
	for expert, index in experts {
		slab := residency_slab_for(manager, layer, int(expert))
		if slab < 0 || slab >= len(manager.slabs) {
			slab_indices[index] = -1
			continue
		}
		occupant := &manager.slabs[slab]
		if !occupant.occupant || int(occupant.layer) != layer || int(occupant.expert) != int(expert) {
			slab_indices[index] = -1
			continue
		}
		slab_indices[index] = slab
		gpu_count += 1
	}
	return gpu_count, true
}

// qwen4_vk_hybrid_stats returns the current L1/L2/L3 placement and hit counts.
qwen4_vk_hybrid_stats :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Residency_Stats {
	if executor == nil {
		return {}
	}
	return residency_stats(&executor.residency)
}

// qwen4_vk_hybrid_counters snapshots the placement accounting.
qwen4_vk_hybrid_counters :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Counters {
	if executor == nil {
		return {}
	}
	return executor.counters
}

// qwen4_vk_hybrid_profile snapshots the wall-clock stage totals.
qwen4_vk_hybrid_profile :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Profile {
	if executor == nil {
		return {}
	}
	return executor.profile
}

// qwen4_vk_hybrid_set_freeze_promotions turns the promotion policy off or back
// on. A frozen executor never copies an expert into a slab, so a decode step
// cannot block on a 1.8 MiB upload; the experts that would have been promoted
// run on the CPU tier instead. The slabs filled before the freeze stay resident
// and keep serving their experts.
qwen4_vk_hybrid_set_freeze_promotions :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, freeze: bool) {
	if executor == nil {
		return
	}
	executor.freeze_promotions = freeze
}

// qwen4_vk_hybrid_profile_reset restarts the stage totals. The counters and the
// residency policy are deliberately untouched.
qwen4_vk_hybrid_profile_reset :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	if executor == nil {
		return
	}
	executor.profile = {}
}

// qwen4_vk_hybrid_vram_accounted_bytes is every byte this executor asked the
// driver for: dense MoE weights, the slab pool and the scratch graph.
qwen4_vk_hybrid_vram_accounted_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> u64 {
	if executor == nil {
		return 0
	}
	return executor.vram_accounted_bytes
}

// qwen4_vk_hybrid_vram_used_bytes sums `mem_info_vram_used` over the DRM cards
// that match `ctx`'s physical device, so a caller can measure the VRAM delta of
// a run on a driver whose `VK_EXT_memory_budget` reporting is dead. A nil context
// sums every card.
qwen4_vk_hybrid_vram_used_bytes :: proc(ctx: ^vk.Compute_Context = nil) -> u64 {
	total: u64
	matched: u64
	for index in 0 ..< QWEN4_VK_HYBRID_DRM_CARDS {
		used, match, found := qwen4_vk_hybrid_drm_card(index, ctx)
		if !found {
			continue
		}
		total = saturating_add(total, used)
		if match {
			matched = saturating_add(matched, used)
		}
	}
	if matched > 0 {
		return matched
	}
	return total
}

// qwen4_vk_hybrid_warmup runs the router and shared expert of block zero a few
// times so the RX 580 reaches its boost DPM state before timing starts. It writes
// only forward scratch buffers, so a warmup before a run changes no result.
qwen4_vk_hybrid_warmup :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	iterations := QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || executor.weights == nil || len(executor.layers) == 0 {
		return .Invalid_Argument
	}
	if iterations <= 0 {
		return .None
	}
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[0]
	for _ in 0 ..< iterations {
		command, command_err := vk.cmd_begin(&executor.ctx)
		if command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
		qwen4_vk_hybrid_host_to_compute(&command)
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			&command,
			Qwen4_Vk_Hybrid_Gemv.F32,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Router)],
			cfg.expert_count,
			cfg.embedding_length,
			0,
		); dispatch_err != .None {
			vk.cmd_cancel(&command)
			return dispatch_err
		}
		if layer_data.shared_gpu {
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.gate_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)],
				layer_data.shared_ff_len,
				cfg.embedding_length,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.up_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)],
				layer_data.shared_ff_len,
				cfg.embedding_length,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
			vk.cmd_barrier_compute(&command)
			qwen4_vk_hybrid_dispatch_swiglu(executor, &command, layer_data.shared_ff_len)
			vk.cmd_barrier_compute(&command)
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.down_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)],
				cfg.embedding_length,
				layer_data.shared_ff_len,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
		}
		if command_err = vk.cmd_end_and_submit(&command); command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
	}
	return .None
}

// qwen4_vk_hybrid_forward_token runs one trunk token exactly like
// `qwen4_forward_token`, except every MoE block goes through the hybrid
// executor. The attention, GDN, PLE and hyper-connection stages stay on the CPU
// backend, so this is the full-model driver for the real-model parity run.
qwen4_vk_hybrid_forward_token :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
	compute_logits := true,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	if weights == nil || state == nil || scratch == nil || executor == nil ||
		executor.weights != weights {
		return nil, .Invalid_Argument
	}
	if pos < 0 || pos >= state.max_seq || int(token_id) < 0 || int(token_id) >= weights.cfg.vocab_size ||
		scratch.max_cols < state.hidden {
		return nil, .Invalid_Argument
	}
	cfg := &weights.cfg
	if len(weights.blocks) != cfg.trunk_block_count {
		return nil, .Unsupported_Weights
	}
	if pos == 0 {
		state.ple.history = {-1, -1}
	}
	cpu.embed_row(
		weights.token_embd.data,
		weights.token_embd.dtype,
		int(token_id),
		state.width,
		state.scratch.embd,
	)
	for stream in 0 ..< state.streams {
		copy(state.res_hc[stream*state.width:(stream+1)*state.width], state.scratch.embd)
	}

	for layer in 0 ..< cfg.trunk_block_count {
		block := &weights.blocks[layer]
		qwen4_vk_hybrid_prefetch_block(block)
		trunk_start := qwen4_vk_hybrid_tick(executor)
		if block.has_ple {
			qwen4_ple_apply(weights, state, scratch, pool, token_id, layer, pos)
		}
		qwen4_hc_mix_layer(state, scratch, block, attn = true)
		switch block.kind {
		case .Recurrent:
			qwen4_gdn_layer(weights, state, scratch, pool, block, layer)
		case .Full_Attention, .Mtp:
			qwen4_attention_layer(weights, state, scratch, pool, block, layer, pos)
		}
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
		qwen4_hc_mix_layer(state, scratch, block, attn = false)
		qwen4_vk_hybrid_elapsed(executor, trunk_start, &executor.profile.trunk_ns)

		moe_start := qwen4_vk_hybrid_tick(executor)
		if moe_err := qwen4_vk_hybrid_moe_forward(
			executor,
			layer,
			u64(pos),
			state.scratch.mixed,
			state.scratch.layer_out,
			scratch,
			pool,
		); moe_err != .None {
			return nil, moe_err
		}
		qwen4_vk_hybrid_elapsed(executor, moe_start, &executor.profile.moe_ns)
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
	}

	head_start := qwen4_vk_hybrid_tick(executor)
	qwen4_hc_head(weights, state, scratch)
	qwen4_vk_hybrid_elapsed(executor, head_start, &executor.profile.head_ns)
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos+1
	executor.profile.forwards += 1
	if !compute_logits {
		return nil, .None
	}
	logits_start := qwen4_vk_hybrid_tick(executor)
	cpu.mat_vec(state.scratch.logits, qwen4_mat_weight(weights.output), state.scratch.head, scratch, pool)
	qwen4_vk_hybrid_elapsed(executor, logits_start, &executor.profile.logits_ns)
	return state.scratch.logits, .None
}

// qwen4_vk_hybrid_forward_tokens feeds `tokens` through the hybrid driver and
// returns the logits of the last token. Earlier tokens skip the output
// projection.
qwen4_vk_hybrid_forward_tokens :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tokens: []i32,
	start_pos: int,
	compute_logits := true,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	if len(tokens) == 0 {
		return nil, .None
	}
	for token, index in tokens {
		last := index+1 == len(tokens)
		result, step_err := qwen4_vk_hybrid_forward_token(
			weights,
			state,
			scratch,
			pool,
			executor,
			token,
			start_pos+index,
			compute_logits && last,
		)
		if step_err != .None {
			return nil, step_err
		}
		logits = result
	}
	return logits, .None
}

// qwen4_vk_hybrid_weights_supported validates that every MoE matrix can be
// dispatched by a Wave64 GEMV kernel at this model's geometry.
@(private)
qwen4_vk_hybrid_weights_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	// `qwen4_moe_route.comp` keeps the expert probabilities in a 256-entry
	// workgroup table, so the router cannot serve a wider expert set.
	if cfg.expert_count > 256 || width%4 != 0 {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(Qwen4_Vk_Hybrid_Gemv.F32, cfg.expert_count, width, 0); !ok {
		return false
	}
	for &block in executor.weights.blocks {
		if block.ffn_gate_inp.dtype != .F32 || block.ffn_gate_inp_shexp.dtype != .F32 {
			return false
		}
		dtypes := [3]struct {
			dtype: tensor.DType,
			rows:  int,
			cols:  int,
		}{
			{block.ffn_gate_exps.dtype, ff, width},
			{block.ffn_up_exps.dtype, ff, width},
			{block.ffn_down_exps.dtype, width, ff},
		}
		for entry in dtypes {
			kernel, supported := qwen4_vk_hybrid_dtype_kernel(entry.dtype)
			if !supported {
				return false
			}
			if _, _, ok := qwen4_vk_hybrid_gemv_plan(kernel, entry.rows, entry.cols, 0); !ok {
				return false
			}
		}
	}
	// A shared expert the GPU cannot consume stays on the CPU; F16 is the only
	// dtype the loader admits that lands there, and the CPU backend handles it.
	return true
}

// qwen4_vk_hybrid_shared_supported reports whether the shared expert can run on
// the GPU: all three matrices need a kernel that accepts their dtype, shape and
// activation width.
@(private)
qwen4_vk_hybrid_shared_supported :: proc(
	gate, up, down: Tensor_View,
	width, shared_ff: int,
) -> bool {
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(gate.dtype)
	up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(up.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(down.dtype)
	if !gate_ok || !up_ok || !down_ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, shared_ff, width, 0); !ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(up_kernel, shared_ff, width, 0); !ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, shared_ff, 0); !ok {
		return false
	}
	return true
}

// qwen4_vk_hybrid_prepare_layout sizes one expert slab, computes the bytes the
// always-resident MoE weights occupy, and plans the global pool.
@(private)
qwen4_vk_hybrid_prepare_layout :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	options: Qwen4_Vk_Hybrid_Options,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	weights := executor.weights
	properties: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(executor.ctx.physical_device, &properties)
	alignment := u64(properties.limits.minStorageBufferOffsetAlignment)
	if alignment < QWEN4_VK_HYBRID_ALIGNMENT_FLOOR {
		alignment = QWEN4_VK_HYBRID_ALIGNMENT_FLOOR
	}

	max_gate: u64
	max_up: u64
	max_down: u64
	max_dense: u64
	dense_bytes: u64
	for &block in weights.blocks {
		gate_bytes := u64(expert_slice_bytes(block.ffn_gate_exps))
		up_bytes := u64(expert_slice_bytes(block.ffn_up_exps))
		down_bytes := u64(expert_slice_bytes(block.ffn_down_exps))
		if gate_bytes == 0 || up_bytes == 0 || down_bytes == 0 {
			return .Unsupported_Weights
		}
		max_gate = max(max_gate, gate_bytes)
		max_up = max(max_up, up_bytes)
		max_down = max(max_down, down_bytes)
		shared_gpu := qwen4_vk_hybrid_shared_supported(
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			weights.cfg.embedding_length,
			weights.cfg.shared_ff_len,
		)
		router_bytes := qwen4_vk_hybrid_padded_weight_bytes(block.ffn_gate_inp)
		if router_bytes == 0 {
			return .Unsupported_Weights
		}
		dense_bytes = saturating_add(dense_bytes, router_bytes)
		max_dense = max(max_dense, router_bytes)
		if !shared_gpu {
			continue
		}
		shared_views := [4]Tensor_View{
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			block.ffn_gate_inp_shexp,
		}
		for view in shared_views {
			bytes := qwen4_vk_hybrid_padded_weight_bytes(view)
			if bytes == 0 {
				return .Unsupported_Weights
			}
			dense_bytes = saturating_add(dense_bytes, bytes)
			max_dense = max(max_dense, bytes)
		}
	}
	if max_gate == 0 || max_up == 0 || max_down == 0 || max_dense == 0 {
		return .Unsupported_Weights
	}
	executor.gate_capacity = qwen4_vk_hybrid_align_up(max_gate+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	executor.up_capacity = qwen4_vk_hybrid_align_up(max_up+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	executor.down_capacity = qwen4_vk_hybrid_align_up(max_down+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	executor.up_offset = executor.gate_capacity
	executor.down_offset = executor.up_offset+executor.up_capacity
	executor.slab_stride = executor.down_offset+executor.down_capacity
	if executor.gate_capacity == 0 || executor.slab_stride <= executor.down_offset ||
		executor.slab_stride > u64(max(int)) {
		return .Invalid_Argument
	}
	executor.transfer_capacity = int(max(max_dense, executor.slab_stride))

	plan_budget := qwen4_vk_hybrid_vram_budget(executor, options)
	if plan_budget == 0 {
		return .Unsupported_Device
	}
	reserved := saturating_add(dense_bytes, options.reserved_vram_bytes)
	layout := residency_layout_for({
		dense_vram_bytes  = reserved,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = executor.slab_stride,
		total_experts     = qwen4_total_experts(weights),
		vram_budget_bytes = plan_budget,
	})
	if options.slab_limit > 0 && options.slab_limit < layout.total_slabs {
		// `residency_manager_init` re-derives the count from the budget, so the
		// clamp is expressed as the exact budget that yields it.
		target := saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
		target = saturating_add(target, u64(options.slab_limit)*executor.slab_stride)
		layout = residency_layout_for({
			dense_vram_bytes  = reserved,
			kv_ssm_vram_bytes = 0,
			expert_slab_bytes = executor.slab_stride,
			total_experts     = qwen4_total_experts(weights),
			vram_budget_bytes = target,
		})
	}
	executor.layout = layout
	if err := residency_manager_init(
		&executor.residency,
		layout,
		weights.cfg.trunk_block_count,
		weights.cfg.expert_count,
		executor.allocator,
		loc,
	); err != .None {
		return .Residency_Init_Failed
	}
	executor.layout.total_slabs = executor.residency.total_slabs
	return .None
}

// qwen4_vk_hybrid_vram_budget turns the option and device telemetry into one
// byte budget. An explicit total is used as given so tests stay deterministic;
// auto-detection subtracts the VRAM other clients hold, then holds back
// QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR of the remainder.
@(private)
qwen4_vk_hybrid_vram_budget :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	options: Qwen4_Vk_Hybrid_Options,
) -> u64 {
	if options.vram_total_bytes != 0 {
		return options.vram_total_bytes
	}
	memory := vk.query_memory_budget(&executor.ctx)
	total := memory.device_local_budget_bytes
	if total == 0 {
		total = memory.device_local_size_bytes
	}
	if total == 0 {
		return 0
	}
	base := total
	if memory.device_local_usage_bytes > 0 {
		// The driver already accounts for current usage in its budget.
		base = memory.device_local_budget_bytes
	} else {
		external := qwen4_vk_hybrid_vram_used_bytes(&executor.ctx)
		if external > 0 && external < total {
			base = total-external
		}
	}
	if base == 0 {
		return 0
	}
	return base-base/QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR
}

// qwen4_vk_hybrid_padded_weight_bytes is the device size of one dense MoE
// tensor: its payload plus the kernel tail slack, rounded to a whole word.
@(private)
qwen4_vk_hybrid_padded_weight_bytes :: proc(view: Tensor_View) -> u64 {
	if len(view.data) == 0 {
		return 0
	}
	return qwen4_vk_hybrid_align_up(u64(len(view.data))+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, 4)
}

@(private)
qwen4_vk_hybrid_load_pipelines :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> Qwen4_Vk_Hybrid_Error {
	shader_names := [QWEN4_VK_HYBRID_GEMV_COUNT]string{
		"qwen4_gemv_f32.spv",
		"gemv_bf16.spv",
		"gemv_q8_0.spv",
		"gemv_q4_k.spv",
		"gemv_q5_k.spv",
		"gemv_q6_k.spv",
		"gemv_iq4_xs.spv",
	}
	for name, index in shader_names {
		if err := qwen4_vk_hybrid_create_pipeline(
			executor,
			&executor.pipelines.gemv[index],
			name,
			3,
			u32(size_of(Qwen4_Vk_Hybrid_Gemv_Params)),
		); err != .None {
			return err
		}
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.route,
		"qwen4_moe_route.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_Route_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.combine,
		"qwen4_moe_combine.spv",
		6,
		u32(size_of(Qwen4_Vk_Hybrid_Combine_Params)),
	); err != .None {
		return err
	}
	return qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.swiglu,
		"lfm3_swiglu.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_SwiGLU_Params)),
	)
}

@(private)
qwen4_vk_hybrid_create_pipeline :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Compute_Pipeline,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> Qwen4_Vk_Hybrid_Error {
	shader, shader_err := vk.load_shader(shader_name, executor.allocator)
	if shader_err != .None {
		executor.last_vk_error = shader_err
		return .Vulkan
	}
	defer vk.destroy_shader(&shader, executor.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(&executor.ctx, shader.words, bindings, push_size)
	if pipeline_err != .None {
		executor.last_vk_error = pipeline_err
		return .Vulkan
	}
	dst^ = pipeline
	return .None
}

@(private)
qwen4_vk_hybrid_allocate_buffers :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	weights := executor.weights
	cfg := &weights.cfg
	layers, layers_err := make([]Qwen4_Vk_Hybrid_Layer, cfg.trunk_block_count, executor.allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	executor.layers = layers
	for &layer in executor.layers {
		layer.shared_ff_len = cfg.shared_ff_len
	}

	selected_ids, ids_err := make([]u32, cfg.expert_used_count, executor.allocator, loc)
	if ids_err != nil {
		return .Out_Of_Memory
	}
	executor.selected_ids_host = selected_ids
	selected_weights, selected_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if selected_err != nil {
		return .Out_Of_Memory
	}
	executor.selected_weights_host = selected_weights
	router_ids, router_ids_err := make([]i32, cfg.expert_used_count, executor.allocator, loc)
	if router_ids_err != nil {
		return .Out_Of_Memory
	}
	executor.router_ids_host = router_ids
	router_logits, router_logits_err := make([]f32, cfg.expert_count, executor.allocator, loc)
	if router_logits_err != nil {
		return .Out_Of_Memory
	}
	executor.router_logits_host = router_logits
	cpu_refs, refs_err := make([]Qwen4_Moe_Cpu_Expert_Ref, cfg.expert_used_count, executor.allocator, loc)
	if refs_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_refs = cpu_refs
	gpu_weights, gpu_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if gpu_err != nil {
		return .Out_Of_Memory
	}
	executor.gpu_weights_host = gpu_weights
	gpu_slots, slots_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if slots_err != nil {
		return .Out_Of_Memory
	}
	executor.gpu_slots_host = gpu_slots
	route_check_ids, check_ids_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if check_ids_err != nil {
		return .Out_Of_Memory
	}
	executor.route_check_ids = route_check_ids
	route_check_weights, check_weights_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if check_weights_err != nil {
		return .Out_Of_Memory
	}
	executor.route_check_weights = route_check_weights
	cpu_partial, partial_err := make([]f32, cfg.embedding_length, executor.allocator, loc)
	if partial_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_partial_host = cpu_partial
	accesses, accesses_err := make([]Residency_Access, cfg.expert_used_count, executor.allocator, loc)
	if accesses_err != nil {
		return .Out_Of_Memory
	}
	executor.accesses = accesses
	slab_indices, slab_indices_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if slab_indices_err != nil {
		return .Out_Of_Memory
	}
	executor.slab_indices = slab_indices

	executor.ff_capacity = max(cfg.expert_ff_len, cfg.shared_ff_len)
	cpu_gate, gate_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if gate_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_gate = cpu_gate
	cpu_up, up_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if up_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_up = cpu_up
	cpu_swiglu, swiglu_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if swiglu_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_swiglu = cpu_swiglu
	cpu_down, down_err := make([]f32, cfg.embedding_length, executor.allocator, loc)
	if down_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_down = cpu_down

	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.transfer_staging, u64(executor.transfer_capacity), .Staging, {.TRANSFER_SRC}); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.input, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.router_logits, u64(cfg.expert_count*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.selected_ids, u64(cfg.expert_used_count*size_of(u32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.selected_weights, u64(cfg.expert_used_count*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_gate, u64(executor.ff_capacity*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_up, u64(executor.ff_capacity*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_swiglu, u64(executor.ff_capacity*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(
		executor,
		&executor.buffers.expert_outputs,
		u64(cfg.expert_used_count*cfg.embedding_length*size_of(f32)),
		.Host_Visible,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.gpu_weights, u64(cfg.expert_used_count*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.shared_out, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.shared_gate, u64(size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.cpu_partial, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.output, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}

	total_slabs := executor.residency.total_slabs
	if total_slabs <= 0 {
		return .None
	}
	slabs, slabs_err := make([]Qwen4_Vk_Hybrid_Slab, total_slabs, executor.allocator, loc)
	if slabs_err != nil {
		return .Out_Of_Memory
	}
	executor.slabs = slabs
	slabs_per_chunk := int(QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES/executor.slab_stride)
	if slabs_per_chunk <= 0 {
		slabs_per_chunk = 1
	}
	chunk_count := (total_slabs+slabs_per_chunk-1)/slabs_per_chunk
	pool, pool_err := make([]vk.Buffer, chunk_count, executor.allocator, loc)
	if pool_err != nil {
		return .Out_Of_Memory
	}
	executor.slab_pool = pool
	remaining := total_slabs
	for chunk in 0 ..< chunk_count {
		count := min(slabs_per_chunk, remaining)
		if err := qwen4_vk_hybrid_create_buffer(
			executor,
			&executor.slab_pool[chunk],
			executor.slab_stride*u64(count),
			.Device_Local,
		); err != .None {
			return err
		}
		remaining -= count
	}
	return .None
}

@(private)
qwen4_vk_hybrid_upload_dense_weights :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	for &block, index in executor.weights.blocks {
		layer_data := &executor.layers[index]
		layer_data.shared_gpu = qwen4_vk_hybrid_shared_supported(
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			cfg.embedding_length,
			cfg.shared_ff_len,
		)
		if layer_data.shared_gpu {
			layer_data.gate_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_shexp.dtype)
			layer_data.up_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_up_shexp.dtype)
			layer_data.down_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_down_shexp.dtype)
		}
		views := [QWEN4_VK_HYBRID_DENSE_COUNT]Tensor_View{
			block.ffn_gate_inp,
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			block.ffn_gate_inp_shexp,
		}
		for view, weight_index in views {
			if weight_index != int(Qwen4_Vk_Hybrid_Dense.Router) && !layer_data.shared_gpu {
				continue
			}
			padded := qwen4_vk_hybrid_padded_weight_bytes(view)
			if padded == 0 || padded > u64(executor.transfer_capacity) {
				return .Unsupported_Weights
			}
			if err := qwen4_vk_hybrid_create_buffer(
				executor,
				&layer_data.weights[weight_index],
				padded,
				.Device_Local,
				{.STORAGE_BUFFER, .TRANSFER_DST},
			); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_transfer_dense(executor, &layer_data.weights[weight_index], view.data, padded); err != .None {
				return err
			}
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_create_descriptor_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	// One set per dense tensor, three per slab, and the three static sets:
	// route, combine and SwiGLU.
	set_count := u64(len(executor.layers))*QWEN4_VK_HYBRID_DENSE_COUNT +
		u64(len(executor.slabs))*3 + 3
	if set_count == 0 || set_count > u64(max(u32)) || set_count*6 > u64(max(u32)) {
		return .Invalid_Argument
	}
	size := vulkan.DescriptorPoolSize{type = .STORAGE_BUFFER, descriptorCount = u32(set_count*6)}
	pool_info := vulkan.DescriptorPoolCreateInfo{
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.FREE_DESCRIPTOR_SET},
		maxSets       = u32(set_count),
		poolSizeCount = 1,
		pPoolSizes    = &size,
	}
	result := vulkan.CreateDescriptorPool(executor.ctx.device, &pool_info, nil, &executor.descriptor_pool)
	executor.ctx.last_result = result
	if result != .SUCCESS {
		executor.last_vk_error = .Descriptor_Pool_Create_Failed
		return .Vulkan
	}
	return .None
}

@(private)
qwen4_vk_hybrid_create_descriptors :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	for &layer in executor.layers {
		kernels := [QWEN4_VK_HYBRID_DENSE_COUNT]Qwen4_Vk_Hybrid_Gemv{
			Qwen4_Vk_Hybrid_Gemv.F32,
			layer.gate_kernel,
			layer.up_kernel,
			layer.down_kernel,
			Qwen4_Vk_Hybrid_Gemv.F32,
		}
		for weight_index in 0 ..< QWEN4_VK_HYBRID_DENSE_COUNT {
			if weight_index != int(Qwen4_Vk_Hybrid_Dense.Router) && !layer.shared_gpu {
				continue
			}
			pipeline := &executor.pipelines.gemv[int(kernels[weight_index])]
			set, set_err := qwen4_vk_hybrid_allocate_set(executor, pipeline)
			if set_err != .None {
				return set_err
			}
			layer.sets[weight_index] = set
			input := &executor.buffers.input
			output := &executor.buffers.router_logits
			switch Qwen4_Vk_Hybrid_Dense(weight_index) {
			case .Router:
				output = &executor.buffers.router_logits
			case .Shared_Gate:
				output = &executor.buffers.expert_gate
			case .Shared_Up:
				output = &executor.buffers.expert_up
			case .Shared_Down:
				input = &executor.buffers.expert_swiglu
				output = &executor.buffers.shared_out
			case .Shared_Bias:
				output = &executor.buffers.shared_gate
			}
			ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
				{buffer = &layer.weights[weight_index], range = layer.weights[weight_index].size},
				{buffer = input, range = input.size},
				{buffer = output, range = output.size},
			}
			if update_err := qwen4_vk_hybrid_update_descriptor_set(executor, set, ranges[:]); update_err != .None {
				return update_err
			}
		}
	}

	route_ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
		{buffer = &executor.buffers.router_logits, range = executor.buffers.router_logits.size},
		{buffer = &executor.buffers.selected_ids, range = executor.buffers.selected_ids.size},
		{buffer = &executor.buffers.selected_weights, range = executor.buffers.selected_weights.size},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.route, &executor.route_set, route_ranges[:]); err != .None {
		return err
	}
	combine_ranges := [6]Qwen4_Vk_Hybrid_Buffer_Range{
		{buffer = &executor.buffers.expert_outputs, range = executor.buffers.expert_outputs.size},
		{buffer = &executor.buffers.gpu_weights, range = executor.buffers.gpu_weights.size},
		{buffer = &executor.buffers.shared_out, range = executor.buffers.shared_out.size},
		{buffer = &executor.buffers.shared_gate, range = executor.buffers.shared_gate.size},
		{buffer = &executor.buffers.cpu_partial, range = executor.buffers.cpu_partial.size},
		{buffer = &executor.buffers.output, range = executor.buffers.output.size},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.combine, &executor.combine_set, combine_ranges[:]); err != .None {
		return err
	}
	swiglu_ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
		{buffer = &executor.buffers.expert_gate, range = executor.buffers.expert_gate.size},
		{buffer = &executor.buffers.expert_up, range = executor.buffers.expert_up.size},
		{buffer = &executor.buffers.expert_swiglu, range = executor.buffers.expert_swiglu.size},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.swiglu, &executor.swiglu_set, swiglu_ranges[:]); err != .None {
		return err
	}

	// Every GEMV pipeline declares the same three storage-buffer bindings and the
	// same push range, so the set layouts are identically defined and one set is
	// valid for whichever quantized pipeline the block's dtype selects.
	layout_pipeline := &executor.pipelines.gemv[int(Qwen4_Vk_Hybrid_Gemv.Q4_K)]
	for slab_index in 0 ..< len(executor.slabs) {
		slab := &executor.slabs[slab_index]
		chunk := slab_index/qwen4_vk_hybrid_slabs_per_chunk(executor)
		offset := u64(slab_index%qwen4_vk_hybrid_slabs_per_chunk(executor))*executor.slab_stride
		slab.chunk = chunk
		slab.offset = offset
		buffer := &executor.slab_pool[chunk]
		gate_ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
			{buffer = buffer, offset = offset, range = executor.gate_capacity},
			{buffer = &executor.buffers.input, range = executor.buffers.input.size},
			{buffer = &executor.buffers.expert_gate, range = executor.buffers.expert_gate.size},
		}
		gate_set, gate_err := qwen4_vk_hybrid_make_expert_set(executor, layout_pipeline, gate_ranges[:])
		if gate_err != .None {
			return gate_err
		}
		slab.gate = gate_set
		up_ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
			{buffer = buffer, offset = offset+executor.up_offset, range = executor.up_capacity},
			{buffer = &executor.buffers.input, range = executor.buffers.input.size},
			{buffer = &executor.buffers.expert_up, range = executor.buffers.expert_up.size},
		}
		up_set, up_err := qwen4_vk_hybrid_make_expert_set(executor, layout_pipeline, up_ranges[:])
		if up_err != .None {
			return up_err
		}
		slab.up = up_set
		down_ranges := [3]Qwen4_Vk_Hybrid_Buffer_Range{
			{buffer = buffer, offset = offset+executor.down_offset, range = executor.down_capacity},
			{buffer = &executor.buffers.expert_swiglu, range = executor.buffers.expert_swiglu.size},
			{buffer = &executor.buffers.expert_outputs, range = executor.buffers.expert_outputs.size},
		}
		down_set, down_err := qwen4_vk_hybrid_make_expert_set(executor, layout_pipeline, down_ranges[:])
		if down_err != .None {
			return down_err
		}
		slab.down = down_set
	}
	return .None
}

@(private)
qwen4_vk_hybrid_slabs_per_chunk :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> int {
	if executor.slab_stride == 0 {
		return 1
	}
	count := int(QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES/executor.slab_stride)
	return max(count, 1)
}

@(private)
qwen4_vk_hybrid_make_expert_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	pipeline: ^vk.Compute_Pipeline,
	ranges: []Qwen4_Vk_Hybrid_Buffer_Range,
) -> (set: vulkan.DescriptorSet, err: Qwen4_Vk_Hybrid_Error) {
	set, err = qwen4_vk_hybrid_allocate_set(executor, pipeline)
	if err != .None {
		return
	}
	err = qwen4_vk_hybrid_update_descriptor_set(executor, set, ranges)
	return
}

@(private)
qwen4_vk_hybrid_make_static_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	pipeline: ^vk.Compute_Pipeline,
	set: ^vulkan.DescriptorSet,
	ranges: []Qwen4_Vk_Hybrid_Buffer_Range,
) -> Qwen4_Vk_Hybrid_Error {
	allocated, alloc_err := qwen4_vk_hybrid_allocate_set(executor, pipeline)
	if alloc_err != .None {
		return alloc_err
	}
	set^ = allocated
	return qwen4_vk_hybrid_update_descriptor_set(executor, allocated, ranges)
}

@(private)
qwen4_vk_hybrid_allocate_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	pipeline: ^vk.Compute_Pipeline,
) -> (set: vulkan.DescriptorSet, err: Qwen4_Vk_Hybrid_Error) {
	allocate_info := vulkan.DescriptorSetAllocateInfo{
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = executor.descriptor_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &pipeline.descriptor_set_layout,
	}
	result := vulkan.AllocateDescriptorSets(executor.ctx.device, &allocate_info, &set)
	executor.ctx.last_result = result
	if result != .SUCCESS {
		executor.last_vk_error = .Descriptor_Set_Allocate_Failed
		return {}, .Vulkan
	}
	return set, .None
}

@(private)
qwen4_vk_hybrid_update_descriptor_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	set: vulkan.DescriptorSet,
	ranges: []Qwen4_Vk_Hybrid_Buffer_Range,
) -> Qwen4_Vk_Hybrid_Error {
	if len(ranges) == 0 || len(ranges) > vk.MAX_PIPELINE_BINDINGS {
		return .Invalid_Argument
	}
	infos: [vk.MAX_PIPELINE_BINDINGS]vulkan.DescriptorBufferInfo
	writes: [vk.MAX_PIPELINE_BINDINGS]vulkan.WriteDescriptorSet
	for range, index in ranges {
		if range.buffer == nil || range.buffer.handle == 0 || range.range == 0 ||
			range.offset+range.range > range.buffer.size {
			return .Invalid_Argument
		}
		infos[index] = vulkan.DescriptorBufferInfo{
			buffer = range.buffer.handle,
			offset = vulkan.DeviceSize(range.offset),
			range  = vulkan.DeviceSize(range.range),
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
	vulkan.UpdateDescriptorSets(executor.ctx.device, u32(len(ranges)), &writes[0], 0, nil)
	return .None
}

@(private)
qwen4_vk_hybrid_create_buffer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	size: u64,
	kind: vk.Buffer_Kind,
	usage: vulkan.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
) -> Qwen4_Vk_Hybrid_Error {
	if size == 0 {
		return .Invalid_Argument
	}
	buffer, err := vk.create_buffer(&executor.ctx, size, kind, usage)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	dst^ = buffer
	executor.vram_accounted_bytes = saturating_add(executor.vram_accounted_bytes, size)
	return .None
}

@(private)
qwen4_vk_hybrid_destroy_buffers :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	buffers := [13]^vk.Buffer{
		&executor.buffers.input,
		&executor.buffers.router_logits,
		&executor.buffers.selected_ids,
		&executor.buffers.selected_weights,
		&executor.buffers.expert_gate,
		&executor.buffers.expert_up,
		&executor.buffers.expert_swiglu,
		&executor.buffers.expert_outputs,
		&executor.buffers.gpu_weights,
		&executor.buffers.shared_out,
		&executor.buffers.shared_gate,
		&executor.buffers.cpu_partial,
		&executor.buffers.output,
	}
	for &buffer in buffers {
		vk.destroy_buffer(&executor.ctx, buffer)
	}
}

@(private)
qwen4_vk_hybrid_transfer_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	bytes: []u8,
	padded: u64,
) -> Qwen4_Vk_Hybrid_Error {
	if len(bytes) == 0 || padded < u64(len(bytes)) || padded > u64(executor.transfer_capacity) {
		return .Invalid_Argument
	}
	staging := executor.transfer_staging.mapped
	mem.copy(staging, raw_data(bytes), len(bytes))
	qwen4_vk_hybrid_zero_bytes(staging, int(padded), len(bytes))
	if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, padded); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_zero_bytes :: proc(staging: rawptr, padded, used: int) {
	if padded <= used {
		return
	}
	base := uintptr(staging)
	mem.set(rawptr(base+uintptr(used)), 0, padded-used)
}

@(private)
qwen4_vk_hybrid_upload_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, expert, slab: int,
) -> Qwen4_Vk_Hybrid_Error {
	if slab < 0 || slab >= len(executor.slabs) {
		return .Invalid_Argument
	}
	block := &executor.weights.blocks[layer]
	gate := expert_slice(block.ffn_gate_exps, expert)
	up := expert_slice(block.ffn_up_exps, expert)
	down := expert_slice(block.ffn_down_exps, expert)
	if gate == nil || up == nil || down == nil {
		return .Unsupported_Weights
	}
	staging := executor.transfer_staging.mapped
	regions := [3]struct {
		offset: u64,
		used:   int,
		cap:    u64,
		data:   []u8,
	}{
		{0, len(gate), executor.gate_capacity, gate},
		{executor.up_offset, len(up), executor.up_capacity, up},
		{executor.down_offset, len(down), executor.down_capacity, down},
	}
	for region in regions {
		if region.used == 0 || u64(region.used) > region.cap {
			return .Unsupported_Weights
		}
		base := uintptr(staging)
		mem.copy(rawptr(base+uintptr(region.offset)), raw_data(region.data), region.used)
		mem.set(rawptr(base+uintptr(region.offset)+uintptr(region.used)), 0, int(region.cap)-region.used)
	}
	slab_data := &executor.slabs[slab]
	if slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
		return .Invalid_Argument
	}
	if err := vk.copy_buffer(
		&executor.ctx,
		&executor.slab_pool[slab_data.chunk],
		&executor.transfer_staging,
		executor.slab_stride,
		slab_data.offset,
	); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

// qwen4_vk_hybrid_prefetch asks the kernel to start readahead for a payload the
// CPU tier is about to scan. `MADV_RANDOM` on the shard mapping disables
// per-fault readahead, so a 1.8 MiB expert scan otherwise faults 4 KiB at a time.
@(private)
qwen4_vk_hybrid_prefetch :: proc(data: []u8) {
	when ODIN_OS == .Linux {
		if len(data) == 0 {
			return
		}
		page := 4096
		base := uintptr(raw_data(data))
		start := base & ~(uintptr(page)-1)
		end := (base+uintptr(len(data))+uintptr(page)-1) & ~(uintptr(page)-1)
		if end <= start {
			return
		}
		_ = posix.posix_madvise(rawptr(start), c.size_t(end-start), .WILLNEED)
	}
}

// qwen4_vk_hybrid_prefetch_block warms the dense tensors of one block before the
// CPU trunk reads them. Routed expert tensors are excluded: they are 500 MiB per
// block and only the selected slices are ever touched.
@(private)
qwen4_vk_hybrid_prefetch_block :: proc(block: ^Qwen4_Block_Weights) {
	fields := reflect.struct_fields_zipped(type_of(block^))
	base := uintptr(rawptr(block))
	for field in fields {
		if field.type != type_info_of(Tensor_View) {
			continue
		}
		if len(field.name) >= 5 && field.name[len(field.name)-5:] == "_exps" {
			continue
		}
		view := (^Tensor_View)(rawptr(base+field.offset))^
		qwen4_vk_hybrid_prefetch(view.data)
	}
}

// qwen4_vk_hybrid_verify_route compares the fast host route with the reference
// route for the same activation: `cpu.mat_vec` over the router weights followed
// by `cpu.qwen4_moe_route`. It exists for parity diagnosis: a near-tie in the
// top-k can flip under a different summation order, and that shows up here
// before it shows up in the logits.
@(private)
qwen4_vk_hybrid_verify_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	input: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) {
	cfg := &executor.weights.cfg
	if cfg.expert_count > len(executor.cpu_down) || cfg.expert_count > len(executor.cpu_gate) {
		return
	}
	logits := executor.cpu_down[:cfg.expert_count]
	probabilities := executor.cpu_gate[:cfg.expert_count]
	block := &executor.weights.blocks[layer]
	cpu.mat_vec(logits, qwen4_vk_hybrid_mat_weight(block.ffn_gate_inp), input, scratch, pool)
	top := cpu.qwen4_moe_route(
		executor.route_check_ids,
		executor.route_check_weights,
		logits,
		probabilities,
	)
	executor.counters.route_checks += 1
	for slot in 0 ..< top {
		if executor.selected_ids_host[slot] != u32(executor.route_check_ids[slot]) {
			executor.counters.route_mismatches += 1
			return
		}
	}
}

@(private)
qwen4_vk_hybrid_run_cpu_shared :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	block: ^Qwen4_Block_Weights,
	input: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	cpu.mat_vec(executor.cpu_gate, qwen4_vk_hybrid_mat_weight(block.ffn_gate_shexp), input, scratch, pool)
	cpu.mat_vec(executor.cpu_up, qwen4_vk_hybrid_mat_weight(block.ffn_up_shexp), input, scratch, pool)
	cpu.swiglu(executor.cpu_swiglu, executor.cpu_gate, executor.cpu_up)
	cpu.mat_vec(executor.cpu_down, qwen4_vk_hybrid_mat_weight(block.ffn_down_shexp), executor.cpu_swiglu, scratch, pool)
	cpu.mat_vec(executor.shared_gate_host[:], qwen4_vk_hybrid_mat_weight(block.ffn_gate_inp_shexp), input, scratch, pool)
	mem.copy(executor.buffers.shared_out.mapped, raw_data(executor.cpu_down), cfg.embedding_length*size_of(f32))
	mem.copy(executor.buffers.shared_gate.mapped, raw_data(executor.shared_gate_host[:]), size_of(f32))
	return .None
}

@(private)
qwen4_vk_hybrid_mat_weight :: proc(view: Tensor_View) -> cpu.Mat_Weight {
	return {data = view.data, dtype = view.dtype, rows = view.rows, cols = view.cols}
}

@(private)
qwen4_vk_hybrid_dispatch_gemv :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	n, k: int,
	output_offset: int,
) -> Qwen4_Vk_Hybrid_Error {
	if n <= 0 || k <= 0 || output_offset < 0 || n > int(max(u32)) || k > int(max(u32)) ||
		output_offset > int(max(u32)) || set == 0 {
		return .Invalid_Argument
	}
	pipeline := &executor.pipelines.gemv[int(kernel)]
	params, groups, plan_ok := qwen4_vk_hybrid_gemv_plan(kernel, n, k, output_offset)
	if !plan_ok {
		return .Unsupported_Weights
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, groups)
	return .None
}

// qwen4_vk_hybrid_gemv_plan mirrors the Wave64 GEMV dispatch planner: one
// workgroup covers ROWS_PER_LANE rows per lane group, lanes share a row as evenly
// as possible while keeping idle lanes at or below one eighth, and every kernel
// requires its own activation width granularity.
@(private)
qwen4_vk_hybrid_gemv_plan :: proc(
	kernel: Qwen4_Vk_Hybrid_Gemv,
	n, k, output_offset: int,
) -> (params: Qwen4_Vk_Hybrid_Gemv_Params, groups: u32, ok: bool) {
	if n <= 0 || k <= 0 || output_offset < 0 || output_offset+n > int(max(u32)) {
		return {}, 0, false
	}
	unit_width := 32
	rows_per_lane := 4
	many_units := true
	switch kernel {
	case .F32:
		unit_width = 4
		rows_per_lane = 4
		many_units = false
	case .BF16:
		unit_width = 8
	case .Q8_0:
		unit_width = 32
	case .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		// These kernels address a superblock through `k >> 8`, so the activation
		// width must be a whole number of 256-element blocks.
		unit_width = 256
	}
	if k%unit_width != 0 {
		return {}, 0, false
	}
	params = {
		n             = u32(n),
		k             = u32(k),
		output_offset = u32(output_offset),
	}
	if !many_units {
		return params, u32((n+rows_per_lane-1)/rows_per_lane), true
	}
	units_per_row := k/32
	log2_lanes := 6
	for log2_lanes >= 0 {
		lanes_per_row := 1 << u32(log2_lanes)
		units_per_lane := (units_per_row+lanes_per_row-1)/lanes_per_row
		used := units_per_lane*lanes_per_row
		if (used-units_per_row)*8 <= used {
			break
		}
		log2_lanes -= 1
	}
	if log2_lanes < 0 {
		return {}, 0, false
	}
	params.lanes_per_row_log2 = u32(log2_lanes)
	lanes_per_row := 1 << u32(log2_lanes)
	rows_per_group := 64/lanes_per_row*rows_per_lane
	return params, u32((n+rows_per_group-1)/rows_per_group), true
}

@(private)
qwen4_vk_hybrid_dispatch_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	top_k: int,
) -> Qwen4_Vk_Hybrid_Error {
	pipeline := &executor.pipelines.route
	params := Qwen4_Vk_Hybrid_Route_Params{
		experts = u32(executor.weights.cfg.expert_count),
		top_k = u32(top_k),
		renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.route_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, 1)
	return .None
}

@(private)
qwen4_vk_hybrid_dispatch_swiglu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	count: int,
) {
	pipeline := &executor.pipelines.swiglu
	params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(count)}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.swiglu_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32((count+63)/64))
}

@(private)
qwen4_vk_hybrid_dispatch_combine :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	width, gpu_count: int,
	has_cpu_partial: bool,
) -> Qwen4_Vk_Hybrid_Error {
	pipeline := &executor.pipelines.combine
	params := Qwen4_Vk_Hybrid_Combine_Params{
		width           = u32(width),
		gpu_experts     = u32(gpu_count),
		has_cpu_partial = has_cpu_partial ? 1 : 0,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.combine_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32((width+63)/64))
	return .None
}

@(private)
qwen4_vk_hybrid_bind_set :: proc(
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
) {
	bound_set := set
	vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, pipeline.layout, 0, 1, &bound_set, 0, nil)
}

// qwen4_vk_hybrid_submit_async ends the recording, submits it to the compute
// queue and returns its fence without waiting, so host work can overlap.
@(private)
qwen4_vk_hybrid_submit_async :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
) -> (fence: vulkan.Fence, err: Qwen4_Vk_Hybrid_Error) {
	if !command.active {
		return 0, .Invalid_Argument
	}
	result := vulkan.EndCommandBuffer(command.buffer)
	executor.ctx.last_result = result
	command.active = false
	if result != .SUCCESS {
		vulkan.FreeCommandBuffers(executor.ctx.device, executor.ctx.command_pool, 1, &command.buffer)
		executor.last_vk_error = .Command_Record_Failed
		return 0, .Vulkan
	}
	fence_info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	result = vulkan.CreateFence(executor.ctx.device, &fence_info, nil, &fence)
	executor.ctx.last_result = result
	if result != .SUCCESS {
		vulkan.FreeCommandBuffers(executor.ctx.device, executor.ctx.command_pool, 1, &command.buffer)
		executor.last_vk_error = .Submit_Failed
		return 0, .Vulkan
	}
	submitted := command.buffer
	submit_info := vulkan.SubmitInfo{
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &submitted,
	}
	result = vulkan.QueueSubmit(executor.ctx.queue, 1, &submit_info, fence)
	executor.ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyFence(executor.ctx.device, fence, nil)
		vulkan.FreeCommandBuffers(executor.ctx.device, executor.ctx.command_pool, 1, &command.buffer)
		executor.last_vk_error = .Submit_Failed
		return 0, .Vulkan
	}
	return fence, .None
}

@(private)
qwen4_vk_hybrid_submit_wait :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	fence: vulkan.Fence,
) -> Qwen4_Vk_Hybrid_Error {
	handle := fence
	result := vulkan.WaitForFences(executor.ctx.device, 1, &handle, true, vk.SUBMIT_TIMEOUT_NS)
	executor.ctx.last_result = result
	vulkan.DestroyFence(executor.ctx.device, fence, nil)
	vulkan.FreeCommandBuffers(executor.ctx.device, executor.ctx.command_pool, 1, &command.buffer)
	if result != .SUCCESS {
		executor.last_vk_error = .Submit_Failed
		return .Vulkan
	}
	return .None
}

@(private)
qwen4_vk_hybrid_host_to_compute :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.HOST}, {.COMPUTE_SHADER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
qwen4_vk_hybrid_compute_to_host :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.HOST_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &barrier, 0, nil, 0, nil)
}

// qwen4_vk_hybrid_barrier_all separates two dispatches that both read and write
// the same buffers, including across submissions.
@(private)
qwen4_vk_hybrid_barrier_all :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_READ, .SHADER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.COMPUTE_SHADER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
qwen4_vk_hybrid_dtype_kernel :: proc(dtype: tensor.DType) -> (kernel: Qwen4_Vk_Hybrid_Gemv, supported: bool) {
	switch dtype {
	case .F32:
		return .F32, true
	case .BF16:
		return .BF16, true
	case .Q8_0:
		return .Q8_0, true
	case .Q4_K:
		return .Q4_K, true
	case .Q5_K:
		return .Q5_K, true
	case .Q6_K:
		return .Q6_K, true
	case .IQ4_XS:
		return .IQ4_XS, true
	case .F16, .IQ4_NL, .Q8_K, .I32, .U32:
		return .F32, false
	}
	return .F32, false
}

@(private)
qwen4_vk_hybrid_tick :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> time.Tick {
	if executor == nil || !executor.profile_enabled {
		return {}
	}
	return time.tick_now()
}

@(private)
qwen4_vk_hybrid_elapsed :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, start: time.Tick, dst: ^u64) {
	if executor == nil || !executor.profile_enabled {
		return
	}
	nanoseconds := time.duration_nanoseconds(time.tick_since(start))
	if nanoseconds > 0 {
		dst^ += u64(nanoseconds)
	}
}

@(private)
qwen4_vk_hybrid_align_up :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 {
		return value
	}
	if value > max(u64)-(alignment-1) {
		return max(u64)
	}
	return (value+alignment-1)/alignment*alignment
}

@(private)
qwen4_vk_hybrid_vk_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	err: vk.Vk_Error,
) -> Qwen4_Vk_Hybrid_Error {
	executor.last_vk_error = err
	return .Vulkan
}

// qwen4_vk_hybrid_drm_card reads one `/sys/class/drm/cardN`. `match` reports
// whether the card's PCI ids agree with `ctx`; `found` reports whether the card
// exists.
@(private)
qwen4_vk_hybrid_drm_card :: proc(
	index: int,
	ctx: ^vk.Compute_Context,
) -> (used: u64, match: bool, found: bool) {
	path: [160]u8
	used_path := fmt.bprintf(path[:], "%s/card%d/device/mem_info_vram_used", QWEN4_VK_HYBRID_DRM_ROOT, index)
	value, ok := qwen4_vk_hybrid_read_u64_file(used_path)
	if !ok {
		return 0, false, false
	}
	if ctx == nil {
		return value, false, true
	}
	vendor_path := fmt.bprintf(path[:], "%s/card%d/device/vendor", QWEN4_VK_HYBRID_DRM_ROOT, index)
	device_path := fmt.bprintf(path[:], "%s/card%d/device/device", QWEN4_VK_HYBRID_DRM_ROOT, index)
	vendor, vendor_ok := qwen4_vk_hybrid_read_hex_file(vendor_path)
	device, device_ok := qwen4_vk_hybrid_read_hex_file(device_path)
	if vendor_ok && device_ok && u32(vendor) == ctx.caps.vendor_id && u32(device) == ctx.caps.device_id {
		match = true
	}
	return value, match, true
}

@(private)
qwen4_vk_hybrid_read_u64_file :: proc(path: string) -> (value: u64, ok: bool) {
	file, open_err := os.open(path)
	if open_err != nil {
		return 0, false
	}
	defer os.close(file)
	buffer: [64]u8
	count, read_err := os.read(file, buffer[:])
	if read_err != nil || count <= 0 {
		return 0, false
	}
	digits := 0
	for index in 0 ..< count {
		char := buffer[index]
		if char < '0' || char > '9' {
			if digits > 0 {
				break
			}
			continue
		}
		digits += 1
		value = value*10+u64(char-'0')
	}
	return value, digits > 0
}

@(private)
qwen4_vk_hybrid_read_hex_file :: proc(path: string) -> (value: u64, ok: bool) {
	file, open_err := os.open(path)
	if open_err != nil {
		return 0, false
	}
	defer os.close(file)
	buffer: [64]u8
	count, read_err := os.read(file, buffer[:])
	if read_err != nil || count <= 0 {
		return 0, false
	}
	digits := 0
	scan: for index in 0 ..< count {
		char := buffer[index]
		digit: u64
		switch {
		case char >= '0' && char <= '9':
			digit = u64(char-'0')
		case char >= 'a' && char <= 'f':
			digit = u64(char-'a')+10
		case char >= 'A' && char <= 'F':
			digit = u64(char-'A')+10
		case char == 'x' || char == 'X':
			continue
		case:
			if digits > 0 {
				break scan
			}
			continue
		}
		digits += 1
		value = value*16+digit
	}
	return value, digits > 0
}
