package model

import "../tracy"
import "base:intrinsics"
import "core:mem"
import "core:os"
import "core:slice"
import "core:time"
import "vendor:vulkan"
import cpu "../cpu"
import tensor "../tensor"
import vk "../vk"

@(private)
QWEN4_VK_DECODE_INDIRECT_STRIDE :: 2 * size_of(vulkan.DispatchIndirectCommand)

@(private)
Qwen4_Vk_Decode_Plan_Params :: struct #packed {
	layer:           u32,
	experts:         u32,
	top_k:           u32,
	chunks:          u32,
	slabs_per_chunk: u32,
	stride:         u32,
	up_offset:      u32,
	down_offset:    u32,
	gate_groups:    u32,
	down_groups:    u32,
	slab_reciprocal: u32,
	// Non-batch plan: group index that receives non-resident experts for
	// streaming. `max(u32)` keeps them on the CPU path.
	stream_chunk:   u32,
}

@(private)
qwen4_vk_plan_reciprocal :: proc(divisor: u32) -> u32 {
	return u32((u64(1) << 32) / u64(divisor)) if divisor > 1 else max(u32)
}

@(private)
Qwen4_Vk_Decode_Route_Fused_Params :: struct #packed {
	experts:           u32,
	top_k:             u32,
	floor_bits:        u32,
	up_stride:         u32,
	down_stride:       u32,
	heat_count:        u32,
	layer:             u32,
	chunks:            u32,
	slabs_per_chunk:   u32,
	stride_words:      u32,
	up_offset_words:   u32,
	down_offset_words: u32,
	slab_reciprocal:   u32,
	gate_groups:       u32,
	down_groups:       u32,
	stream_chunk:      u32,
}

#assert(size_of(Qwen4_Vk_Decode_Route_Fused_Params) == 64)

@(private)
Qwen4_Vk_Decode_Layer :: struct {
	route:          vk.Command_Resources,
	experts:        vk.Command_Resources,
	stream_experts: vk.Command_Resources,
	route_cached:   bool,
	experts_cached: bool,
	stream_cached:  bool,
	stream_promoted: int,
	cpu_miss_ns:    f64,
}

@(private)
Qwen4_Vk_Decode_Tail_Key :: struct {
	hidden:         int,
	compute_logits: bool,
	argmax:         bool,
	predicated:     bool,
}

// Qwen4_Vk_Decode_Graph schedules one decode token.
//
// With conditional rendering (`predicated`), layers are queued a few ahead of
// the one the host checks. Each layer's route and expert command buffers are
// predicated on `layer_ready[layer]`, which the previous layer's planner sets
// to 1 only when all its routed experts are resident. A miss leaves the next
// word 0, so the queued layers after it skip their dispatches; the host then
// runs the missed experts on the CPU and resubmits from the next layer. Hits
// never leave the queue empty while the host checks a layer.
//
// Without it, every layer is submitted separately and the host waits for its
// route before the next layer. In the unpredicated schedule missing routed
// experts stream to the GPU: the host stages their weights, SDMA copies them
// into VRAM while the resident experts run, and a follow-up dispatch computes
// them. With promotions enabled the copy fills a victim L1 slab so the expert
// is resident for later tokens; frozen residency falls back to transient
// scratch slabs and leaves the slab table untouched. The predicated schedule
// keeps CPU misses so its layer skip/resume path stays unchanged.
@(private)
Qwen4_Vk_Decode_Stream_Target :: struct {
	entry: u32,
	chunk: int,
}

@(private)
Qwen4_Vk_Decode_Shared_Sets :: struct {
	gate:       vulkan.DescriptorSet,
	up:         vulkan.DescriptorSet,
	bias:       vulkan.DescriptorSet,
	gate_up_q8: vulkan.DescriptorSet,
}

@(private)
Qwen4_Vk_Decode_Graph :: struct {
	moves:        Qwen4_Move_Budget,
	layers:       []Qwen4_Vk_Decode_Layer,
	groups:       []Qwen4_Vk_Hybrid_Batched_Group,
	tail:         vk.Command_Resources,
	tail_key:     Qwen4_Vk_Decode_Tail_Key,
	tail_cached:  bool,
	pending:      ^vk.Command_Resources,
	submitted:    int,
	ready:        vulkan.Semaphore,
	ready_value:  u64,
	route_event:  vulkan.Event,
	residency:    vk.Buffer,
	indirect:     vk.Buffer,
	route_readback: vk.Buffer,
	plan:         vk.Compute_Pipeline,
	plan_set:     vulkan.DescriptorSet,
	plan_ranges:  [8]vk.Buffer_Range,
	// Decode expert streaming: one extra batched chunk backed by transient
	// device-local slabs. A non-resident selection is staged into this chunk
	// while the resident experts run, then computed on the GPU.
	stream_enabled:  bool,
	stream_chunk:    int,
	stream_slots:    int,
	resident_groups: int,
	stream_scratch:  vk.Buffer,
	stream:          vk.Transfer_Stream,
	stream_sets:     Qwen4_Vk_Hybrid_Batched_Sets,
	stream_targets:  []Qwen4_Vk_Decode_Stream_Target,
	stream_entries:  []Qwen4_Vk_Hybrid_Batched_Entry,
	stream_chunks:   []int,
	token_protected: []int,
	token_protected_count: int,
	stream_used:     bool,
	// When the GPU dense trunk is active and Hadamard rotation is off, the
	// decode graph binds batched routed-expert and shared-expert gate/up sets
	// straight to `trunk_buffers.ffn_mixed`, skipping the route-tail
	// `ffn_mixed -> buffers.input` copy.
	direct_ffn_mixed: bool,
	descriptors:      vk.Descriptor_Arena,
	batched_sets:     []Qwen4_Vk_Hybrid_Batched_Sets,
	shared_sets:      []Qwen4_Vk_Decode_Shared_Sets,
	// Fused route+plan (moe_route_fused): route dispatch also writes the
	// residency plan, replacing the separate moe_plan dispatch in decode.
	route_fused: vk.Compute_Pipeline,
	route_fused_set: vulkan.DescriptorSet,
	route_fused_ranges: [14]vk.Buffer_Range, // the coded plan uses all
	// Conditional-rendering predicates: word `layer` gates that layer, word
	// `len(layers)` gates the tail. Host-visible so the host resets and reads it.
	layer_ready:  vk.Buffer,
	predicated:   bool,
	// Opt in to the predicated schedule: set by tests before the first
	// decode, or from the environment.
	predicated_opt_in: bool,
	// Bound trunk cache handles that cached route command buffers reference.
	bind_rec:        vulkan.Buffer,
	bind_conv:       vulkan.Buffer,
	bind_ple_conv:   vulkan.Buffer,
	bind_ple_weight: vulkan.Buffer,
	// Resubmissions after a miss in the last token (diagnostics and tests).
	resumes:      int,
}

// Setting this variable to any value opts in to the predicated decode
// schedule. It is off by default: on the RX 580 with GSQ-RCO (98.5% resident,
// about seven miss resumes per token) each resume skipped the rest of the
// token and cost about 1.2 ms, so decode fell from 37.7 to 28.7 tok/s.
@(private)
QWEN4_DECODE_PREDICATED_ENV :: "TERNSHIFT_QWEN4_DECODE_PREDICATED"

// QWEN4_VK_DECODE_SPIN_NS bounds the poll on each per-layer route wait; a layer's route takes 0.3-0.8 ms on the RX 580.
@(private)
QWEN4_VK_DECODE_SPIN_NS :: u64(2_000_000)

// qwen4_vk_decode_spin_ns is the per-layer route-wait poll. It is off when
// `TERNSHIFT_QWEN4_DECODE_SPIN=0`.
@(private)
qwen4_vk_decode_spin_ns :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> u64 {
	if executor.decode_spin_disabled {
		return 0
	}
	return QWEN4_VK_DECODE_SPIN_NS
}

@(private)
qwen4_vk_decode_graph_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	if executor.fitq_vk != nil {
		return executor.ctx.caps.timeline_semaphore && qwen4_router_on_gpu(executor.router_mode)
	}
	// An active LoRA adapter needs per-projection delta dispatches, which the
	// fused decode graph does not record; the legacy Vulkan decode path runs
	// every projection through the shared LoRA hook instead.
	if qwen4_vk_lora_trunk_active(&executor.lora) {
		return false
	}
	if !executor.ctx.caps.timeline_semaphore || !qwen4_router_on_gpu(executor.router_mode) ||
	   !executor.batched_experts || executor.residency_phase != .Decode {
		return false
	}
	for &layer in executor.layers {
		if layer.routed_batch == .None || !layer.shared_gpu {
			return false
		}
	}
	return true
}

@(private)
qwen4_vk_decode_graph_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	vk.mem_use(.Compute)
	graph := &executor.decode_graph
	if graph.ready != 0 {
		return .None
	}
	defer if err != .None {
		qwen4_vk_decode_graph_destroy(executor, loc)
	}
	cfg := &executor.weights.cfg
	predicated_env := os.get_env(QWEN4_DECODE_PREDICATED_ENV, context.temp_allocator) != ""
	layers, layers_err := make([]Qwen4_Vk_Decode_Layer, len(executor.layers), executor.allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	graph.layers = layers
	stream_capable := executor.stream_decode_misses && !predicated_env && executor.batched_experts && executor.ctx.caps.timeline_semaphore &&
		len(executor.slab_pool) > 0 && cfg.expert_used_count > 0 &&
		cfg.expert_used_count <= vk.TRANSFER_STREAM_MAX_SLOTS
	group_count := len(executor.slab_pool)
	if stream_capable {
		group_count += 1
	}
	graph.resident_groups = len(executor.slab_pool)
	if executor.fitq_vk != nil {
		group_count = vk.FITQ_MOE_PLAN_CLASSES // one for each matrix code
	}
	groups, groups_err := make([]Qwen4_Vk_Hybrid_Batched_Group, group_count, executor.allocator, loc)
	if groups_err != nil {
		return .Out_Of_Memory
	}
	graph.groups = groups
	for &group, chunk in groups {
		group = {chunk = chunk, first = chunk*cfg.expert_used_count, count = cfg.expert_used_count}
	}
	semaphore, semaphore_err := vk.create_timeline_semaphore(&executor.ctx)
	if semaphore_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, semaphore_err)
	}
	graph.ready = semaphore
	event_info := vulkan.EventCreateInfo{sType = .EVENT_CREATE_INFO}
	if result := vulkan.CreateEvent(executor.ctx.device, &event_info, nil, &graph.route_event); result != .SUCCESS {
		return qwen4_vk_hybrid_vk_failure(executor, result == .ERROR_DEVICE_LOST ? .Device_Lost : .Submit_Failed)
	}
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.residency, u64(len(layers)*cfg.expert_count)*size_of(i32), .Host_Visible,
	) or_return
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.route_readback, u64(len(layers)*(2+3*cfg.expert_used_count))*size_of(u32), .Readback,
	) or_return
	indirect, indirect_err := vk.create_buffer(
		&executor.ctx, u64(len(groups))*QWEN4_VK_DECODE_INDIRECT_STRIDE, .Device_Local, {.STORAGE_BUFFER, .INDIRECT_BUFFER},
	)
	if indirect_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, indirect_err)
	}
	graph.indirect = indirect
	executor.vram_accounted_bytes += indirect.size
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.layer_ready, u64(len(layers)+1)*size_of(u32), .Host_Visible,
		{.STORAGE_BUFFER, .CONDITIONAL_RENDERING_EXT},
	) or_return
	graph.predicated_opt_in ||= predicated_env
	direct_ffn_mixed := executor.trunk_enabled && !executor.hadamard_enabled &&
		(executor.batched_experts || executor.fitq_vk != nil) && executor.trunk_buffers.ffn_mixed.handle != 0
	if direct_ffn_mixed {
		max_sets := u32(len(executor.slab_pool))*2 + u32(len(executor.layers))*4 + 2
		arena, arena_err := vk.descriptor_arena_create(&executor.ctx, max_sets, max_sets*4)
		if arena_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, arena_err)
		}
		graph.descriptors = arena
		if len(executor.slab_pool) > 0 {
			batched_sets, sets_err := make([]Qwen4_Vk_Hybrid_Batched_Sets, len(executor.slab_pool), executor.allocator, loc)
			if sets_err != nil {
				return .Out_Of_Memory
			}
			graph.batched_sets = batched_sets
			qwen4_vk_hybrid_bind_batched_sets(
				executor, &graph.descriptors, graph.batched_sets,
				&executor.trunk_buffers.ffn_mixed, &executor.buffers.expert_outputs,
			) or_return
		}
		shared_sets, shared_err := make([]Qwen4_Vk_Decode_Shared_Sets, len(executor.layers), executor.allocator, loc)
		if shared_err != nil {
			return .Out_Of_Memory
		}
		graph.shared_sets = shared_sets
		for &layer, index in executor.layers {
			if !layer.shared_gpu {
				continue
			}
			bias_ranges := [3]vk.Buffer_Range{
				{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)]},
				{buffer = &executor.trunk_buffers.ffn_mixed},
				{buffer = &executor.buffers.shared_gate},
			}
			shared_sets[index].bias = qwen4_vk_hybrid_bind_ranges(
				executor, &graph.descriptors, &executor.pipelines.gemv[int(Qwen4_Vk_Hybrid_Gemv.F32)], bias_ranges[:],
			) or_return
			if executor.fitq_vk != nil {
				continue // qwen4_vk_fitq_record_experts binds the FITQ matrices.
			}
			gate_ranges := [3]vk.Buffer_Range{
				{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)]},
				{buffer = &executor.trunk_buffers.ffn_mixed},
				{buffer = &executor.buffers.expert_gate},
			}
			shared_sets[index].gate = qwen4_vk_hybrid_bind_ranges(
				executor, &graph.descriptors, &executor.pipelines.gemv[int(layer.gate_kernel)], gate_ranges[:],
			) or_return
			up_ranges := [3]vk.Buffer_Range{
				{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)]},
				{buffer = &executor.trunk_buffers.ffn_mixed},
				{buffer = &executor.buffers.expert_up},
			}
			shared_sets[index].up = qwen4_vk_hybrid_bind_ranges(
				executor, &graph.descriptors, &executor.pipelines.gemv[int(layer.up_kernel)], up_ranges[:],
			) or_return
			if layer.shared_fused_q8 {
				fused_ranges := [4]vk.Buffer_Range{
					{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)]},
					{buffer = &executor.trunk_buffers.ffn_mixed},
					{buffer = &executor.buffers.expert_swiglu},
					{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)]},
				}
				shared_sets[index].gate_up_q8 = qwen4_vk_hybrid_bind_ranges(
					executor, &graph.descriptors, &executor.pipelines.shared_gate_up_q8, fused_ranges[:],
				) or_return
			}
		}
		graph.direct_ffn_mixed = true
	}
	if stream_capable {
		graph.stream_slots = cfg.expert_used_count
		graph.stream_chunk = len(executor.slab_pool)
		qwen4_vk_hybrid_create_buffer(
			executor, &graph.stream_scratch,
			u64(graph.stream_slots)*executor.slab_stride, .Device_Local,
			{.STORAGE_BUFFER, .TRANSFER_DST},
		) or_return
		if stream_err := vk.transfer_stream_init(
			&executor.ctx, &graph.stream, executor.slab_stride, graph.stream_slots,
		); stream_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, stream_err)
		}
		routed_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
		stream_arena := &executor.descriptors
		if graph.direct_ffn_mixed {
			routed_in = &executor.trunk_buffers.ffn_mixed
			stream_arena = &graph.descriptors
		}
		gate_up_ranges := [4]vk.Buffer_Range{
			{buffer = &graph.stream_scratch},
			{buffer = routed_in},
			{buffer = &executor.buffers.batched_swiglu},
			{buffer = &executor.buffers.batched_table},
		}
		graph.stream_sets.gate_up = qwen4_vk_hybrid_bind_ranges(
			executor, stream_arena, &executor.pipelines.moe_gate_up, gate_up_ranges[:],
		) or_return
		down_ranges := [4]vk.Buffer_Range{
			{buffer = &graph.stream_scratch},
			{buffer = &executor.buffers.batched_swiglu},
			{buffer = &executor.buffers.expert_outputs},
			{buffer = &executor.buffers.batched_table},
		}
		graph.stream_sets.down = qwen4_vk_hybrid_bind_ranges(
			executor, stream_arena, &executor.pipelines.moe_down, down_ranges[:],
		) or_return
		graph.stream_enabled = true
	}
	if graph.stream_enabled {
		targets, targets_err := make([]Qwen4_Vk_Decode_Stream_Target, cfg.expert_used_count, executor.allocator, loc)
		if targets_err != nil {
			return .Out_Of_Memory
		}
		graph.stream_targets = targets
		entries, entries_err := make([]Qwen4_Vk_Hybrid_Batched_Entry, cfg.expert_used_count, executor.allocator, loc)
		if entries_err != nil {
			return .Out_Of_Memory
		}
		graph.stream_entries = entries
		chunks, chunks_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
		if chunks_err != nil {
			return .Out_Of_Memory
		}
		graph.stream_chunks = chunks
		protected, protected_err := make([]int, len(executor.layers)*cfg.expert_used_count, executor.allocator, loc)
		if protected_err != nil {
			return .Out_Of_Memory
		}
		graph.token_protected = protected
	}
	qwen4_vk_hybrid_create_pipeline(
		executor, &graph.plan, "moe_plan.spv", 8, u32(size_of(Qwen4_Vk_Decode_Plan_Params)),
		push_descriptors = true,
	) or_return
	graph.plan_ranges = {
		{buffer = &executor.buffers.selected_ids},
		{buffer = &executor.buffers.selected_weights},
		{buffer = &graph.residency},
		{buffer = &executor.buffers.batched_table},
		{buffer = &graph.indirect},
		{buffer = &executor.buffers.gpu_weights},
		{buffer = &graph.route_readback},
		{buffer = &graph.layer_ready},
	}
	if graph.plan.push_descriptors {
		qwen4_vk_decode_graph_init_route_fused(executor) or_return
		return .None
	}
	plan_err := qwen4_vk_hybrid_make_static_set(executor, &graph.plan, &graph.plan_set, graph.plan_ranges[:])
	if plan_err != .None {
		return plan_err
	}
	return qwen4_vk_decode_graph_init_route_fused(executor)
}

@(private)
QWEN4_VK_DECODE_ROUTE_FUSED_MAX_TOP_K :: 64

@(private)
qwen4_vk_decode_graph_route_fused_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	if !qwen4_router_on_gpu(executor.router_mode) || executor.pipelines.route.pipeline == 0 {
		return false
	}
	if executor.weights == nil {
		return false
	}
	top_k := executor.weights.cfg.expert_used_count
	return top_k > 0 && top_k <= QWEN4_VK_DECODE_ROUTE_FUSED_MAX_TOP_K
}

@(private)
qwen4_vk_decode_graph_init_route_fused :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	if !qwen4_vk_decode_graph_route_fused_supported(executor) {
		return .None
	}
	qwen4_vk_hybrid_create_pipeline(
		executor, &graph.route_fused,
		"moe_route_fused_coded.spv" if executor.fitq_vk != nil else "moe_route_fused.spv", 14 if executor.fitq_vk != nil else 12,
		u32(size_of(Qwen4_Vk_Decode_Route_Fused_Params)),
	) or_return
	graph.route_fused_ranges = {
		{buffer = &executor.buffers.router_logits},
		{buffer = &executor.buffers.selected_ids},
		{buffer = &executor.buffers.selected_weights},
		{buffer = &executor.buffers.gpu_weights},
		{buffer = &executor.buffers.shared_gate},
		{buffer = &executor.buffers.gpu_weights},
		{buffer = &graph.residency},
		{buffer = &executor.buffers.batched_table},
		{buffer = &graph.indirect},
		{buffer = &executor.buffers.gpu_weights},
		{buffer = &graph.route_readback},
		{buffer = &graph.layer_ready},
		{buffer = &executor.buffers.router_logits}, // the bias of sigmoid gating, not used
		{},
	}
	if fitq := executor.fitq_vk; fitq != nil {
		graph.route_fused_ranges[7] = {buffer = &fitq.pool.moe_plan}
		graph.route_fused_ranges[13] = {buffer = &fitq.pool.moe_codes}
	}
	if graph.route_fused.push_descriptors {
		return .None
	}
	return qwen4_vk_hybrid_make_static_set(executor, &graph.route_fused, &graph.route_fused_set, graph.route_fused_ranges[:graph.route_fused.bindings])
}

@(private)
qwen4_vk_decode_graph_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	graph := &executor.decode_graph
	if graph.stream.transfer_timeline != 0 {
		_ = vk.transfer_stream_destroy(&executor.ctx, &graph.stream)
	}
	for &layer in graph.layers {
		layer.experts.in_flight = false
		layer.stream_experts.in_flight = false
		vk.destroy_command_resources(&executor.ctx, &layer.experts)
		vk.destroy_command_resources(&executor.ctx, &layer.stream_experts)
		vk.destroy_command_resources(&executor.ctx, &layer.route)
	}
	graph.tail.in_flight = false
	vk.destroy_command_resources(&executor.ctx, &graph.tail)
	if graph.route_event != 0 {
		vulkan.DestroyEvent(executor.ctx.device, graph.route_event, nil)
	}
	if graph.ready != 0 {
		vulkan.DestroySemaphore(executor.ctx.device, graph.ready, nil)
	}
	vk.destroy_compute_pipeline(&executor.ctx, &graph.plan)
	vk.destroy_compute_pipeline(&executor.ctx, &graph.route_fused)
	vk.destroy_buffer(&executor.ctx, &graph.residency)
	vk.destroy_buffer(&executor.ctx, &graph.indirect)
	vk.destroy_buffer(&executor.ctx, &graph.route_readback)
	vk.destroy_buffer(&executor.ctx, &graph.layer_ready)
	vk.destroy_buffer(&executor.ctx, &graph.stream_scratch)
	vk.descriptor_arena_destroy(&executor.ctx, &graph.descriptors)
	delete(graph.batched_sets, executor.allocator, loc)
	delete(graph.shared_sets, executor.allocator, loc)
	delete(graph.stream_targets, executor.allocator, loc)
	delete(graph.stream_entries, executor.allocator, loc)
	delete(graph.stream_chunks, executor.allocator, loc)
	delete(graph.token_protected, executor.allocator, loc)
	delete(graph.layers, executor.allocator, loc)
	delete(graph.groups, executor.allocator, loc)
	graph^ = {}
}

@(private)
qwen4_vk_decode_graph_wait :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	if graph.pending == nil {
		return .None
	}
	was_tail := graph.pending == &graph.tail
	if err := vk.cmd_wait_reuse(&executor.ctx, graph.pending); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	for &layer in graph.layers[:graph.submitted] {
		vk.cmd_mark_retired(&executor.ctx, &layer.route)
		if layer.experts.in_flight {
			vk.cmd_mark_retired(&executor.ctx, &layer.experts)
		}
		if layer.stream_experts.in_flight {
			if !was_tail {
				if wait_err := vk.cmd_wait_reuse(&executor.ctx, &layer.stream_experts); wait_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, wait_err)
				}
			} else {
				vk.cmd_mark_retired(&executor.ctx, &layer.stream_experts)
			}
		}
	}
	graph.pending = nil
	graph.submitted = 0
	return .None
}

// Full memory barrier before a layer's route or tail command so every bind
// buffer and trunk scratch buffer written by the previous layer or host is
// visible to compute. Matches verify_graph.
@(private)
qwen4_vk_decode_graph_head_barrier :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command,
) {
	qwen4_vk_hybrid_barrier_all(command)
}

@(private)
qwen4_vk_decode_graph_plan :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	cfg := &executor.weights.cfg
	width, ff := cfg.embedding_length, cfg.expert_ff_len
	gate_kernel, supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_gate_exps.dtype)
	down_kernel, down_supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_down_exps.dtype)
	if !supported || !down_supported {
		return .Unsupported_Weights
	}
	limits := executor.ctx.caps.max_compute_workgroup_count
	_, gate, gate_ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, ff, width, 0, limits, executor.gemv_lanes_moe[gate_kernel]-1, executor.ctx.caps.subgroup_size)
	_, down, down_ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, ff, 0, limits, executor.gemv_lanes_moe[down_kernel]-1, executor.ctx.caps.subgroup_size)
	if !gate_ok || !down_ok || u32(cfg.expert_used_count) > limits[1] {
		return .Unsupported_Weights
	}
	slabs_per_chunk := u32(qwen4_vk_hybrid_slabs_per_chunk(executor))
	stream_chunk := max(u32)
	if graph.stream_enabled && !graph.predicated {
		stream_chunk = u32(graph.stream_chunk)
	}
	layout := qwen4_layer_slab(executor, layer)
	params := Qwen4_Vk_Decode_Plan_Params {
		layer = u32(layer),
		experts = u32(cfg.expert_count),
		top_k = u32(cfg.expert_used_count),
		chunks = u32(len(graph.groups)),
		slabs_per_chunk = slabs_per_chunk,
		stride = u32(layout.slab_stride / 16),
		up_offset = u32(layout.up_offset / 16),
		down_offset = u32(layout.down_offset / 16),
		gate_groups = gate.groups[0],
		down_groups = down.groups[0],
		slab_reciprocal = qwen4_vk_plan_reciprocal(slabs_per_chunk),
		stream_chunk = stream_chunk,
	}
	if command.conditional_depth == 0 {
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.selected_ids, &executor.buffers.selected_weights, &graph.residency, &graph.layer_ready})
	}
	vk.cmd_bind_pipeline(command, &graph.plan)
	if graph.plan.push_descriptors {
		if err := vk.cmd_push_descriptor_ranges(command, &graph.plan, graph.plan_ranges[:]); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	} else {
		qwen4_vk_hybrid_bind_set(command, &graph.plan, graph.plan_set)
	}
	vk.cmd_push_constants(command, &graph.plan, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, 1)
	if command.conditional_depth == 0 {
		vk.cmd_barrier_host_read(command)
	}
	return .None
}

@(private)
qwen4_vk_decode_graph_route_params :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> (params: Qwen4_Vk_Decode_Route_Fused_Params, err: Qwen4_Vk_Hybrid_Error) {
	if executor.fitq_vk != nil {
		return qwen4_vk_fitq_route_params(executor, layer), .None
	}
	graph := &executor.decode_graph
	cfg := &executor.weights.cfg
	width, ff := cfg.embedding_length, cfg.expert_ff_len
	gate_kernel, supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_gate_exps.dtype)
	down_kernel, down_supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_down_exps.dtype)
	if !supported || !down_supported {
		return {}, .Unsupported_Weights
	}
	limits := executor.ctx.caps.max_compute_workgroup_count
	_, gate, gate_ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, ff, width, 0, limits, executor.gemv_lanes_moe[gate_kernel]-1, executor.ctx.caps.subgroup_size)
	_, down, down_ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, ff, 0, limits, executor.gemv_lanes_moe[down_kernel]-1, executor.ctx.caps.subgroup_size)
	if !gate_ok || !down_ok || u32(cfg.expert_used_count) > limits[1] {
		return {}, .Unsupported_Weights
	}
	slabs_per_chunk := u32(qwen4_vk_hybrid_slabs_per_chunk(executor))
	stream_chunk := max(u32)
	if graph.stream_enabled && !graph.predicated {
		stream_chunk = u32(graph.stream_chunk)
	}
	layout := qwen4_layer_slab(executor, layer)
	return {
		experts           = u32(cfg.expert_count),
		top_k             = u32(cfg.expert_used_count),
		floor_bits        = transmute(u32)f32(cpu.QWEN4_MOE_RENORM_FLOOR),
		layer             = u32(layer),
		chunks            = u32(len(graph.groups)),
		slabs_per_chunk   = slabs_per_chunk,
		stride_words      = u32(layout.slab_stride / 16),
		up_offset_words   = u32(layout.up_offset / 16),
		down_offset_words = u32(layout.down_offset / 16),
		slab_reciprocal   = qwen4_vk_plan_reciprocal(slabs_per_chunk),
		gate_groups       = gate.groups[0],
		down_groups       = down.groups[0],
		stream_chunk      = stream_chunk,
	}, .None
}

@(private)
qwen4_vk_decode_graph_dispatch_route_fused :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	if graph.route_fused.pipeline == 0 {
		return .Unsupported_Weights
	}
	params := qwen4_vk_decode_graph_route_params(executor, layer) or_return
	vk.cmd_bind_pipeline(command, &graph.route_fused)
	if graph.route_fused.push_descriptors {
		if err := vk.cmd_push_descriptor_ranges(command, &graph.route_fused, graph.route_fused_ranges[:graph.route_fused.bindings]); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	} else {
		qwen4_vk_hybrid_bind_set(command, &graph.route_fused, graph.route_fused_set)
	}
	vk.cmd_push_constants(command, &graph.route_fused, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, 1)
	if command.conditional_depth == 0 {
		vk.cmd_barrier_host_read(command)
	}
	return .None
}

@(private)
qwen4_vk_decode_graph_record_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	slots := &executor.decode_graph.layers[layer]
	block := &executor.weights.blocks[layer]
	cacheable := block.kind == .Recurrent
	if cacheable && slots.route_cached {
		return .None
	}
	tracy.zone("qwen4.record_route", u64(layer))
	slots.route_cached = false
	slots.route.layer = layer
	slots.route.phase = .Route
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.route)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	qwen4_vk_decode_graph_head_barrier(executor, &command)
	cfg := &executor.weights.cfg
	has_ple := block.has_ple
	if layer == 0 {
		vk.cmd_trace_layer(&command, nil)
		qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
		qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.expand_set, 2)
		qwen4_vk_decode_graph_end_predicate(executor, &command)
		qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.trunk_buffers.res_hc})
	} else {
		vk.cmd_trace_layer(&command, layer-1)
		qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
		qwen4_vk_hybrid_dispatch_combine(executor, &command, cfg.embedding_length, cfg.expert_used_count, false, device_route = true) or_return
		qwen4_vk_decode_graph_end_predicate(executor, &command)
		qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.output, &executor.trunk_buffers.proj})
		if has_ple {
			qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
			qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.layers[layer-1].hc_ffn.post, 1)
			qwen4_vk_decode_graph_end_predicate(executor, &command)
			qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.trunk_buffers.res_hc, &executor.trunk_buffers.proj})
		}
	}
	fused := executor.decode_graph.route_fused.pipeline != 0
	copy_expert_input := !executor.decode_graph.direct_ffn_mixed
	qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
	qwen4_vk_hybrid_record_dense_block(executor, &command, layer, pos, layer != 0 && !has_ple, copy_expert_input = copy_expert_input, fused_route = fused) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	if !fused {
		graph := &executor.decode_graph
		qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.selected_ids, &executor.buffers.selected_weights, &graph.residency, &graph.layer_ready})
		qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
		qwen4_vk_decode_graph_plan(executor, &command, layer) or_return
		qwen4_vk_decode_graph_end_predicate(executor, &command)
	}
	// An event is no memory dependency: the host needs the barrier to read the readback.
	signals_host := executor.decode_graph.route_event != 0 && !executor.decode_graph.predicated
	if executor.decode_graph.predicated || signals_host {
		vk.cmd_barrier_host_read(&command)
	}
	if signals_host {
		vulkan.CmdSetEvent(command.buffer, executor.decode_graph.route_event, {.BOTTOM_OF_PIPE})
	}
	qwen4_vk_decode_graph_end(executor, &command, &slots.route) or_return
	slots.route_cached = cacheable
	return .None
}

@(private)
qwen4_vk_decode_graph_record_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Error {
	slots := &executor.decode_graph.layers[layer]
	if slots.experts_cached {
		return .None
	}
	tracy.zone("qwen4.record_experts", u64(layer))
	slots.experts_cached = false
	slots.experts.layer = layer
	slots.experts.phase = .Experts
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.experts)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	// Full barrier orders prior reads/writes on indirect args, expert table,
	// expert input, and all expert scratch/output buffers (WAR + WAW) before
	// this buffer's indirect dispatches, including when `direct_ffn_mixed` is on.
	vk.cmd_barrier_compute_to_indirect(&command)
	// The route buffer's barrier already made `layer_ready[layer]` visible.
	if executor.decode_graph.predicated {
		vk.cmd_begin_conditional(&command, &executor.decode_graph.layer_ready, u64(layer)*size_of(u32))
	}
	qwen4_vk_hybrid_record_gpu_experts_batched(executor, &command, layer, indirect = true) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	qwen4_vk_decode_graph_end(executor, &command, &slots.experts) or_return
	slots.experts_cached = true
	return .None
}

@(private)
qwen4_vk_decode_graph_record_tail :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, hidden: int, compute_logits, argmax: bool,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	key := Qwen4_Vk_Decode_Tail_Key{hidden, compute_logits, argmax, graph.predicated}
	if graph.tail_cached && graph.tail_key == key {
		return .None
	}
	tracy.zone("qwen4.record_tail")
	graph.tail_cached = false
	slot := &graph.tail
	command, err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	qwen4_vk_decode_graph_head_barrier(executor, &command)
	cfg := &executor.weights.cfg
	vk.cmd_trace_layer(&command, len(executor.layers)-1)
	qwen4_vk_decode_graph_begin_predicate(executor, &command, len(executor.decode_graph.layers))
	qwen4_vk_hybrid_dispatch_combine(executor, &command, cfg.embedding_length, cfg.expert_used_count, false, device_route = true) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.output, &executor.trunk_buffers.proj})
	qwen4_vk_decode_graph_begin_predicate(executor, &command, len(executor.decode_graph.layers))
	qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.layers[len(executor.layers)-1].hc_ffn.post, 1)
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.trunk_buffers.res_hc})
	qwen4_vk_decode_graph_begin_predicate(executor, &command, len(executor.decode_graph.layers))
	qwen4_vk_hybrid_record_decode_tail(executor, &command, hidden, compute_logits, argmax) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	vk.cmd_barrier_host_read(&command)
	qwen4_vk_decode_graph_end(executor, &command, slot) or_return
	graph.tail_key = key
	graph.tail_cached = true
	return .None
}

// qwen4_vk_decode_graph_begin_predicate gates the rest of the buffer on
// `layer_ready[index]`. Skipped buffers still run their transfers; those only
// re-copy unchanged data or are rewritten when the layer is resubmitted.
@(private)
qwen4_vk_decode_graph_begin_predicate :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, index: int) {
	graph := &executor.decode_graph
	if !graph.predicated {
		return
	}
	vk.cmd_barrier_to_conditional(command)
	vk.cmd_begin_conditional(command, &graph.layer_ready, u64(index)*size_of(u32))
}

@(private)
qwen4_vk_decode_graph_end_predicate :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command) {
	if executor.decode_graph.predicated {
		vk.cmd_end_conditional(command)
	}
}

@(private)
qwen4_vk_decode_graph_end :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, slot: ^vk.Command_Resources,
) -> Qwen4_Vk_Hybrid_Error {
	if err := vk.cmd_end_reuse(&executor.ctx, command, slot); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

@(private)
qwen4_vk_decode_graph_readback :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> []u32 {
	graph := &executor.decode_graph
	stride := 2+3*executor.weights.cfg.expert_used_count
	words := slice.from_ptr((^u32)(graph.route_readback.mapped), len(graph.layers)*stride)
	return words[layer*stride:][:stride]
}

@(private)
qwen4_vk_decode_graph_wait_route :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("gpu.wait", u64(layer))
	ctx := &executor.ctx
	graph := &executor.decode_graph
	readback := qwen4_vk_decode_graph_readback(executor, layer)
	timeout_ns := vk.submit_policy(ctx.low_priority).watchdog_ns
	start := time.tick_now()
	event_set := false
	for {
		if !event_set {
			result := vulkan.GetEventStatus(ctx.device, graph.route_event)
			if result == .EVENT_SET {
				event_set = true
			} else if result != .EVENT_RESET {
				return qwen4_vk_hybrid_vk_failure(executor, result == .ERROR_DEVICE_LOST ? .Device_Lost : .Submit_Failed)
			}
		}
		if event_set && intrinsics.atomic_load_explicit(&readback[1], .Acquire) != 0 {
			return .None
		}
		elapsed := u64(time.tick_since(start))
		if elapsed >= timeout_ns {
			return qwen4_vk_hybrid_vk_failure(executor, .Submit_Failed)
		}
		if elapsed < 200_000 {
			intrinsics.cpu_relax()
		} else {
			time.sleep(10 * time.Microsecond)
		}
	}
}

@(private)
qwen4_vk_decode_graph_record_stream_experts :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	graph := &executor.decode_graph
	slots := &graph.layers[layer]
	if slots.stream_cached {
		return .None
	}
	slots.stream_cached = false
	slots.stream_experts.layer = layer
	slots.stream_experts.phase = .Experts
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.stream_experts)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	cfg := &executor.weights.cfg
	top_k := cfg.expert_used_count
	block := &executor.weights.blocks[layer]
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !down_ok || top_k <= 0 || graph.stream_chunk < 0 {
		return .Unsupported_Weights
	}
	format := executor.layers[layer].routed_batch
	gate_pipeline := &executor.pipelines.moe_gate_up
	switch format {
	case .IQ:
		gate_pipeline = &executor.pipelines.moe_iq_gate_up[gate_kernel]
	case .Q4_K:
		gate_pipeline = &executor.pipelines.moe_gate_up_q4
	case .IQ4_XS, .None:
	}
	down_pipeline := &executor.pipelines.moe_down
	if format == .IQ {
		down_pipeline = &executor.pipelines.moe_iq_down[down_kernel]
	}
	routed_src := &executor.trunk_buffers.ffn_mixed if graph.direct_ffn_mixed else &executor.buffers.input
	moe_in := &executor.buffers.moe_input if executor.hadamard_enabled else nil
	head_bufs := [7]^vk.Buffer{
		&graph.indirect,
		&executor.buffers.batched_table,
		&graph.stream_scratch,
		routed_src,
		moe_in,
		&executor.buffers.batched_swiglu,
		&executor.buffers.expert_outputs,
	}
	vk.cmd_barrier_buffers(
		&command, head_bufs[:],
		{.TRANSFER_WRITE, .SHADER_READ, .SHADER_WRITE},
		{.INDIRECT_COMMAND_READ, .SHADER_READ, .SHADER_WRITE},
		{.COMPUTE_SHADER, .TRANSFER},
		{.DRAW_INDIRECT, .COMPUTE_SHADER},
	)
	if executor.hadamard_enabled {
		if qwen4_hadamard_layer_gate_up(&cfg.hadamard, layer) {
			qwen4_vk_hybrid_dispatch_hadamard(
				executor, &command, &executor.buffers.input, &executor.buffers.moe_input,
				0, 0, 1, cfg.embedding_length, executor.hadamard_input_set,
			) or_return
		} else {
			qwen4_vk_hybrid_cmd_copy_begin(&command)
			vk.copy_scope("copy.moe_input")
			qwen4_vk_hybrid_cmd_copy_raw(&command, &executor.buffers.input, 0, &executor.buffers.moe_input, 0, u64(cfg.embedding_length)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(&command, false)
		}
		qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.moe_input})
	}
	table_base := u32(graph.stream_chunk*top_k)
	gate_params := Qwen4_Vk_Hybrid_Batched_Gate_Up_Params{
		n          = u32(cfg.expert_ff_len),
		k          = u32(cfg.embedding_length),
		table_base = table_base,
		out_stride = u32(executor.slot_stride),
		format     = format == .Q4_K ? 1 : 0,
	}
	qwen4_vk_hybrid_dispatch_batched(
		executor, &command, gate_pipeline, graph.stream_sets.gate_up,
		gate_kernel, cfg.expert_ff_len, cfg.embedding_length, top_k, 2, 1,
		&gate_params, u32(size_of(gate_params)), &gate_params.lanes_per_row_log2,
		&graph.indirect, u64(graph.stream_chunk)*QWEN4_VK_DECODE_INDIRECT_STRIDE,
	) or_return
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.batched_swiglu})
	if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, &command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
			0, 0, top_k, cfg.expert_ff_len, executor.hadamard_batched_swiglu_set,
		) or_return
		qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.batched_swiglu})
	}
	down_params := Qwen4_Vk_Hybrid_Batched_Down_Params{
		n          = u32(cfg.embedding_length),
		k          = u32(cfg.expert_ff_len),
		table_base = table_base,
		act_stride = u32(executor.slot_stride),
		out_stride = u32(cfg.embedding_length),
	}
	qwen4_vk_hybrid_dispatch_batched(
		executor, &command, down_pipeline, graph.stream_sets.down,
		down_kernel, cfg.embedding_length, cfg.expert_ff_len, top_k, 1, top_k,
		&down_params, u32(size_of(down_params)), &down_params.lanes_per_row_log2,
		&graph.indirect,
		u64(graph.stream_chunk)*QWEN4_VK_DECODE_INDIRECT_STRIDE+size_of(vulkan.DispatchIndirectCommand),
	) or_return
	qwen4_vk_decode_graph_end(executor, &command, &slots.stream_experts) or_return
	slots.stream_cached = true
	return .None
}

@(private)
qwen4_vk_decode_graph_protect_slab :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) {
	graph := &executor.decode_graph
	if slab < 0 || len(graph.token_protected) == 0 {
		return
	}
	for index in 0 ..< graph.token_protected_count {
		if graph.token_protected[index] == slab {
			return
		}
	}
	if graph.token_protected_count < len(graph.token_protected) {
		graph.token_protected[graph.token_protected_count] = slab
		graph.token_protected_count += 1
	}
}

@(private)
qwen4_vk_decode_graph_stream_place_slab :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, expert: int, selected: []u32,
) -> (slab: int, ok: bool) {
	graph := &executor.decode_graph
	manager := &executor.residency
	if manager.total_slabs <= 0 || len(manager.slabs) == 0 {
		return -1, false
	}
	step := executor.decode_tokens
	expert_index := layer*manager.expert_count+expert
	if manager.slab_for_expert[expert_index] != -1 {
		return -1, false
	}
	stat := &manager.access[expert_index]
	incoming_hits := residency_decode_hits(stat^, step)+1
	if incoming_hits < manager.promote_min_hits ||
	   (stat.demoted && step-min(step, stat.demote_step) < manager.promote_cooldown_steps) {
		return -1, false
	}
	slab = residency_decode_free_slab_expert(manager, layer, expert)
	if slab < 0 {
		floor := residency_decode_floor(manager)
		victim := -1
		victim_value := max(f64)
		victim_step := max(u64)
		transient := -1
		transient_hits := max(u32)
		first, limit := residency_slab_range(manager, layer, expert)
		for index in first ..< limit {
			slab_data := manager.slabs[index]
			if !slab_data.occupant {
				continue
			}
			if residency_slab_upload_pending(manager, slab_data) {
				continue
			}
			protected := false
			for protected_slab in graph.token_protected[:graph.token_protected_count] {
				if protected_slab == index {
					protected = true
					break
				}
			}
			if protected {
				continue
			}
			victim_layer := int(slab_data.layer)
			victim_expert := int(slab_data.expert)
			if victim_layer == layer && slice.contains(selected, u32(victim_expert)) {
				continue
			}
			if slab_data.prefill_hits > 0 {
				if transient < 0 || slab_data.prefill_hits < transient_hits {
					transient = index
					transient_hits = slab_data.prefill_hits
				}
				continue
			}
			if victim_layer != layer && manager.decode_layers[victim_layer].protected_slabs <= floor {
				continue
			}
			stat_index := victim_layer*manager.expert_count+victim_expert
			if manager.slab_for_expert[stat_index] < 0 {
				continue
			}
			stat := manager.access[stat_index]
			value := residency_decode_benefit(manager, victim_layer, f64(residency_decode_hits(stat, step))) /
				residency_rank_bytes(manager, victim_layer, victim_expert)
			if value < victim_value || (value == victim_value && stat.last_step < victim_step) {
				victim = index
				victim_value = value
				victim_step = stat.last_step
			}
		}
		if transient >= 0 {
			victim = transient
		} else if victim >= 0 && executor.promote_hysteresis_margin > 0 {
			rank_bytes := residency_rank_bytes(manager, layer, expert)
			candidate_value := residency_decode_benefit(manager, layer, f64(incoming_hits)) / rank_bytes
			margin_value := residency_decode_benefit(manager, layer, f64(executor.promote_hysteresis_margin)) /
				rank_bytes
			if candidate_value < victim_value+max(margin_value, victim_value/4) {
				return -1, false
			}
		}
		if victim < 0 {
			return -1, false
		}
		slab = victim
	}
	placement := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
	old := manager.slabs[slab]
	if old.occupant {
		old_layer := int(old.layer)
		old_expert := int(old.expert)
		old_index := old_layer*manager.expert_count+old_expert
		residency_evict_slab(manager, slab, step)
		placement[old_index] = -1
		executor.counters.evicted_slots += 1
	}
	residency_place_expert(manager, slab, layer, expert)
	manager.access[layer*manager.expert_count+expert].demoted = false
	placement[layer*manager.expert_count+expert] = i32(slab+qwen4_slab_bias(manager, layer))
	manager.promotions += 1
	qwen4_vk_decode_graph_protect_slab(executor, slab)
	return slab, true
}

@(private)
qwen4_vk_decode_graph_stream_target_before :: proc(a_chunk, b_chunk: int) -> bool {
	if a_chunk < 0 {
		return false
	}
	if b_chunk < 0 {
		return true
	}
	return a_chunk < b_chunk
}

@(private)
qwen4_vk_decode_graph_stream_run_end :: proc(
	targets: []Qwen4_Vk_Decode_Stream_Target, start: int,
) -> int {
	chunk := targets[start].chunk
	end := start + 1
	for end < len(targets) &&
	    targets[end].chunk == chunk &&
	    targets[end].entry == targets[end-1].entry + 1 {
		end += 1
	}
	return end
}

// qwen4_vk_decode_graph_pack_stream_targets stably sorts stream targets so
// direct slab chunks (chunk >= 0) come first in ascending chunk order and
// scratch targets (chunk < 0) trail as one group, writing contiguous rows into
// `table_entries[table_base:]`. Returns the number of contiguous chunk runs.
@(private)
qwen4_vk_decode_graph_pack_stream_targets :: proc(
	table_entries: []Qwen4_Vk_Hybrid_Batched_Entry,
	table_base: int,
	entries: []Qwen4_Vk_Hybrid_Batched_Entry,
	chunks: []int,
	targets: []Qwen4_Vk_Decode_Stream_Target,
) -> (group_count: int, ok: bool) {
	count := len(chunks)
	if count == 0 {
		return 0, true
	}
	order: [vk.TRANSFER_STREAM_MAX_SLOTS]int
	if count > len(order) || len(entries) < count || len(targets) < count || table_base < 0 ||
	   count > len(table_entries) || table_base > len(table_entries)-count {
		return 0, false
	}
	for i in 0 ..< count {
		order[i] = i
	}
	for i in 1 ..< count {
		key := order[i]
		key_chunk := chunks[key]
		j := i - 1
		for j >= 0 && qwen4_vk_decode_graph_stream_target_before(key_chunk, chunks[order[j]]) {
			order[j+1] = order[j]
			j -= 1
		}
		order[j+1] = key
	}
	prev_chunk := -2
	for out_idx in 0 ..< count {
		src := order[out_idx]
		chunk := chunks[src]
		if chunk < 0 {
			chunk = -1
		}
		table_entries[table_base+out_idx] = entries[src]
		targets[out_idx] = {
			entry = u32(table_base+out_idx),
			chunk = chunk,
		}
		if out_idx == 0 || chunk != prev_chunk {
			group_count += 1
			prev_chunk = chunk
		}
	}
	return group_count, true
}

@(private)
qwen4_vk_decode_graph_append_unique_buf :: proc(bufs: []^vk.Buffer, count: ^int, buf: ^vk.Buffer) {
	if buf == nil || count^ >= len(bufs) {
		return
	}
	for existing in bufs[:count^] {
		if existing == buf {
			return
		}
	}
	bufs[count^] = buf
	count^ += 1
}

@(private)
qwen4_vk_decode_graph_acquire_staging_slot :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	stream: ^vk.Transfer_Stream,
	slot: int,
) -> (mapped: rawptr, err: Qwen4_Vk_Hybrid_Error) {
	acq_err: vk.Vk_Error
	mapped, acq_err = vk.transfer_stream_acquire_slot_at(&executor.ctx, stream, slot)
	if acq_err != .None {
		return nil, qwen4_vk_hybrid_vk_failure(executor, acq_err)
	}
	return mapped, .None
}

@(private)
qwen4_vk_decode_graph_record_stream_targets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, targets: []Qwen4_Vk_Decode_Stream_Target,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	if len(targets) == 0 {
		return .None
	}
	graph := &executor.decode_graph
	slots := &graph.layers[layer]
	slots.stream_cached = false
	slots.stream_experts.layer = layer
	slots.stream_experts.phase = .Experts
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.stream_experts)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	if !gate_ok || !down_ok {
		return .Unsupported_Weights
	}
	format := executor.layers[layer].routed_batch
	gate_pipeline := &executor.pipelines.moe_gate_up
	switch format {
	case .IQ:
		gate_pipeline = &executor.pipelines.moe_iq_gate_up[gate_kernel]
	case .Q4_K:
		gate_pipeline = &executor.pipelines.moe_gate_up_q4
	case .IQ4_XS, .None:
	}
	down_pipeline := &executor.pipelines.moe_down
	if format == .IQ {
		down_pipeline = &executor.pipelines.moe_iq_down[down_kernel]
	}
	routed_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
	if graph.direct_ffn_mixed {
		routed_in = &executor.trunk_buffers.ffn_mixed
	}
	head_bufs: [vk.TRANSFER_STREAM_MAX_SLOTS+5]^vk.Buffer
	head_count := 0
	qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, routed_in)
	qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, &executor.buffers.batched_table)
	qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, &executor.buffers.batched_swiglu)
	qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, &executor.buffers.expert_outputs)
	for target in targets {
		if target.chunk >= 0 && target.chunk < len(executor.slab_pool) {
			qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, &executor.slab_pool[target.chunk])
		} else {
			qwen4_vk_decode_graph_append_unique_buf(head_bufs[:], &head_count, &graph.stream_scratch)
		}
	}
	vk.cmd_barrier_buffers(
		&command, head_bufs[:head_count],
		{.HOST_WRITE, .TRANSFER_WRITE, .SHADER_READ, .SHADER_WRITE},
		{.SHADER_READ, .SHADER_WRITE},
		{.HOST, .TRANSFER, .COMPUTE_SHADER},
		{.COMPUTE_SHADER},
	)
	gate_base := Qwen4_Vk_Hybrid_Batched_Gate_Up_Params{
		n          = u32(cfg.expert_ff_len),
		k          = u32(cfg.embedding_length),
		out_stride = u32(executor.slot_stride),
		format     = format == .Q4_K ? 1 : 0,
	}
	down_base := Qwen4_Vk_Hybrid_Batched_Down_Params{
		n          = u32(cfg.embedding_length),
		k          = u32(cfg.expert_ff_len),
		act_stride = u32(executor.slot_stride),
		out_stride = u32(cfg.embedding_length),
	}
	direct_sets := graph.batched_sets if graph.direct_ffn_mixed else executor.batched_sets
	for run_start := 0; run_start < len(targets); {
		run_end := qwen4_vk_decode_graph_stream_run_end(targets, run_start)
		run_count := run_end - run_start
		chunk := targets[run_start].chunk
		gate_set := graph.stream_sets.gate_up
		if chunk >= 0 && chunk < len(direct_sets) {
			gate_set = direct_sets[chunk].gate_up
		}
		gate_params := gate_base
		gate_params.table_base = targets[run_start].entry
		qwen4_vk_hybrid_dispatch_batched(
			executor, &command, gate_pipeline, gate_set,
			gate_kernel, cfg.expert_ff_len, cfg.embedding_length, run_count, 2, 1,
			&gate_params, u32(size_of(gate_params)), &gate_params.lanes_per_row_log2,
		) or_return
		run_start = run_end
	}
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.batched_swiglu})
	for run_start := 0; run_start < len(targets); {
		run_end := qwen4_vk_decode_graph_stream_run_end(targets, run_start)
		run_count := run_end - run_start
		chunk := targets[run_start].chunk
		down_set := graph.stream_sets.down
		if chunk >= 0 && chunk < len(direct_sets) {
			down_set = direct_sets[chunk].down
		}
		down_params := down_base
		down_params.table_base = targets[run_start].entry
		qwen4_vk_hybrid_dispatch_batched(
			executor, &command, down_pipeline, down_set,
			down_kernel, cfg.embedding_length, cfg.expert_ff_len, run_count, 1, run_count,
			&down_params, u32(size_of(down_params)), &down_params.lanes_per_row_log2,
		) or_return
		run_start = run_end
	}
	qwen4_vk_decode_graph_end(executor, &command, &slots.stream_experts) or_return
	return .None
}

@(private)
qwen4_vk_decode_graph_stream_misses :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, misses: []u32,
	pool: ^tensor.Thread_Pool = nil,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.expert_stream", u64(layer))
	graph := &executor.decode_graph
	cfg := &executor.weights.cfg
	top_k := cfg.expert_used_count
	miss_count := int(misses[0])
	if miss_count <= 0 {
		return .None
	}
	if miss_count > min(top_k, graph.stream_slots) || miss_count > vk.TRANSFER_STREAM_MAX_SLOTS ||
	   executor.slab_stride == 0 {
		return .Unsupported_Weights
	}
	slots := &graph.layers[layer]
	slots.stream_promoted = 0
	selected := misses[2+2*top_k:][:top_k]
	// A direct promotion replaces this miss's scratch transfer with a victim-slab
	// transfer, so it adds no extra upload and is not charged to the per-token
	// promotion cap. Min-hit, cooldown and hysteresis gates still decide admission.
	direct_allowed := !executor.freeze_promotions && executor.decode_max_promotions_per_token > 0 &&
		len(graph.token_protected) > 0 && len(graph.stream_targets) >= miss_count
	table_entries := slice.from_ptr(
		(^Qwen4_Vk_Hybrid_Batched_Entry)(executor.buffers.batched_table.mapped),
		int(executor.buffers.batched_table.size/size_of(Qwen4_Vk_Hybrid_Batched_Entry)),
	)
	stream := &graph.stream
	last_value: u64
	promoted_count := 0
	layout := qwen4_layer_slab(executor, layer)
	parallel_stage := miss_count >= 2 && pool != nil && pool.num_threads > 1
	staging_slots: [vk.TRANSFER_STREAM_MAX_SLOTS]int
	dst_buffers: [vk.TRANSFER_STREAM_MAX_SLOTS]^vk.Buffer
	dst_offsets: [vk.TRANSFER_STREAM_MAX_SLOTS]u64
	copy_bytes: [vk.TRANSFER_STREAM_MAX_SLOTS]u64
	stage_tasks: [vk.TRANSFER_STREAM_MAX_SLOTS]Qwen4_Vk_Hybrid_Stage_Task
	placed_slabs: [vk.TRANSFER_STREAM_MAX_SLOTS]int
	placed_experts: [vk.TRANSFER_STREAM_MAX_SLOTS]int
	placed_count := 0
	defer if err != .None && placed_count > 0 {
		manager := &executor.residency
		placement := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
		for i in 0 ..< placed_count {
			slab := placed_slabs[i]
			expert := placed_experts[i]
			residency_clear_slab(manager, slab)
			if layer >= 0 && expert >= 0 && expert < manager.expert_count {
				index := layer*manager.expert_count+expert
				if index < len(placement) {
					placement[index] = -1
				}
			}
		}
		for manager.used_slabs > 0 && !manager.slabs[manager.used_slabs-1].occupant {
			manager.used_slabs -= 1
		}
		slots.stream_promoted = 0
	}
	for slot in 0 ..< miss_count {
		expert := int(misses[2+2*slot])
		if expert < 0 || expert >= cfg.expert_count {
			return .Unsupported_Weights
		}
		slab := -1
		if direct_allowed {
			slab, _ = qwen4_vk_decode_graph_stream_place_slab(executor, layer, expert, selected)
			if slab >= 0 {
				placed_slabs[placed_count] = slab
				placed_experts[placed_count] = expert
				placed_count += 1
			}
		}
		dst_buffer := &graph.stream_scratch
		dst_offset := u64(slot)*layout.slab_stride
		bytes := residency_expert_total(&executor.residency, layer, expert)
		chunk := -1
		entry_index := graph.stream_chunk*top_k+slot
		entry := Qwen4_Vk_Hybrid_Batched_Entry{}
		if entry_index < len(table_entries) {
			entry = table_entries[entry_index]
		}
		if slab >= 0 {
			if slab >= len(executor.slabs) {
				return .Invalid_Argument
			}
			slab_data := &executor.slabs[slab]
			if slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
				return .Invalid_Argument
			}
			chunk = slab_data.chunk
			dst_buffer = &executor.slab_pool[chunk]
			dst_offset = slab_data.offset
			offset_units := u32(slab_data.offset/16)
			entry.gate = offset_units
			entry.up = offset_units+u32(layout.up_offset/16)
			entry.down = offset_units+u32(layout.down_offset/16)
			promoted_count += 1
			slots.stream_promoted += 1
			executor.counters.uploads += 1
			executor.counters.upload_bytes += bytes
		}
		if len(graph.stream_entries) >= miss_count && len(graph.stream_chunks) >= miss_count {
			graph.stream_entries[slot] = entry
			graph.stream_chunks[slot] = chunk
		}
		if parallel_stage {
			staging_slot := (stream.next_slot+slot)%stream.slot_count
			mapped := qwen4_vk_decode_graph_acquire_staging_slot(executor, stream, staging_slot) or_return
			staging_slots[slot] = staging_slot
			dst_buffers[slot] = dst_buffer
			dst_offsets[slot] = dst_offset
			copy_bytes[slot] = bytes
			stage_tasks[slot] = {
				layer    = layer,
				expert   = expert,
				mapped   = mapped,
				promoted = true,
			}
		} else {
			staging_slot, mapped, acquire_err := vk.transfer_stream_acquire_slot(&executor.ctx, stream)
			if acquire_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, acquire_err)
			}
			if stage_err := qwen4_vk_hybrid_stage_expert(executor, layer, expert, mapped); stage_err != .None {
				return stage_err
			}
			value, submit_err := vk.transfer_stream_submit(
				&executor.ctx, stream, staging_slot, dst_buffer, dst_offset, bytes,
				wait_compute_value = stream.compute_submitted, phase = .SDMA, layer = layer,
			)
			if submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			last_value = value
		}
	}
	if parallel_stage {
		qwen4_vk_hybrid_batch_run_stage_tasks(executor, stage_tasks[:miss_count], pool) or_return
		for slot in 0 ..< miss_count {
			value, submit_err := vk.transfer_stream_submit(
				&executor.ctx, stream, staging_slots[slot], dst_buffers[slot], dst_offsets[slot], copy_bytes[slot],
				wait_compute_value = stream.compute_submitted, phase = .SDMA, layer = layer,
			)
			if submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			last_value = value
		}
	}
	streamed: u64
	for slot in 0 ..< miss_count {
		streamed += copy_bytes[slot]
	}
	tracy.plot("qwen4.streamed_bytes", f64(streamed))
	if promoted_count == 0 {
		qwen4_vk_decode_graph_record_stream_experts(executor, layer) or_return
		executor.counters.expert_dispatches += 2
	} else {
		if len(graph.stream_targets) < miss_count || len(graph.stream_entries) < miss_count ||
		   len(graph.stream_chunks) < miss_count {
			return .Out_Of_Memory
		}
		table_base := graph.stream_chunk*top_k
		group_count, pack_ok := qwen4_vk_decode_graph_pack_stream_targets(
			table_entries, table_base,
			graph.stream_entries[:miss_count], graph.stream_chunks[:miss_count],
			graph.stream_targets[:miss_count],
		)
		if !pack_ok {
			return .Invalid_Argument
		}
		qwen4_vk_decode_graph_record_stream_targets(executor, layer, graph.stream_targets[:miss_count]) or_return
		executor.counters.expert_dispatches += u64(2*group_count)
	}
	if slots.stream_experts.in_flight {
		if wait_err := vk.cmd_wait_reuse(&executor.ctx, &slots.stream_experts); wait_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, wait_err)
		}
	}
	compute_value := stream.compute_submitted+1
	if submit_err := vk.cmd_submit_reuse_sync(
		&executor.ctx, &slots.stream_experts,
		stream.transfer_timeline, last_value,
		stream.compute_timeline, compute_value,
	); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	stream.compute_submitted = compute_value
	graph.pending = &slots.stream_experts
	graph.stream_used = true
	return .None
}

@(private)
qwen4_vk_decode_graph_cpu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, mixed: []f32, scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool, pos := -1,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	top_k := cfg.expert_used_count
	misses := qwen4_vk_decode_graph_readback(executor, layer)
	slots := &executor.decode_graph.layers[layer]
	slots.cpu_miss_ns = 0
	slots.stream_promoted = 0
	cpu_count := int(misses[0])
	streaming := executor.decode_graph.stream_enabled && !executor.decode_graph.predicated
	{
	tracy.zone("qwen4.route_readback", u64(layer))
	if fitq_single_route_hook != nil {
		qwen4_vk_hybrid_read_gpu_route(executor)
		fitq_single_route_hook(layer, pos, executor.selected_ids_host[:top_k], executor.selected_weights_host[:top_k])
	}
	if misses[1] != 1 || cpu_count > top_k {
		route_u32 := misses[2+2*top_k:]
		if route_err := qwen4_gpu_route_check(route_u32, cfg.expert_count); route_err != .None {
			if route_err == .Non_Finite_Logits {
				qwen4_gpu_route_failure(executor, "decode_graph", layer, pos, 1, route_u32, &executor.trunk_buffers.ffn_readback)
			}
			return route_err
		}
		return .Unsupported_Weights
	}
	for slot in 0 ..< cpu_count {
		expert := int(misses[2+2*slot])
		if expert >= cfg.expert_count {
			return .Unsupported_Weights
		}
		executor.cpu_refs[slot] = {expert_id = expert, weight = transmute(f32)misses[3+2*slot]}
	}
	if streaming && !executor.freeze_promotions && executor.decode_max_promotions_per_token > 0 &&
	   len(executor.decode_graph.token_protected) > 0 {
		for slot in 0 ..< top_k {
			expert := int(misses[2+2*top_k+slot])
			if expert < 0 || expert >= cfg.expert_count {
				continue
			}
			slab := residency_slab_for(&executor.residency, layer, expert)
			if slab >= 0 {
				qwen4_vk_decode_graph_protect_slab(executor, slab)
			}
		}
	}
	if cpu_count > 0 || executor.verify_route {
		mem.copy(raw_data(mixed), executor.trunk_buffers.ffn_readback.mapped, cfg.embedding_length*size_of(f32))
	}
	}
	if executor.verify_route {
		qwen4_vk_hybrid_read_gpu_route(executor)
		qwen4_vk_hybrid_verify_route(executor, layer, mixed, scratch, pool)
	}
	if cpu_count == 0 {
		return .None
	}
	if streaming {
		qwen4_vk_decode_graph_stream_misses(executor, layer, misses, pool) or_return
		slots.cpu_miss_ns = 0
		return .None
	}
	for &value in executor.cpu_partial_host {
		value = 0
	}
	start := time.tick_now()
	qwen4_vk_hybrid_run_cpu_phase(executor, layer, mixed, cpu_count, scratch, pool, share_down_encoding = true) or_return
	end := time.tick_now()
	slots.cpu_miss_ns = f64(max(time.duration_nanoseconds(time.tick_diff(start, end)), 0))/f64(cpu_count)
	mem.copy(executor.buffers.cpu_partial.mapped, raw_data(executor.cpu_partial_host), cfg.embedding_length*size_of(f32))
	return .None
}

@(private)
qwen4_vk_decode_graph_account_residency :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, promotions: []int, moves: ^Qwen4_Moves = nil,
) -> (count: int) {
	tracy.zone("qwen4.residency")
	top_k := executor.weights.cfg.expert_used_count
	cap := qwen4_vk_hybrid_async_promotion_cap(executor, executor.decode_tokens)
	fill_cap := min(qwen4_vk_hybrid_async_fill_cap(executor, executor.decode_tokens), len(promotions))
	layers := executor.decode_graph.layers
	if len(layers) == 0 {
		return
	}
	start_layer := int(executor.decode_tokens % u64(len(layers)))
	streamed := executor.decode_graph.stream_used
	when tracy.ENABLED {
		missed := 0
		defer tracy.plot("qwen4.cpu_experts_missed", f64(missed))
	}
	for offset in 0 ..< len(layers) {
		layer := (start_layer+offset)%len(layers)
		result := qwen4_vk_decode_graph_readback(executor, layer)
		cpu_count := int(result[0])
		when tracy.ENABLED {
			missed += cpu_count
		}
		gpu_count := top_k-cpu_count
		if streamed {
			gpu_count = top_k
		}
		ids := result[2+2*top_k:]
		qwen4_route_trace(executor.route_trace, layer, 1, ids)
		remaining_slots := max(0, len(promotions) - count)
		layer_cap := min(cap, executor.residency.promotions_this_step + remaining_slots)
		layer_fill_cap := min(fill_cap, executor.residency.fills_this_step + remaining_slots)
		hits_before := executor.residency.expert_hits
		misses_before := executor.residency.expert_misses
		qwen4_vk_hybrid_plan_routes(
			&executor.residency, layer, ids, executor.decode_tokens,
			executor.accesses[:top_k], executor.slab_indices[:top_k], layer_cap, executor.promote_hysteresis_margin,
			.Decode, layer_fill_cap, moves,
		)
		qwen4_lookahead_record(executor, layer, ids)
		if streamed || (moves != nil && moves.budget != nil) {
			// An upload can complete after its layer ran, so the tables do
			// not show which experts the CPU computed.
			route_misses := cpu_count
			if route_misses > top_k {
				route_misses = top_k
			}
			executor.residency.expert_hits = hits_before+u64(top_k-route_misses)
			executor.residency.expert_misses = misses_before+u64(route_misses)
		}
		for access, rank in executor.accesses[:top_k] {
			if slab := executor.slab_indices[rank]; access == .Promoted && slab >= 0 && count < len(promotions) {
				residency_reserve_upload(&executor.residency, slab)
				promotions[count] = slab
				count += 1
			}
		}
		if cpu_count > 0 && !streamed {
			estimate := &executor.residency.decode_layers[layer].cpu_ns_per_miss
			sample := layers[layer].cpu_miss_ns
			estimate^ = estimate^ > 0 ? estimate^+(sample-estimate^)/8 : sample
		}
		executor.counters.forwards += 1
		if layer == len(layers)-1 {
			executor.counters.last_gpu_experts = gpu_count
			executor.counters.last_cpu_experts = streamed ? 0 : cpu_count
		}
		executor.counters.gpu_experts += u64(gpu_count)
		executor.counters.cpu_experts += streamed ? 0 : u64(cpu_count)
		if gpu_count > 0 {
			executor.counters.batched_blocks += 1
		}
	}
	if moves != nil && moves.budget != nil {
		return qwen4_move_admit(executor, moves, executor.decode_tokens, promotions)
	}
	return count
}

@(private)
qwen4_vk_decode_graph_run :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	pos: int, compute_logits, argmax: bool,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	qwen4_vk_hybrid_slab_borrow_release(executor) or_return
	qwen4_vk_decode_graph_wait(executor) or_return
	qwen4_vk_decode_graph_init(executor) or_return
	qwen4_vk_hybrid_poll_promotions(executor) or_return
	graph := &executor.decode_graph
	graph.stream_used = false
	graph.token_protected_count = 0
	for &layer in graph.layers {
		layer.stream_promoted = 0
	}
	// Route verification needs every layer's route on the host.
	predicated := executor.ctx.caps.conditional_rendering && !executor.verify_route &&
		graph.predicated_opt_in
	if predicated != graph.predicated {
		graph.predicated = predicated
		for &slots in graph.layers {
			slots.route_cached = false
			slots.experts_cached = false
			slots.stream_cached = false
		}
		graph.tail_cached = false
	}
	bind_rec := executor.trunk_bind.recurrent.handle
	bind_conv := executor.trunk_bind.conv.handle
	bind_ple_conv := executor.trunk_bind.ple_conv.handle
	bind_ple_weight := executor.trunk_bind.ple_conv_weight.handle
	if graph.bind_rec != bind_rec || graph.bind_conv != bind_conv ||
	   graph.bind_ple_conv != bind_ple_conv || graph.bind_ple_weight != bind_ple_weight {
		for &slots in graph.layers {
			slots.route_cached = false
		}
		graph.bind_rec = bind_rec
		graph.bind_conv = bind_conv
		graph.bind_ple_conv = bind_ple_conv
		graph.bind_ple_weight = bind_ple_weight
	}
	fitq := executor.fitq_vk
	if fitq != nil {
		qwen4_vk_fitq_pool_next_epoch(&fitq.pool)
		qwen4_vk_fitq_pool_snapshot(&fitq.pool, graph.residency.mapped)
	} else {
		qwen4_slab_snapshot(&executor.residency, graph.residency.mapped)
	}
	promotions: [QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN]int
	queued, count := 0, 0
	defer if err != .None {
		for slab in promotions[queued:count] {
			qwen4_vk_hybrid_finish_upload(executor, slab, false)
		}
	}
	defer if err != .None {
		if vk.transfer_stream_active(&graph.stream) {
			_ = vk.transfer_stream_wait_all(&executor.ctx, &graph.stream)
		}
		if graph.pending != nil {
			executor.trunk_bind.poisoned = true
			qwen4_vk_decode_graph_wait(executor)
		}
	}
	if graph.predicated {
		// The predicated schedule submits ahead of the layer the host checks,
		// so every buffer must be recorded before the first submit.
		for layer in 0 ..< len(graph.layers) {
			qwen4_vk_decode_graph_record_route(executor, layer, pos) or_return
			qwen4_vk_decode_graph_record_experts(executor, layer) or_return
		}
		qwen4_vk_decode_graph_record_tail(executor, state.hidden, compute_logits, argmax) or_return
		qwen4_vk_decode_graph_run_predicated(executor, state, scratch, pool, pos) or_return
	} else {
		// Record each layer while the previous one executes: recording every
		// route up front (the attention routes cannot be cached, their
		// push constants carry `pos`) held the GPU idle at the token start.
		qwen4_vk_decode_graph_run_per_layer(executor, state, scratch, pool, pos, compute_logits, argmax) or_return
	}
	if fitq != nil {
		stride := 2 + 3*executor.weights.cfg.expert_used_count
		for layer in 0 ..< len(graph.layers) {
			qwen4_route_trace(executor.route_trace, layer, 1, qwen4_vk_decode_graph_readback(executor, layer)[2 + 2*executor.weights.cfg.expert_used_count:])
		}
		fitq.pool.cpu_misses += qwen4_vk_fitq_account_routes(
			executor, ([^]i32)(graph.residency.mapped), slice.from_ptr((^u32)(graph.route_readback.mapped), len(graph.layers)*stride),
			stride, 2 + 2*executor.weights.cfg.expert_used_count, 1, pos,
		)
		qwen4_vk_decode_graph_wait(executor) or_return
		qwen4_vk_fitq_pool_flush(&fitq.pool)
		return .None
	}
	ring := &executor.promotion_ring
	qwen4_lookahead_submit(executor) or_return
	available := ring.timeline != 0 ? vk.transfer_ring_available(ring) : 1
	if qwen4_lookahead_pending(&executor.lookahead) > 0 {
		// The worker still writes to the next ring slot.
		available = 0
	}
	moves := qwen4_move_begin(executor, &graph.moves)
	lookahead_ns: f64
	moves.bytes, lookahead_ns = qwen4_lookahead_spent(executor)
	count = qwen4_vk_decode_graph_account_residency(executor, promotions[:available], &moves)
	staged := moves.budget != nil
	experts_done := false
	idle: time.Duration
	stage_start := time.tick_now()
	if staged {
		for slab in promotions[:count] {
			occupant := executor.residency.slabs[slab]
			target := vk.transfer_ring_staging(ring)
			if target == nil || qwen4_vk_hybrid_stage_expert(executor, int(occupant.layer), int(occupant.expert), target) != .None {
				// The CPU continues to compute an expert that cannot be staged.
				queued += 1
				qwen4_vk_hybrid_finish_upload(executor, slab, false)
				continue
			}
			if !experts_done && graph.submitted > 0 {
				// The upload can overwrite a slab that the last layer reads.
				wait := time.tick_now()
				if wait_err := vk.cmd_wait_reuse(&executor.ctx, &graph.layers[graph.submitted-1].experts); wait_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, wait_err)
				}
				idle = time.tick_since(wait)
				experts_done = true
			}
			queued += 1
			qwen4_vk_hybrid_queue_promotion(executor, slab, staged = true) or_return
		}
	}
	wait_start := time.tick_now()
	qwen4_vk_decode_graph_wait(executor) or_return
	if staged {
		elapsed := time.tick_diff(stage_start, wait_start)-idle
		qwen4_move_feedback(&graph.moves, moves.bytes, f64(elapsed)+lookahead_ns, f64(idle+time.tick_since(wait_start)))
	}
	if !staged {
		for slab in promotions[:count] {
			queued += 1
			qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
		}
	}
	_ = qwen4_vk_hybrid_drain_borrow_refill(executor) or_return
	return .None
}

// qwen4_vk_decode_graph_run_per_layer records and submits each layer
// separately, interleaved with execution: it waits for a layer's route,
// runs any CPU experts, and only then records the next layer (the host work
// overlaps the GPU work submitted so far). The tail is recorded while the
// last layer executes and left in flight for the caller to retire.
@(private)
qwen4_vk_decode_graph_run_per_layer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	pos: int, compute_logits, argmax: bool,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	lookahead := qwen4_lookahead_begin(executor, &graph.moves, pool == nil ? 1 : pool.num_threads)
	placement := slice.from_ptr((^i32)(graph.residency.mapped), len(executor.residency.slab_for_expert))
	for &slots, layer in graph.layers {
		qwen4_vk_decode_graph_record_route(executor, layer, pos) or_return
		qwen4_vk_decode_graph_record_experts(executor, layer) or_return
		if lookahead != nil {
			qwen4_lookahead_publish(executor, &graph.moves, placement, layer) or_return
		}
		graph.ready_value += 1
		if graph.route_event != 0 {
			readback := qwen4_vk_decode_graph_readback(executor, layer)
			intrinsics.atomic_store_explicit(&readback[1], 0, .Release)
			if reset_res := vulkan.ResetEvent(executor.ctx.device, graph.route_event); reset_res != .SUCCESS {
				return qwen4_vk_hybrid_vk_failure(executor, reset_res == .ERROR_DEVICE_LOST ? .Device_Lost : .Submit_Failed)
			}
			pair := [2]vulkan.CommandBuffer{slots.route.buffer, slots.experts.buffer}
			if submit_err := vk.cmd_submit_reuse_chain(&executor.ctx, pair[:], &slots.experts); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
		} else {
			if submit_err := vk.cmd_submit_reuse(&executor.ctx, &slots.experts, &slots.route, graph.ready, graph.ready_value); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
		}
		graph.pending = &slots.experts
		graph.submitted += 1
		executor.counters.expert_dispatches += u64(2*graph.resident_groups+5)
		if lookahead != nil {
			qwen4_lookahead_plan(executor, &graph.moves, placement, layer) or_return
		}
		if layer == len(graph.layers)-1 {
			qwen4_vk_decode_graph_record_tail(executor, state.hidden, compute_logits, argmax) or_return
		}
		if graph.route_event != 0 {
			qwen4_vk_decode_graph_wait_route(executor, layer) or_return
		} else {
			if wait_err := vk.wait_timeline_semaphore(
				&executor.ctx, graph.ready, graph.ready_value, "Qwen4 decode routes", layer,
				qwen4_vk_decode_spin_ns(executor),
			); wait_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, wait_err)
			}
		}
		qwen4_vk_decode_graph_cpu(executor, layer, state.scratch.mixed, scratch, pool, pos) or_return
	}
	if submit_err := vk.cmd_submit_reuse(&executor.ctx, &graph.tail); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	graph.pending = &graph.tail
	return .None
}

// QWEN4_VK_DECODE_LOOKAHEAD is how many layers the predicated schedule keeps
// queued past the one the host is checking. Deep enough that the host's
// per-layer wake-up never drains the queue; shallow enough that a miss skips
// only a few already-queued layers.
QWEN4_VK_DECODE_LOOKAHEAD :: 3

// qwen4_vk_decode_graph_run_predicated keeps up to LOOKAHEAD layers queued
// ahead of the layer the host checks, one submission per layer, and queues
// the tail once every layer is queued. When a layer's planner reports a CPU
// expert, the queued layers after it skip their dispatches; the host drains
// them, runs that layer's CPU experts and requeues from the next layer. It
// returns with all layers complete and the tail in flight, so residency
// accounting overlaps the tail.
@(private)
qwen4_vk_decode_graph_run_predicated :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	pos := -1,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	layers := len(graph.layers)
	ready := slice.from_ptr((^u32)(graph.layer_ready.mapped), layers+1)
	slice.zero(ready)
	for &slots in graph.layers {
		slots.cpu_miss_ns = 0
	}
	graph.resumes = 0
	ready[0] = 1
	queued := 0
	tail_queued := false
	checked := 0
	for checked < layers {
		for queued < layers && queued <= checked+QWEN4_VK_DECODE_LOOKAHEAD {
			slots := &graph.layers[queued]
			pair := [2]vulkan.CommandBuffer{slots.route.buffer, slots.experts.buffer}
			if submit_err := vk.cmd_submit_reuse_chain(&executor.ctx, pair[:], &slots.experts); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			graph.pending = &slots.experts
			executor.counters.expert_dispatches += u64(2*graph.resident_groups+5)
			queued += 1
		}
		if queued == layers && !tail_queued {
			if submit_err := vk.cmd_submit_reuse(&executor.ctx, &graph.tail); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			graph.pending = &graph.tail
			tail_queued = true
		}
		qwen4_vk_decode_graph_retire_layer(executor, checked) or_return
		if ready[checked+1] == 1 {
			checked += 1
			continue
		}
		// Layer `checked` ran and reported a CPU expert or an invalid route.
		// Drain the skipped layers (and tail) before requeueing them.
		for layer in checked+1 ..< queued {
			qwen4_vk_decode_graph_retire_layer(executor, layer) or_return
		}
		if tail_queued {
			if wait_err := vk.cmd_wait_reuse(&executor.ctx, &graph.tail); wait_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, wait_err)
			}
			tail_queued = false
		}
		qwen4_vk_decode_graph_resume(executor, checked, state.scratch.mixed, scratch, pool, pos) or_return
		graph.resumes += 1
		checked += 1
		queued = checked
		ready[checked] = 1
	}
	if !tail_queued {
		// The miss was in the last layer: only the tail is left.
		if submit_err := vk.cmd_submit_reuse(&executor.ctx, &graph.tail); submit_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, submit_err)
		}
	}
	graph.pending = &graph.tail
	return .None
}

@(private)
qwen4_vk_decode_graph_resume :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, mixed: []f32, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	pos := -1,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	executor.decode_graph.pending = nil
	defer if err != .None {
		executor.trunk_bind.poisoned = true
	}
	qwen4_vk_decode_graph_cpu(executor, layer, mixed, scratch, pool, pos) or_return
	if qwen4_vk_decode_graph_readback(executor, layer)[0] == 0 {
		return .Unsupported_Weights
	}
	return .None
}

// qwen4_vk_decode_graph_retire_layer waits for one queued layer and retires
// both of its command buffers.
@(private)
qwen4_vk_decode_graph_retire_layer :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Error {
	slots := &executor.decode_graph.layers[layer]
	if wait_err := vk.cmd_wait_reuse(&executor.ctx, &slots.experts); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}
	vk.gpu_trace_retire(&executor.ctx, slots.route.buffer)
	return .None
}
