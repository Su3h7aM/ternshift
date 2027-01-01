package model

import "../tracy"
import "base:intrinsics"
import "core:mem"
import "core:slice"
import "core:time"
import "vendor:vulkan"
import tensor "../tensor"
import vk "../vk"

@(private)
Qwen4_Vk_Verify_Plan_Params :: struct #packed {
	base:             Qwen4_Vk_Decode_Plan_Params,
	readback_stride:  u32,
	top_k_reciprocal: u32,
}

@(private)
Qwen4_Vk_Verify_Miss :: struct #packed {
	index:  u32,
	expert: u32,
	weight: f32,
}

@(private)
Qwen4_Vk_Verify_Layer :: struct {
	route:           vk.Command_Resources,
	experts:         vk.Command_Resources,
	route_cached:    bool,
	route_combine:   Qwen4_Vk_Hybrid_Batch_Combine_Params,
	experts_cached:  bool,
	cpu_ns_per_miss: f64,
}

@(private)
Qwen4_Vk_Verify_Graph :: struct {
	moves:           Qwen4_Move_Budget,
	layers:          []Qwen4_Vk_Verify_Layer,
	groups:          []Qwen4_Vk_Hybrid_Batched_Group,
	tail:            vk.Command_Resources,
	pending:         ^vk.Command_Resources,
	submitted:       int,
	ready:           vulkan.Semaphore,
	ready_value:     u64,
	route_event:     vulkan.Event,
	residency:       vk.Buffer,
	indirect:        vk.Buffer,
	readback:        vk.Buffer,
	readback_stride: int,
	plan:            vk.Compute_Pipeline,
	wide_plan:       vk.Compute_Pipeline,
	plan_set:        vulkan.DescriptorSet,
	tokens:          int,
	bind_width:      int,
	bind_rec:        vulkan.Buffer,
	bind_conv:       vulkan.Buffer,
	bind_ple_conv:   vulkan.Buffer,
	bind_ple_weight: vulkan.Buffer,
	snap_rec:        vulkan.Buffer,
	snap_conv:       vulkan.Buffer,
	account_epoch:   u64,
	fitq_accounted:  bool,
	stats_pending:   bool,
	stats_cpu_experts: u64,
	stats_gpu_experts: u64,
	stats_cpu_slots: u64,
	stats_gpu_slots: u64,
	stats_cpu_ns:    u64,
	stats_layers:    u64,
	stats_seen:      []u8,
}

@(private)
qwen4_vk_verify_graph_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, tokens: int) -> bool {
	if executor.fitq_vk != nil {
		return executor.ctx.caps.timeline_semaphore && tokens >= 1 && tokens <= QWEN4_VK_FITQ_PLAN_TOKENS &&
			executor.weights.cfg.expert_used_count <= 8 &&
			qwen4_vk_hybrid_batch_router_on_gpu(executor, executor.batch, tokens)
	}
	if qwen4_vk_lora_trunk_active(&executor.lora) {
		return false
	}
	batch := executor.batch
	entries := tokens*executor.weights.cfg.expert_used_count
	if !executor.ctx.caps.timeline_semaphore || !executor.batched_experts || len(batch.batched_sets) == 0 ||
	   tokens < 1 || tokens > QWEN4_VK_HYBRID_BATCH_MAX_VERIFY ||
	   u32(entries) > executor.ctx.caps.max_compute_workgroup_count[1] ||
	   !qwen4_vk_hybrid_batch_router_on_gpu(executor, batch, tokens) {
		return false
	}
	for &layer in executor.layers {
		if layer.routed_batch == .None || !layer.shared_gpu {
			return false
		}
	}
	return len(executor.layers) > 0
}

@(private)
qwen4_vk_verify_graph_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	vk.mem_use(.Compute)
	batch := executor.batch
	graph := &batch.verify_graph
	if graph.ready != 0 {
		return .None
	}
	defer if err != .None {
		qwen4_vk_verify_graph_destroy(executor, loc)
	}
	layers, layers_err := make([]Qwen4_Vk_Verify_Layer, len(executor.layers), batch.allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	graph.layers = layers
	fitq := executor.fitq_vk
	groups, groups_err := make(
		[]Qwen4_Vk_Hybrid_Batched_Group, vk.FITQ_MOE_PLAN_CLASSES if fitq != nil else len(batch.batched_sets), batch.allocator, loc,
	)
	if groups_err != nil {
		return .Out_Of_Memory
	}
	graph.groups = groups
	entries := QWEN4_VK_HYBRID_BATCH_MAX_VERIFY*executor.weights.cfg.expert_used_count
	graph.readback_stride = 2 + 4*entries
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.residency, u64(len(layers)*executor.weights.cfg.expert_count)*size_of(i32), .Host_Visible,
	) or_return
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.readback, u64(len(layers)*graph.readback_stride)*size_of(u32), .Readback,
	) or_return
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.indirect, u64(len(groups))*QWEN4_VK_DECODE_INDIRECT_STRIDE, .Device_Local,
		{.STORAGE_BUFFER, .INDIRECT_BUFFER},
	) or_return
	qwen4_vk_hybrid_create_pipeline(
		executor, &graph.plan, "moe_plan_batch_coded.spv" if fitq != nil else "moe_plan_batch.spv", 9 if fitq != nil else 7,
		u32(size_of(Qwen4_Vk_Verify_Plan_Params)),
	) or_return
	ranges := [9]vk.Buffer_Range{
		{buffer = &batch.router_ids_b},
		{buffer = &batch.router_weights_b},
		{buffer = &graph.residency},
		{buffer = &executor.buffers.batched_table},
		{buffer = &graph.indirect},
		{buffer = &batch.combine_routes_b},
		{buffer = &graph.readback},
		{buffer = &graph.readback}, // `layer_ready` of the single-token plan, not used
		{},
	}
	if fitq != nil {
		ranges[3] = {buffer = &fitq.pool.moe_plan}
		ranges[8] = {buffer = &fitq.pool.moe_codes}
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
	graph.plan_set = qwen4_vk_hybrid_bind_ranges(executor, &batch.descriptors, &graph.plan, ranges[:graph.plan.bindings]) or_return
	when tracy.ENABLED {
		seen, seen_err := make([]u8, executor.weights.cfg.expert_count, batch.allocator, loc)
		if seen_err != nil {
			return .Out_Of_Memory
		}
		graph.stats_seen = seen
	}
	return .None
}

@(private)
qwen4_vk_verify_graph_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	graph := &executor.batch.verify_graph
	ctx := &executor.ctx
	for &slots in graph.layers {
		vk.destroy_command_resources(ctx, &slots.route)
		vk.destroy_command_resources(ctx, &slots.experts)
	}
	vk.destroy_command_resources(ctx, &graph.tail)
	if graph.route_event != 0 {
		vulkan.DestroyEvent(ctx.device, graph.route_event, nil)
	}
	if graph.ready != 0 {
		vulkan.DestroySemaphore(ctx.device, graph.ready, nil)
	}
	vk.destroy_compute_pipeline(ctx, &graph.plan)
	vk.destroy_compute_pipeline(ctx, &graph.wide_plan)
	vk.destroy_buffer(ctx, &graph.residency)
	vk.destroy_buffer(ctx, &graph.indirect)
	vk.destroy_buffer(ctx, &graph.readback)
	delete(graph.layers, executor.batch.allocator, loc)
	delete(graph.groups, executor.batch.allocator, loc)
	when tracy.ENABLED {
		delete(graph.stats_seen, executor.batch.allocator, loc)
	}
	graph^ = {}
}

@(private)
qwen4_vk_verify_graph_wait :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.batch.verify_graph
	if graph.pending == nil {
		return .None
	}
	ctx := &executor.ctx
	err := vk.cmd_wait_reuse(ctx, graph.pending)
	if err != .None && err != .Device_Lost {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	for &slots in graph.layers[:graph.submitted] {
		if err == .None {
			vk.cmd_mark_retired(ctx, &slots.route)
			vk.cmd_mark_retired(ctx, &slots.experts)
		} else {
			slots.experts.in_flight = false
		}
	}
	graph.pending = nil
	graph.submitted = 0
	return err == .None ? .None : qwen4_vk_hybrid_vk_failure(executor, err)
}

// The base parameters have the token count of the window in `stream_chunk`.
@(private)
qwen4_vk_verify_graph_plan_params :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, tokens: int,
) -> (params: Qwen4_Vk_Verify_Plan_Params, err: Qwen4_Vk_Hybrid_Error) {
	graph := &executor.batch.verify_graph
	cfg := &executor.weights.cfg
	top_k := u32(cfg.expert_used_count)
	params = {
		base = {layer = u32(layer), experts = u32(cfg.expert_count), top_k = top_k, stream_chunk = u32(tokens)},
		readback_stride = u32(graph.readback_stride),
		top_k_reciprocal = qwen4_vk_plan_reciprocal(top_k),
	}
	if executor.fitq_vk != nil {
		groups := qwen4_vk_fitq_plan_groups(cfg)
		params.base.chunks, params.base.gate_groups, params.base.down_groups = vk.FITQ_MOE_PLAN_CLASSES, groups[0], groups[1]
		return
	}
	width, ff := cfg.embedding_length, cfg.expert_ff_len
	gate_kernel, supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_gate_exps.dtype)
	down_kernel, down_supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_down_exps.dtype)
	limits := executor.ctx.caps.max_compute_workgroup_count
	_, gate, gate_ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, ff, width, 0, limits, executor.gemv_lanes_moe[gate_kernel]-1, executor.ctx.caps.subgroup_size)
	_, down, down_ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, ff, 0, limits, executor.gemv_lanes_moe[down_kernel]-1, executor.ctx.caps.subgroup_size)
	if !supported || !down_supported || !gate_ok || !down_ok {
		return {}, .Unsupported_Weights
	}
	slabs_per_chunk := u32(qwen4_vk_hybrid_slabs_per_chunk(executor))
	layout := qwen4_layer_slab(executor, layer)
	base := &params.base
	base.chunks = u32(len(executor.batch.batched_sets))
	base.slabs_per_chunk = slabs_per_chunk
	base.stride = u32(layout.slab_stride / 16)
	base.up_offset = u32(layout.up_offset / 16)
	base.down_offset = u32(layout.down_offset / 16)
	base.gate_groups = gate.groups[0]
	base.down_groups = down.groups[0]
	base.slab_reciprocal = qwen4_vk_plan_reciprocal(slabs_per_chunk)
	return
}

@(private)
qwen4_vk_verify_graph_record_plan :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, layer, tokens: int, barrier := true,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.batch.verify_graph
	params := qwen4_vk_verify_graph_plan_params(executor, layer, tokens) or_return
	if barrier {
		vk.cmd_barrier_compute(command)
	}
	plan := &graph.plan
	if executor.fitq_vk != nil && tokens*executor.weights.cfg.expert_used_count > 64 {
		plan = &graph.wide_plan
		if plan.pipeline == 0 {
			qwen4_vk_hybrid_create_pipeline(executor, plan, "moe_plan_batch_coded_wide.spv", 9, u32(size_of(params))) or_return
		}
	}
	vk.cmd_bind_pipeline(command, plan)
	qwen4_vk_hybrid_bind_set(command, plan, graph.plan_set)
	vk.cmd_push_constants(command, plan, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, 1)
	return .None
}

@(private)
qwen4_vk_verify_graph_record_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, pos, tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot, combine: ^Qwen4_Vk_Hybrid_Batch_Combine_Params,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_route", u64(layer))
	batch := executor.batch
	slots := &batch.verify_graph.layers[layer]
	cacheable := executor.weights.blocks[layer].kind == .Recurrent
	if cacheable && slots.route_cached && slots.route_combine == combine^ {
		return .None
	}
	slots.route_cached = false
	slots.route.layer = layer
	slots.route.phase = .Route
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.route)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	if layer == 0 {
		qwen4_vk_hybrid_host_to_compute(&command)
		vk.cmd_trace_layer(&command, nil)
		qwen4_vk_hybrid_batch_dispatch_hc_fused(executor, &command, batch.expand_set, 2, tokens)
		vk.cmd_barrier_compute(&command)
	} else {
		qwen4_vk_hybrid_batch_record_pending_post(executor, batch, &command, layer-1, combine)
	}
	trunk_submitted := false
	qwen4_vk_hybrid_batch_record_dense(executor, batch, &command, layer, pos, tokens, snap, false, &trunk_submitted) or_return
	// `moe_plan_batch_coded` and the FFN readback copy are independent; both wait only
	// for `record_dense`. Use one barrier so the copy does not wait for the plan.
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER, .TRANSFER},
		{.COMPUTE_SHADER, .TRANSFER},
		{}, 1, &barrier, 0, nil, 0, nil,
	)
	qwen4_vk_verify_graph_record_plan(executor, &command, layer, tokens, barrier = false) or_return
	vk.copy_scope("copy.activation")
	qwen4_vk_hybrid_cmd_copy_raw(&command, &batch.ffn_mixed_b, 0, &batch.ffn_read_b, 0, u64(tokens*int(combine.width))*size_of(f32))
	vk.cmd_barrier_host_read(&command)
	if batch.verify_graph.route_event != 0 {
		vulkan.CmdSetEvent(command.buffer, batch.verify_graph.route_event, {.BOTTOM_OF_PIPE})
	}
	qwen4_vk_decode_graph_end(executor, &command, &slots.route) or_return
	slots.route_cached = cacheable
	slots.route_combine = combine^
	return .None
}

@(private)
qwen4_vk_verify_graph_record_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer, tokens: int) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	batch := executor.batch
	graph := &batch.verify_graph
	slots := &graph.layers[layer]
	if slots.experts_cached {
		return .None
	}
	slots.experts_cached = false
	slots.experts.layer = layer
	slots.experts.phase = .Experts
	command, err := vk.cmd_begin_reuse(&executor.ctx, &slots.experts)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	vk.cmd_barrier_compute_to_indirect(&command)
	if executor.fitq_vk != nil {
		qwen4_vk_fitq_record_verify_experts(executor, &command, layer, tokens) or_return
		qwen4_vk_decode_graph_end(executor, &command, &slots.experts) or_return
		slots.experts_cached = true
		return .None
	}
	qwen4_vk_hybrid_batch_record_shared_gate_up(executor, batch, &command, layer, tokens, true) or_return
	first_chunk, chunk_count := qwen4_slab_layer_chunks(executor, layer)
	end_chunk := min(first_chunk+chunk_count, len(graph.groups))
	first_chunk = min(first_chunk, end_chunk)
	slots_per_chunk := tokens*executor.weights.cfg.expert_used_count
	groups := graph.groups[:end_chunk-first_chunk]
	for &group, index in groups {
		chunk := first_chunk+index
		group = {chunk = chunk, first = chunk*slots_per_chunk, count = slots_per_chunk}
	}
	qwen4_vk_hybrid_record_batched_gate_up(executor, &command, layer, tokens, batch.batched_sets, groups, &graph.indirect) or_return
	vk.cmd_barrier_compute(&command)
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, &command, batch.sh_swiglu_set, tokens*executor.weights.cfg.shared_ff_len)
	vk.cmd_barrier_compute(&command)
	if qwen4_hadamard_layer_down(&executor.weights.cfg.hadamard, layer) {
		cfg := &executor.weights.cfg
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, &command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
			0, 0, tokens*cfg.expert_used_count, cfg.expert_ff_len, executor.hadamard_batched_swiglu_set,
		) or_return
		vk.cmd_barrier_compute(&command)
	}
	qwen4_vk_hybrid_record_batched_down(executor, &command, layer, batch.batched_sets, groups, &graph.indirect) or_return
	qwen4_vk_hybrid_batch_record_shared_down(executor, batch, &command, layer, tokens) or_return
	qwen4_vk_decode_graph_end(executor, &command, &slots.experts) or_return
	slots.experts_cached = true
	return .None
}

@(private)
qwen4_vk_verify_graph_record_tail :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, combine: ^Qwen4_Vk_Hybrid_Batch_Combine_Params,
	snap: ^Qwen4_Vk_Hybrid_Snapshot, skip_argmax := false,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_tail")
	batch := executor.batch
	graph := &batch.verify_graph
	command, err := vk.cmd_begin_reuse(&executor.ctx, &graph.tail)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	qwen4_vk_hybrid_batch_record_pending_post(executor, batch, &command, len(graph.layers)-1, combine)
	qwen4_vk_hybrid_batch_record_head(executor, batch, &command, int(combine.tokens), .Verify, true, false, snap, skip_argmax) or_return
	return qwen4_vk_decode_graph_end(executor, &command, &graph.tail)
}

@(private)
qwen4_vk_verify_graph_readback :: proc(graph: ^Qwen4_Vk_Verify_Graph, layer: int) -> []u32 {
	words := slice.from_ptr((^u32)(graph.readback.mapped), len(graph.layers)*graph.readback_stride)
	return words[layer*graph.readback_stride:][:graph.readback_stride]
}

@(private)
qwen4_vk_verify_graph_build_misses :: proc(
	routes: ^Qwen4_Batch_Routes,
	tokens: int,
	misses: []Qwen4_Vk_Verify_Miss,
	seen: []u8 = nil,
) -> bool {
	qwen4_batch_routes_clear(routes)
	total := tokens*routes.top_k
	if seen != nil {
		if len(seen) < total {
			return false
		}
		mem.zero_slice(seen[:total])
	}
	for miss in misses {
		if int(miss.expert) >= routes.n_experts || int(miss.index) >= total {
			return false
		}
		if seen != nil {
			index := int(miss.index)
			if seen[index] != 0 {
				return false
			}
			seen[index] = 1
		}
		routes.expert_scratch.count[miss.expert] += 1
	}
	qwen4_batch_routes_prefix(routes, tokens, len(misses))
	for miss in misses {
		position := routes.expert_scratch.cursor[miss.expert]
		routes.entries[position] = {
			token_idx = i32(miss.index / u32(routes.top_k)),
			slot = i32(miss.index % u32(routes.top_k)),
			weight = miss.weight,
		}
		routes.expert_scratch.cursor[miss.expert] += 1
	}
	return qwen4_batch_routes_split_by_slabs(routes, nil)
}

@(private)
qwen4_vk_verify_graph_cpu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, tokens: int, pool: ^tensor.Thread_Pool, pos := -1,
) -> Qwen4_Vk_Hybrid_Error {
	batch := executor.batch
	graph := &batch.verify_graph
	cfg := &executor.weights.cfg
	result := qwen4_vk_verify_graph_readback(graph, layer)
	count := int(result[0])
	entries := tokens*cfg.expert_used_count
	if result[1] != 1 || count > entries {
		route_u32 := result[2+3*entries:][:entries]
		if route_err := qwen4_gpu_route_check(route_u32, cfg.expert_count); route_err != .None {
			if route_err == .Non_Finite_Logits {
				qwen4_gpu_route_failure(executor, "verify_graph", layer, pos, tokens, route_u32, &batch.ffn_read_b)
			}
			return route_err
		}
		return .Unsupported_Weights
	}
	tracy.zone("qwen4.route_readback", u64(layer))
	elements := tokens*cfg.embedding_length
	bytes := elements*size_of(f32)
	slots := &graph.layers[layer]
	slots.cpu_ns_per_miss = 0
	if count == 0 {
		mem.zero(batch.ffn_read_b.mapped, bytes)
		return .None
	}
	misses := slice.from_ptr((^Qwen4_Vk_Verify_Miss)(&result[2]), count)
	if !qwen4_vk_verify_graph_build_misses(&batch.routes, tokens, misses, batch.moe_cpu.route_present) {
		return .Unsupported_Weights
	}
	ffn := batch.ffn_host_ram[:elements]
	mem.copy(raw_data(ffn), batch.ffn_read_b.mapped, bytes)
	// These routes hold only the CPU misses, so present slots overwrite their
	// partials and the reduction can skip every untouched GPU slot instead of
	// zeroing and folding the whole M*top_k slab.
	job := Qwen4_Vk_Hybrid_Batch_Cpu_Job{
		executor = executor, batch = batch, layer = layer, x = ffn, pool = pool, sparse_routes = true,
	}
	measure_cost := !executor.freeze_promotions && executor.residency.total_slabs > 0
	elapsed: time.Duration
	when tracy.ENABLED {
		trace_start := time.tick_now()
		qwen4_vk_hybrid_batch_cpu_job(&job)
		elapsed = max(time.tick_since(trace_start), 0)
		graph.stats_cpu_ns += u64(elapsed)
	} else {
		if measure_cost {
			start := time.tick_now()
			qwen4_vk_hybrid_batch_cpu_job(&job)
			elapsed = max(time.tick_since(start), 0)
		} else {
			qwen4_vk_hybrid_batch_cpu_job(&job)
		}
	}
	if !job.ok {
		return .Unsupported_Weights
	}
	if measure_cost {
		slots.cpu_ns_per_miss = f64(elapsed)/f64(count)
	}
	mem.copy(batch.ffn_read_b.mapped, raw_data(batch.cpu_partial), bytes)
	return .None
}

@(private)
qwen4_vk_verify_graph_account :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, tokens: int) {
	tracy.zone("qwen4.residency")
	batch := executor.batch
	graph := &batch.verify_graph
	entries := tokens*executor.weights.cfg.expert_used_count
	for layer in 0 ..< len(graph.layers) {
		result := qwen4_vk_verify_graph_readback(graph, layer)
		ids := result[2+3*entries:][:entries]
		qwen4_route_trace(executor.route_trace, layer, tokens, ids)
		cpu_count := int(result[0])
		gpu_count := entries-cpu_count
		executor.counters.forwards += 1
		executor.counters.last_gpu_experts = gpu_count
		executor.counters.last_cpu_experts = cpu_count
		executor.counters.gpu_experts += u64(gpu_count)
		executor.counters.cpu_experts += u64(cpu_count)
		if gpu_count > 0 {
			executor.counters.batched_blocks += 1
		}
		when tracy.ENABLED {
			graph.stats_cpu_slots += u64(cpu_count)
			graph.stats_gpu_slots += u64(gpu_count)
			seen := graph.stats_seen
			if len(seen) >= executor.weights.cfg.expert_count {
				mem.zero_slice(seen[:executor.weights.cfg.expert_count])
				placement := slice.from_ptr((^i32)(graph.residency.mapped), len(graph.layers)*executor.weights.cfg.expert_count)
				for expert_id in ids {
					expert := int(expert_id)
					if expert < 0 || expert >= executor.weights.cfg.expert_count || seen[expert] != 0 {
						continue
					}
					seen[expert] = 1
					if placement[layer*executor.weights.cfg.expert_count+expert] >= 0 {
						graph.stats_gpu_experts += 1
					} else {
						graph.stats_cpu_experts += 1
					}
				}
			}
		}
	}
	when tracy.ENABLED {
		graph.stats_layers = u64(len(graph.layers))
		graph.stats_pending = true
	}
}

@(private)
qwen4_vk_verify_graph_commit_residency :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, epoch: u64, accepted: int,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.residency")
	batch := executor.batch
	graph := &batch.verify_graph
	if epoch == 0 || graph.account_epoch != epoch {
		return .None
	}
	graph.account_epoch = 0
	executor.decode_tokens += u64(accepted)
	qwen4_vk_hybrid_maybe_sync(executor)
	if fitq := executor.fitq_vk; fitq != nil {
		// The verify has retired: no submission reads the pool.
		if !graph.fitq_accounted {
			_ = qwen4_vk_fitq_account_routes(
				executor, ([^]i32)(graph.residency.mapped), slice.from_ptr((^u32)(graph.readback.mapped), len(graph.layers)*graph.readback_stride),
				graph.readback_stride, 2 + 3*graph.tokens*executor.weights.cfg.expert_used_count, accepted, executor.trunk_bind.state.pos - accepted,
			)
		}
		graph.fitq_accounted = false
		qwen4_vk_fitq_pool_flush(&fitq.pool)
		return .None
	}
	manager := &executor.residency
	top_k := executor.weights.cfg.expert_used_count
	ids_start := 2+3*graph.tokens*top_k
	old_slabs := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
	qwen4_vk_hybrid_poll_promotions(executor) or_return
	for slots, layer in graph.layers {
		if sample := slots.cpu_ns_per_miss; !executor.freeze_promotions && sample > 0 {
			estimate := &manager.decode_layers[layer].cpu_ns_per_miss
			estimate^ = estimate^ > 0 ? estimate^+(sample-estimate^)/8 : sample
		}
	}
	qwen4_lookahead_drain(executor) or_return
	for token in 0 ..< accepted {
		step := executor.decode_tokens-u64(accepted-token)
		moves := qwen4_move_begin(executor, &graph.moves)
		miss_ns, lookahead_ns: f64
		moves.bytes, lookahead_ns = qwen4_lookahead_spent(executor)
		for offset in 0 ..< len(graph.layers) {
			layer := int((step+u64(offset))%u64(len(graph.layers)))
			result := qwen4_vk_verify_graph_readback(graph, layer)
			experts := result[ids_start+token*top_k:][:top_k]
			qwen4_lookahead_record(executor, layer, experts)
			for expert in experts {
				index := layer*manager.expert_count+int(expert)
				if old_slabs[index] >= 0 {
					manager.expert_hits += 1
				} else {
					manager.expert_misses += 1
					if moves.budget != nil && old_slabs[index] == RESIDENCY_UPLOAD_PENDING {
						moves.budget.late += 1
					}
				}
				if executor.freeze_promotions {
					continue
				}
				residency_touch_decode(manager, layer, int(expert), step)
				if moves.budget != nil && manager.slab_for_expert[index] < 0 {
					miss_ns += residency_cpu_cost(manager, layer)
					if manager.slab_for_expert[index] != RESIDENCY_UPLOAD_PENDING {
						qwen4_move_offer(&moves, manager, layer, int(expert), experts, step)
					}
					continue
				}
				promotion_cap := min(manager.max_promotions_per_step, qwen4_vk_hybrid_async_promotion_cap(executor, step))
				fill_cap := qwen4_vk_hybrid_async_fill_cap(executor, step)
				access := residency_admit_decode(manager, layer, int(expert), step, promotion_cap,
					executor.promote_hysteresis_margin, experts, fill_cap)
				if access == .Promoted {
					slab := residency_slab_for(manager, layer, int(expert))
					residency_reserve_upload(manager, slab)
					qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
				}
			}
		}
		if moves.budget != nil {
			start := time.tick_now()
			promotions: [vk.TRANSFER_RING_MAX_SLOTS]int
			available := vk.transfer_ring_available(&executor.promotion_ring)
			count := qwen4_move_admit(executor, &moves, step, promotions[:available])
			for slab, index in promotions[:count] {
				if err := qwen4_vk_hybrid_queue_promotion(executor, slab); err != .None {
					for pending in promotions[index+1:count] {
						qwen4_vk_hybrid_finish_upload(executor, pending, false)
					}
					return err
				}
			}
			// No GPU work overlaps this staging, so it can use only a part of
			// the CPU time that the misses of the token cost.
			elapsed := f64(time.tick_since(start))
			qwen4_move_feedback(&graph.moves, moves.bytes, elapsed+lookahead_ns, max(0.0, miss_ns/4-elapsed))
		}
	}
	return .None
}

@(private)
qwen4_vk_verify_graph_wait_route :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("gpu.wait", u64(layer))
	ctx := &executor.ctx
	graph := &executor.batch.verify_graph
	readback := qwen4_vk_verify_graph_readback(graph, layer)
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
qwen4_vk_verify_graph_run :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, pool: ^tensor.Thread_Pool, pos, tokens: int, snap: ^Qwen4_Vk_Hybrid_Snapshot,
	skip_argmax := false,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.verify_graph")
	qwen4_vk_verify_graph_init(executor) or_return
	qwen4_vk_hybrid_poll_promotions(executor) or_return
	graph := &executor.batch.verify_graph
	ctx := &executor.ctx
	cfg := &executor.weights.cfg
	top_k := cfg.expert_used_count
	bind_rec := executor.trunk_bind.recurrent.handle
	bind_conv := executor.trunk_bind.conv.handle
	bind_ple_conv := executor.trunk_bind.ple_conv.handle
	bind_ple_weight := executor.trunk_bind.ple_conv_weight.handle
	bind_width := cfg.embedding_length
	snap_rec := snap != nil ? snap.recurrent.handle : 0
	snap_conv := snap != nil ? snap.conv.handle : 0
	shape_changed := graph.tokens != tokens || graph.bind_width != bind_width
	bindings_changed := graph.bind_rec != bind_rec || graph.bind_conv != bind_conv ||
		graph.bind_ple_conv != bind_ple_conv || graph.bind_ple_weight != bind_ple_weight
	if shape_changed || bindings_changed || graph.snap_rec != snap_rec || graph.snap_conv != snap_conv {
		for &slots in graph.layers {
			slots.route_cached = false
			if shape_changed {
				slots.experts_cached = false
			}
		}
		graph.tokens = tokens
		graph.bind_width = bind_width
		graph.bind_rec = bind_rec
		graph.bind_conv = bind_conv
		graph.bind_ple_conv = bind_ple_conv
		graph.bind_ple_weight = bind_ple_weight
		graph.snap_rec = snap_rec
		graph.snap_conv = snap_conv
	}
	when tracy.ENABLED {
		graph.stats_pending = false
		graph.stats_cpu_experts, graph.stats_gpu_experts = 0, 0
		graph.stats_cpu_slots, graph.stats_gpu_slots = 0, 0
		graph.stats_cpu_ns = 0
		graph.stats_layers = 0
	}
	graph.fitq_accounted = false
	if fitq := executor.fitq_vk; fitq != nil {
		qwen4_vk_fitq_pool_next_epoch(&fitq.pool)
		qwen4_vk_fitq_pool_snapshot(&fitq.pool, graph.residency.mapped)
	} else {
		qwen4_slab_snapshot(&executor.residency, graph.residency.mapped)
	}
	combine := Qwen4_Vk_Hybrid_Batch_Combine_Params{
		width = u32(cfg.embedding_length), tokens = u32(tokens), top_k = 1 if executor.fitq_vk != nil else u32(top_k), has_cpu_partial = 1,
	}
	defer if err != .None {
		if graph.pending != nil {
			executor.trunk_bind.poisoned = true
			qwen4_vk_verify_graph_wait(executor)
		}
	}
	qwen4_vk_verify_graph_record_route(executor, 0, pos, tokens, snap, &combine) or_return
	qwen4_vk_verify_graph_record_experts(executor, 0, tokens) or_return
	lookahead := qwen4_lookahead_begin(executor, &graph.moves, pool == nil ? 1 : pool.num_threads)
	placement := slice.from_ptr((^i32)(graph.residency.mapped), len(executor.residency.slab_for_expert))
	for &slots, layer in graph.layers {
		if lookahead != nil {
			qwen4_lookahead_publish(executor, &graph.moves, placement, layer) or_return
		}
		graph.ready_value += 1
		if graph.route_event != 0 {
			readback := qwen4_vk_verify_graph_readback(graph, layer)
			intrinsics.atomic_store_explicit(&readback[1], 0, .Release)
			if reset_res := vulkan.ResetEvent(ctx.device, graph.route_event); reset_res != .SUCCESS {
				return qwen4_vk_hybrid_vk_failure(executor, reset_res == .ERROR_DEVICE_LOST ? .Device_Lost : .Submit_Failed)
			}
			pair := [2]vulkan.CommandBuffer{slots.route.buffer, slots.experts.buffer}
			if submit_err := vk.cmd_submit_reuse_chain(ctx, pair[:], &slots.experts); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
		} else {
			if submit_err := vk.cmd_submit_reuse(ctx, &slots.experts, &slots.route, graph.ready, graph.ready_value); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
		}
		graph.pending = &slots.experts
		graph.submitted += 1
		first_chunk, layer_chunks := qwen4_slab_layer_chunks(executor, layer)
		end_chunk := min(first_chunk+layer_chunks, len(graph.groups))
		first_chunk = min(first_chunk, end_chunk)
		layer_chunks = end_chunk-first_chunk
		executor.counters.expert_dispatches += u64(2*layer_chunks)
		if lookahead != nil {
			qwen4_lookahead_plan(executor, &graph.moves, placement, layer) or_return
		}
		next := layer+1
		if next < len(graph.layers) {
			qwen4_vk_verify_graph_record_route(executor, next, pos, tokens, snap, &combine) or_return
			qwen4_vk_verify_graph_record_experts(executor, next, tokens) or_return
		} else {
			qwen4_vk_verify_graph_record_tail(executor, &combine, snap, skip_argmax) or_return
		}
		if graph.route_event != 0 {
			qwen4_vk_verify_graph_wait_route(executor, layer) or_return
		} else {
			if wait_err := vk.wait_timeline_semaphore(ctx, graph.ready, graph.ready_value, "Qwen4 verify routes", layer, qwen4_vk_decode_spin_ns(executor)); wait_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, wait_err)
			}
		}
		qwen4_vk_verify_graph_cpu(executor, layer, tokens, pool, pos) or_return
	}
	if submit_err := vk.cmd_submit_reuse(ctx, &graph.tail); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	graph.pending = &graph.tail
	qwen4_vk_verify_graph_account(executor, tokens)
	if fitq := executor.fitq_vk; fitq != nil && snap != nil {
		// Overlap FITQ route accounting and miss placement with the tail head/argmax.
		// `qwen4_vk_fitq_pool_flush` stays in commit_residency after the tail retires.
		_ = qwen4_vk_fitq_account_routes(
			executor, ([^]i32)(graph.residency.mapped), slice.from_ptr((^u32)(graph.readback.mapped), len(graph.layers)*graph.readback_stride),
			graph.readback_stride, 2 + 3*tokens*top_k, tokens, pos,
		)
		graph.fitq_accounted = true
	}
	qwen4_vk_verify_graph_wait(executor) or_return
	graph.account_epoch = snap != nil ? executor.verify_epoch : 0
	return .None
}
