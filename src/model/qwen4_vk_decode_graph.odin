package model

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
}

@(private)
qwen4_vk_plan_reciprocal :: proc(divisor: u32) -> u32 {
	return u32((u64(1) << 32) / u64(divisor)) if divisor > 1 else max(u32)
}

@(private)
Qwen4_Vk_Decode_Layer :: struct {
	route:          vk.Command_Resources,
	experts:        vk.Command_Resources,
	route_cached:   bool,
	experts_cached: bool,
	cpu_miss_ns:    f64,
	prefetch_credit_ns: f64,
	prefetch_retry: u64,
	prefetch_last_plus_one: int,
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
// route before the next layer.
@(private)
Qwen4_Vk_Decode_Graph :: struct {
	layers:       []Qwen4_Vk_Decode_Layer,
	groups:       []Qwen4_Vk_Hybrid_Batched_Group,
	tail:         vk.Command_Resources,
	tail_key:     Qwen4_Vk_Decode_Tail_Key,
	tail_cached:  bool,
	pending:      ^vk.Command_Resources,
	submitted:    int,
	ready:        vulkan.Semaphore,
	ready_value:  u64,
	residency:    vk.Buffer,
	indirect:     vk.Buffer,
	route_readback: vk.Buffer,
	plan:         vk.Compute_Pipeline,
	plan_set:     vulkan.DescriptorSet,
	plan_ranges:  [8]vk.Buffer_Range,
	// Conditional-rendering predicates: word `layer` gates that layer, word
	// `len(layers)` gates the tail. Host-visible so the host resets and reads it.
	layer_ready:  vk.Buffer,
	predicated:   bool,
	// Opt in to the predicated schedule: set by tests before the first
	// decode, or from the environment.
	predicated_opt_in: bool,
	// Resubmissions after a miss in the last token (diagnostics and tests).
	resumes:      int,
}

// Setting this variable to any value opts in to the predicated decode
// schedule. It is off by default: on the RX 580 with GSQ-RCO (98.5% resident,
// about seven miss resumes per token) each resume skipped the rest of the
// token and cost about 1.2 ms, so decode fell from 37.7 to 28.7 tok/s.
@(private)
QWEN4_DECODE_PREDICATED_ENV :: "TERNSHIFT_QWEN4_DECODE_PREDICATED"

// QWEN4_VK_DECODE_SPIN_NS bounds the poll on each per-layer route wait in
// Performance decode; a layer's route takes 0.3-0.8 ms on the RX 580.
@(private)
QWEN4_VK_DECODE_SPIN_NS :: u64(2_000_000)

// qwen4_vk_decode_spin_ns is the per-layer route-wait poll: on in
// Performance, off in Balanced (which must leave the CPU to other work) and
// when `TERNSHIFT_QWEN4_DECODE_SPIN=0`.
@(private)
qwen4_vk_decode_spin_ns :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> u64 {
	if executor.ctx.low_priority || executor.decode_spin_disabled {
		return 0
	}
	return QWEN4_VK_DECODE_SPIN_NS
}

@(private)
qwen4_vk_decode_graph_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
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
	graph := &executor.decode_graph
	if graph.ready != 0 {
		return .None
	}
	defer if err != .None {
		qwen4_vk_decode_graph_destroy(executor, loc)
	}
	cfg := &executor.weights.cfg
	layers, layers_err := make([]Qwen4_Vk_Decode_Layer, len(executor.layers), executor.allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	graph.layers = layers
	groups, groups_err := make([]Qwen4_Vk_Hybrid_Batched_Group, len(executor.slab_pool), executor.allocator, loc)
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
	qwen4_vk_hybrid_create_buffer(
		executor, &graph.residency, u64(len(executor.residency.slab_for_expert))*size_of(i32), .Device_Mapped,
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
	graph.predicated_opt_in ||= os.get_env(QWEN4_DECODE_PREDICATED_ENV, context.temp_allocator) != ""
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
		return .None
	}
	return qwen4_vk_hybrid_make_static_set(executor, &graph.plan, &graph.plan_set, graph.plan_ranges[:])
}

@(private)
qwen4_vk_decode_graph_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	graph := &executor.decode_graph
	for &layer in graph.layers {
		layer.experts.in_flight = false
		vk.destroy_command_resources(&executor.ctx, &layer.experts)
		vk.destroy_command_resources(&executor.ctx, &layer.route)
	}
	graph.tail.in_flight = false
	vk.destroy_command_resources(&executor.ctx, &graph.tail)
	if graph.ready != 0 {
		vulkan.DestroySemaphore(executor.ctx.device, graph.ready, nil)
	}
	vk.destroy_compute_pipeline(&executor.ctx, &graph.plan)
	vk.destroy_buffer(&executor.ctx, &graph.residency)
	vk.destroy_buffer(&executor.ctx, &graph.indirect)
	vk.destroy_buffer(&executor.ctx, &graph.route_readback)
	vk.destroy_buffer(&executor.ctx, &graph.layer_ready)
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
	if err := vk.cmd_wait_reuse(&executor.ctx, graph.pending); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	for &layer in graph.layers[:graph.submitted] {
		vk.metrics_cmd_retire(&executor.ctx, layer.route.buffer)
		if layer.experts.in_flight {
			layer.experts.in_flight = false
			vk.metrics_cmd_retire(&executor.ctx, layer.experts.buffer)
		}
	}
	graph.pending = nil
	graph.submitted = 0
	return .None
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
	_, gate, gate_ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, ff, width, 0, limits, executor.gemv_lanes_moe[gate_kernel]-1)
	_, down, down_ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, ff, 0, limits, executor.gemv_lanes_moe[down_kernel]-1)
	if !gate_ok || !down_ok || u32(cfg.expert_used_count) > limits[1] {
		return .Unsupported_Weights
	}
	slabs_per_chunk := u32(qwen4_vk_hybrid_slabs_per_chunk(executor))
	params := Qwen4_Vk_Decode_Plan_Params {
		layer = u32(layer),
		experts = u32(cfg.expert_count),
		top_k = u32(cfg.expert_used_count),
		chunks = u32(len(graph.groups)),
		slabs_per_chunk = slabs_per_chunk,
		stride = u32(executor.slab_stride / 16),
		up_offset = u32(executor.up_offset / 16),
		down_offset = u32(executor.down_offset / 16),
		gate_groups = gate.groups[0],
		down_groups = down.groups[0],
		slab_reciprocal = qwen4_vk_plan_reciprocal(slabs_per_chunk),
	}
	vk.cmd_barrier_compute(command)
	vk.cmd_bind_pipeline(command, &graph.plan)
	if graph.plan.push_descriptors {
		if err := vk.cmd_push_descriptor_ranges(command, &graph.plan, graph.plan_ranges[:]); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	} else {
		qwen4_vk_hybrid_bind_set(command, &graph.plan, graph.plan_set)
	}
	vk.cmd_push_constants(command, &graph.plan, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, 1, read_bytes = 3*u64(cfg.expert_used_count)*size_of(u32))
	vk.cmd_barrier_host_read(command)
	return .None
}

@(private)
qwen4_vk_decode_graph_record_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	slots := &executor.decode_graph.layers[layer]
	block := &executor.weights.blocks[layer]
	cacheable := executor.ctx.metrics == nil && block.kind == .Recurrent
	if cacheable && slots.route_cached {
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
	qwen4_vk_hybrid_host_to_compute(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	qwen4_vk_decode_graph_begin_predicate(executor, &command, layer)
	cfg := &executor.weights.cfg
	has_ple := block.has_ple
	if layer == 0 {
		qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.expand_set, 2)
		vk.cmd_barrier_compute(&command)
	} else {
		qwen4_vk_hybrid_dispatch_combine(executor, &command, cfg.embedding_length, cfg.expert_used_count, false, device_route = true) or_return
		vk.cmd_barrier_compute(&command)
		if has_ple {
			qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.layers[layer-1].hc_ffn.post, 1)
			vk.cmd_barrier_compute(&command)
		}
	}
	qwen4_vk_hybrid_record_dense_block(executor, &command, layer, pos, layer != 0 && !has_ple, copy_expert_input = true) or_return
	qwen4_vk_decode_graph_plan(executor, &command, layer) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	qwen4_vk_decode_graph_end(executor, &command, &slots.route) or_return
	slots.route_cached = cacheable
	return .None
}

@(private)
qwen4_vk_decode_graph_record_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Error {
	slots := &executor.decode_graph.layers[layer]
	cacheable := executor.ctx.metrics == nil
	if cacheable && slots.experts_cached {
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
	// The route buffer's barrier already made `layer_ready[layer]` visible.
	if executor.decode_graph.predicated {
		vk.cmd_begin_conditional(&command, &executor.decode_graph.layer_ready, u64(layer)*size_of(u32))
	}
	qwen4_vk_hybrid_record_gpu_experts_batched(executor, &command, layer, indirect = true) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	qwen4_vk_decode_graph_end(executor, &command, &slots.experts) or_return
	slots.experts_cached = cacheable
	return .None
}

@(private)
qwen4_vk_decode_graph_record_tail :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, hidden: int, compute_logits, argmax: bool,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	key := Qwen4_Vk_Decode_Tail_Key{hidden, compute_logits, argmax, graph.predicated}
	cacheable := executor.ctx.metrics == nil
	if cacheable && graph.tail_cached && graph.tail_key == key {
		return .None
	}
	graph.tail_cached = false
	slot := &graph.tail
	command, err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	defer vk.cmd_abandon_reuse(&command)
	qwen4_vk_hybrid_host_to_compute(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	qwen4_vk_decode_graph_begin_predicate(executor, &command, len(executor.decode_graph.layers))
	cfg := &executor.weights.cfg
	qwen4_vk_hybrid_dispatch_combine(executor, &command, cfg.embedding_length, cfg.expert_used_count, false, device_route = true) or_return
	vk.cmd_barrier_compute(&command)
	qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.layers[len(executor.layers)-1].hc_ffn.post, 1)
	vk.cmd_barrier_compute(&command)
	qwen4_vk_hybrid_record_decode_tail(executor, &command, hidden, compute_logits, argmax) or_return
	qwen4_vk_decode_graph_end_predicate(executor, &command)
	vk.cmd_barrier_host_read(&command)
	qwen4_vk_decode_graph_end(executor, &command, slot) or_return
	graph.tail_key = key
	graph.tail_cached = cacheable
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
qwen4_vk_decode_graph_cpu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, mixed: []f32, scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	top_k := cfg.expert_used_count
	misses := qwen4_vk_decode_graph_readback(executor, layer)
	slots := &executor.decode_graph.layers[layer]
	slots.cpu_miss_ns = 0
	cpu_count := int(misses[0])
	if misses[1] != 1 || cpu_count > top_k {
		qwen4_gpu_route_check(misses[2+2*top_k:], cfg.expert_count) or_return
		return .Unsupported_Weights
	}
	for slot in 0 ..< cpu_count {
		expert := int(misses[2+2*slot])
		if expert >= cfg.expert_count {
			return .Unsupported_Weights
		}
		executor.cpu_refs[slot] = {expert_id = expert, weight = transmute(f32)misses[3+2*slot]}
	}
	if cpu_count > 0 || executor.verify_route {
		mem.copy(raw_data(mixed), executor.trunk_buffers.ffn_readback.mapped, cfg.embedding_length*size_of(f32))
	}
	if executor.verify_route {
		qwen4_vk_hybrid_read_gpu_route(executor)
		qwen4_vk_hybrid_verify_route(executor, layer, mixed, scratch, pool)
	}
	if cpu_count == 0 {
		return .None
	}
	if executor.router_prefetch.enabled {
		qwen4_prefetch_try(executor, layer+1, mixed) or_return
	}
	for &value in executor.cpu_partial_host {
		value = 0
	}
	start := time.tick_now()
	qwen4_vk_hybrid_run_cpu_phase(executor, layer, mixed, cpu_count, scratch, pool, share_down_encoding = true) or_return
	end := time.tick_now()
	slots.cpu_miss_ns = f64(max(time.duration_nanoseconds(time.tick_diff(start, end)), 0))/f64(cpu_count)
	qwen4_vk_hybrid_cpu_elapsed(executor, start, slots.experts.buffer, end)
	mem.copy(executor.buffers.cpu_partial.mapped, raw_data(executor.cpu_partial_host), cfg.embedding_length*size_of(f32))
	return .None
}

@(private)
qwen4_vk_decode_graph_account_residency :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, promotions: []int) -> (count: int) {
	top_k := executor.weights.cfg.expert_used_count
	cap := qwen4_vk_hybrid_async_promotion_cap(executor, executor.decode_tokens)
	fill_cap := min(qwen4_vk_hybrid_async_fill_cap(executor, executor.decode_tokens), len(promotions))
	layers := executor.decode_graph.layers
	if len(layers) == 0 {
		return
	}
	start_layer := int(executor.decode_tokens % u64(len(layers)))
	for offset in 0 ..< len(layers) {
		layer := (start_layer+offset)%len(layers)
		result := qwen4_vk_decode_graph_readback(executor, layer)
		cpu_count := int(result[0])
		gpu_count := top_k-cpu_count
		ids := result[2+2*top_k:]
		prefetch := &executor.router_prefetch
		if prefetch.enabled {
			for expert in ids {
				if int(expert) < executor.residency.expert_count && executor.residency.access[layer*executor.residency.expert_count+int(expert)].prefetched {
					prefetch.stats.reuse_hits += 1
				}
			}
		}
		prefetched_expert := -1
		late_prefetched_expert := -1
		if prefetch.target == layer && prefetch.ticket != 0 {
			qwen4_prefetch_score(prefetch, ids)
			qwen4_prefetch_feedback(executor)
			if prefetch.hit {
				prefetched_expert = prefetch.expert
			} else if prefetch.matched && qwen4_prefetch_completed(executor) {
				late_prefetched_expert = prefetch.expert
			}
		}
		qwen4_route_trace(executor.route_trace, layer, 1, ids)
		remaining_slots := max(0, len(promotions) - count)
		layer_cap := min(cap, executor.residency.promotions_this_step + remaining_slots)
		layer_fill_cap := min(fill_cap, executor.residency.fills_this_step + remaining_slots)
		qwen4_vk_hybrid_plan_routes(
			&executor.residency, layer, ids, executor.decode_tokens,
			executor.accesses[:top_k], executor.slab_indices[:top_k], layer_cap, executor.promote_hysteresis_margin,
			.Decode, layer_fill_cap, prefetched_expert, late_prefetched_expert,
		)
		for access, rank in executor.accesses[:top_k] {
			if slab := executor.slab_indices[rank]; access == .Promoted && slab >= 0 && count < len(promotions) {
				residency_reserve_upload(&executor.residency, slab)
				promotions[count] = slab
				count += 1
			}
		}
		if cpu_count > 0 {
			estimate := &executor.residency.decode_layers[layer].cpu_ns_per_miss
			sample := layers[layer].cpu_miss_ns
			estimate^ = estimate^ > 0 ? estimate^+(sample-estimate^)/8 : sample
		}
		executor.counters.forwards += 1
		if layer == len(layers)-1 {
			executor.counters.last_gpu_experts = gpu_count
			executor.counters.last_cpu_experts = cpu_count
		}
		executor.counters.gpu_experts += u64(gpu_count)
		executor.counters.cpu_experts += u64(cpu_count)
		if gpu_count > 0 {
			executor.counters.batched_blocks += 1
		}
	}
	return count
}

@(private)
qwen4_vk_decode_graph_run :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	pos: int, compute_logits, argmax: bool,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	qwen4_vk_decode_graph_wait(executor) or_return
	qwen4_vk_decode_graph_init(executor) or_return
	qwen4_vk_hybrid_poll_promotions(executor) or_return
	total_start := qwen4_vk_hybrid_tick(executor)
	graph := &executor.decode_graph
	// Route verification needs every layer's route on the host.
	predicated := executor.ctx.caps.conditional_rendering && !executor.verify_route &&
		graph.predicated_opt_in
	if predicated != graph.predicated {
		graph.predicated = predicated
		for &slots in graph.layers {
			slots.route_cached = false
			slots.experts_cached = false
		}
	}
	slabs := executor.residency.slab_for_expert
	mem.copy(graph.residency.mapped, raw_data(slabs), len(slabs)*size_of(i32))
	promotions: [QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS]int
	queued, count := 0, 0
	defer if err != .None {
		for slab in promotions[queued:count] {
			qwen4_vk_hybrid_finish_upload(executor, slab, false)
		}
	}
	defer if err != .None && graph.pending != nil {
		executor.trunk_bind.poisoned = true
		qwen4_vk_decode_graph_wait(executor)
	}
	for layer in 0 ..< len(graph.layers) {
		qwen4_vk_decode_graph_record_route(executor, layer, pos) or_return
		qwen4_vk_decode_graph_record_experts(executor, layer) or_return
	}
	qwen4_vk_decode_graph_record_tail(executor, state.hidden, compute_logits, argmax) or_return
	if executor.router_prefetch.enabled {
		qwen4_prefetch_begin(executor)
	}
	if graph.predicated {
		qwen4_vk_decode_graph_run_predicated(executor, state, scratch, pool) or_return
	} else {
		qwen4_vk_decode_graph_run_per_layer(executor, state, scratch, pool) or_return
	}
	if executor.router_prefetch.ticket > executor.promotion_ring.retired {
		qwen4_prefetch_poll(executor) or_return
	}
	route_start := qwen4_vk_hybrid_tick(executor)
	count = qwen4_vk_decode_graph_account_residency(executor, promotions[:])
	qwen4_vk_hybrid_elapsed(executor, route_start, &executor.profile.route_ns)
	qwen4_vk_decode_graph_wait(executor) or_return
	if executor.router_prefetch.matched {
		qwen4_prefetch_commit(executor)
	}
	if count > 0 {
		upload_start := qwen4_vk_hybrid_tick(executor)
		for slab in promotions[:count] {
			queued += 1
			qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
		}
		qwen4_vk_hybrid_elapsed(executor, upload_start, &executor.profile.upload_ns)
	}
	qwen4_vk_hybrid_elapsed(executor, total_start, &executor.profile.total_ns)
	return .None
}

// qwen4_vk_decode_graph_run_per_layer submits each layer separately and waits
// for its route before submitting the next one. It leaves the tail in flight.
@(private)
qwen4_vk_decode_graph_run_per_layer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	graph := &executor.decode_graph
	for &slots, layer in graph.layers {
		if executor.router_prefetch.ticket != 0 && executor.router_prefetch.target == layer {
			qwen4_prefetch_publish(executor) or_return
		}
		graph.ready_value += 1
		if submit_err := vk.cmd_submit_reuse(&executor.ctx, &slots.experts, &slots.route, graph.ready, graph.ready_value); submit_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, submit_err)
		}
		graph.pending = &slots.experts
		graph.submitted += 1
		executor.counters.expert_dispatches += u64(2*len(graph.groups)+5)
		wait_start := qwen4_vk_hybrid_tick(executor)
		if wait_err := vk.wait_timeline_semaphore(
			&executor.ctx, graph.ready, graph.ready_value, "Qwen4 decode routes", layer,
			qwen4_vk_decode_spin_ns(executor),
		); wait_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, wait_err)
		}
		qwen4_vk_hybrid_elapsed(executor, wait_start, &executor.profile.wait_ns)
		qwen4_vk_decode_graph_cpu(executor, layer, state.scratch.mixed, scratch, pool) or_return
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
			executor.counters.expert_dispatches += u64(2*len(graph.groups)+5)
			queued += 1
		}
		if queued == layers && !tail_queued {
			if submit_err := vk.cmd_submit_reuse(&executor.ctx, &graph.tail); submit_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, submit_err)
			}
			graph.pending = &graph.tail
			tail_queued = true
		}
		wait_start := qwen4_vk_hybrid_tick(executor)
		qwen4_vk_decode_graph_retire_layer(executor, checked) or_return
		qwen4_vk_hybrid_elapsed(executor, wait_start, &executor.profile.wait_ns)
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
		qwen4_vk_decode_graph_resume(executor, checked, state.scratch.mixed, scratch, pool) or_return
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
) -> (err: Qwen4_Vk_Hybrid_Error) {
	executor.decode_graph.pending = nil
	defer if err != .None {
		executor.trunk_bind.poisoned = true
	}
	qwen4_vk_decode_graph_cpu(executor, layer, mixed, scratch, pool) or_return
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
	vk.metrics_cmd_retire(&executor.ctx, slots.route.buffer)
	return .None
}
