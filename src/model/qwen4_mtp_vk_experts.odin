package model

import "core:mem"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

QWEN4_MTP_GPU_DEFAULT_RESIDENT :: 64

Qwen4_Mtp_Gpu_Options :: struct {
	resident_experts: int,
	active_experts:   int,
	persist_heat:     bool,
}

@(private)
Qwen4_Mtp_Gpu_Bank :: struct {
	count:        int,
	matrix_bytes: [3]u64,
	stride:       u64,
	bytes:        u64,
}

@(private)
Qwen4_Mtp_Gpu_State :: struct {
	bank:        Qwen4_Mtp_Gpu_Bank,
	active:      int,
	slots:       [QWEN4_MTP_VK_MAX_EXPERTS]u32,
	hits:        int,
	heat_count:  int,
	persist:     bool,
	heat:        Residency_Profile,
	heat_path:   string,
	// heat_sync writes periodic snapshots of the MTP heat through the shared
	// background writer.
	heat_sync:   Residency_Sync,
	input_pipe:  vk.Compute_Pipeline,
	route_pipe:  vk.Compute_Pipeline,
	project:     [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	shared_gate: vk.Buffer,
	project_dtypes: [3]tensor.DType,
	finish_pipe: vk.Compute_Pipeline,
	raw_input:   vk.Buffer,
	hidden_norm:  vk.Buffer,
	embed_norm:   vk.Buffer,
	experts:     vk.Buffer,
	resident:    vk.Buffer,
	entries:     vk.Buffer,
	weights:     vk.Buffer,
	heat_buffer: vk.Buffer,
	gate:        vk.Buffer,
	up:          vk.Buffer,
	act:         vk.Buffer,
	outputs:     vk.Buffer,
	winner:      vk.Buffer,
}

@(private)
Qwen4_Mtp_Gpu_Route_Params :: struct #packed {
	experts:       u32,
	active:        u32,
	gate_stride:   u32,
	up_stride:     u32,
	down_stride:   u32,
	heat_count:    u32,
}

@(private)
QWEN4_MTP_KV_BATCH_MAX :: 16

@(private)
Qwen4_Mtp_Gpu_Input_Params :: struct #packed {
	width:            u32,
	streams:          u32,
	eps:              f32,
	packed_embedding: u32,
	hidden_offset:    u32,
	embed_offset:     u32,
	hidden_stride:    u32,
	embed_stride:     u32,
}

@(private)
Qwen4_Mtp_Gpu_Finish_Params :: struct #packed {
	groups:      u32,
	logit_count: u32,
}

@(private)
qwen4_mtp_gpu_bank_layout :: proc(dims: Qwen4_Mtp_Vk_Dims, dtypes: [3]tensor.DType, quota: int, max_range: u64) -> Qwen4_Mtp_Gpu_Bank {
	if quota <= 0 || dims.width <= 0 || dims.ff <= 0 || dims.width%256 != 0 || dims.ff%256 != 0 {
		return {}
	}
	matrix_bytes: [3]u64
	stride: u64
	for dtype, index in dtypes {
		if !qwen4_matrix_dtype(dtype) {
			return {}
		}
		cols, rows := dims.width, dims.ff
		if index == 2 {
			cols, rows = dims.ff, dims.width
		}
		row_bytes := u64(tensor.dtype_byte_size(dtype, cols))
		if dtype == .Q8_0 {
			// The bank holds Q8_0 experts in the 36-byte GPU block layout.
			row_bytes = u64(cols / quant.QK8_0) * quant.Q8_0_GPU_BLOCK_BYTES
		}
		if row_bytes == 0 || u64(rows) > u64(max(u32))/row_bytes {
			return {}
		}
		matrix_bytes[index] = row_bytes*u64(rows)
		stride += matrix_bytes[index]
	}
	count := min(quota, dims.experts, int(u64(max(u32))/stride))
	if max_range != 0 {
		count = min(count, int(max_range/stride))
	}
	return {count, matrix_bytes, stride, u64(count)*stride}
}

@(private)
qwen4_mtp_gpu_fit_bank :: proc(
	dims: Qwen4_Mtp_Vk_Dims,
	dtypes: [3]tensor.DType,
	requested: int,
	max_range: u64,
	available_bytes: u64,
) -> Qwen4_Mtp_Gpu_Bank {
	if requested <= 0 {
		return {}
	}
	if available_bytes == 0 {
		return qwen4_mtp_gpu_bank_layout(dims, dtypes, requested, max_range)
	}
	single := qwen4_mtp_gpu_bank_layout(dims, dtypes, 1, max_range)
	if single.count == 0 || single.stride == 0 || available_bytes < single.stride {
		return {}
	}
	fit := min(requested, int(available_bytes / single.stride))
	return qwen4_mtp_gpu_bank_layout(dims, dtypes, fit, max_range)
}

@(private)
qwen4_mtp_expert_dtypes :: proc(block: ^Qwen4_Block_Weights) -> [3]tensor.DType {
	return {block.ffn_gate_exps.dtype, block.ffn_up_exps.dtype, block.ffn_down_exps.dtype}
}

@(private)
qwen4_mtp_gpu_configure :: proc(state: ^Qwen4_Mtp_Vk_State, options: Qwen4_Mtp_Gpu_Options) -> Qwen4_Mtp_Vk_Error {
	dims := state.dims
	if options.resident_experts < 0 || options.active_experts < 0 || options.active_experts > dims.top_k_experts ||
	   (options.resident_experts == 0 && options.active_experts != 0) {
		return .Invalid_Argument
	}
	if options.resident_experts == 0 {
		return .None
	}
	gpu := &state.gpu
	gpu.project_dtypes = qwen4_mtp_expert_dtypes(&state.block)
	gpu.bank = qwen4_mtp_gpu_bank_layout(dims, gpu.project_dtypes, options.resident_experts, u64(state.ctx.caps.max_storage_buffer_range))
	if gpu.bank.count == 0 {
		return .Unsupported_Device
	}
	gpu.active = dims.top_k_experts
	if 0 < options.active_experts && options.active_experts < dims.top_k_experts {
		gpu.active = min(options.active_experts, gpu.bank.count)
	}
	gpu.persist = options.persist_heat
	return .None
}

@(private)
qwen4_mtp_hybrid :: proc(state: ^Qwen4_Mtp_Vk_State) -> bool {
	if state.fitq.enabled {
		return state.gpu.active > 0
	}
	return state.gpu.active > 0 && state.gpu.active == state.dims.top_k_experts &&
	       state.gpu.bank.count < state.dims.experts
}

// qwen4_mtp_gpu_set_active changes how many routed experts a draft sends to the
// resident bank after init (benchmark matrices sweep it). Leaving hybrid mode
// loads the resident router on first use; entering it needs the host-expert
// buffers, which exist only when init itself was hybrid.
@(private)
qwen4_mtp_gpu_set_active :: proc(state: ^Qwen4_Mtp_Vk_State, active: int) -> Qwen4_Mtp_Vk_Error {
	gpu := &state.gpu
	top := state.dims.top_k_experts
	if gpu.active == 0 || active <= 0 || active > top || (active < top && active > gpu.bank.count) {
		return .Invalid_Argument
	}
	previous := gpu.active
	gpu.active = active
	if qwen4_mtp_hybrid(state) {
		if state.bufs.mixed_ffn_readback.handle == 0 {
			gpu.active = previous
			return .Invalid_Argument
		}
		return .None
	}
	if gpu.route_pipe.pipeline == 0 {
		if err := mtp_load_matrix(state, &gpu.route_pipe, "moe_route_resident.spv", 6, size_of(Qwen4_Mtp_Gpu_Route_Params)); err != .None {
			gpu.active = previous
			return err
		}
	}
	return .None
}

@(private)
qwen4_mtp_split_routes :: proc(state: ^Qwen4_Mtp_Vk_State) -> int {
	gpu := &state.gpu
	bank := gpu.bank
	heat := mtp_host_u32(gpu.heat_buffer, state.dims.experts)
	weights := mtp_host_f32(gpu.weights, min(gpu.active, bank.count))
	slots: [QWEN4_MTP_VK_MAX_TOP_K]u32
	gpu.hits = 0
	misses := 0
	for expert, rank in state.route_ids[:gpu.active] {
		if rank < gpu.heat_count {
			heat[expert] += 1
		}
		slot := gpu.slots[expert]
		weight := state.route_weights[rank]
		if slot == max(u32) {
			state.route_refs[misses] = {expert_id = int(expert), weight = weight}
			misses += 1
		} else {
			weights[gpu.hits] = weight
			slots[gpu.hits] = slot
			gpu.hits += 1
		}
	}
	entries := (cast([^]Qwen4_Vk_Hybrid_Batched_Entry)gpu.entries.mapped)[:3*gpu.hits]
	for slot, rank in slots[:gpu.hits] {
		offset := u64(slot)*bank.stride
		for size, projection in bank.matrix_bytes {
			entries[projection*gpu.hits+rank] = {down = u32(offset/16), slot = u32(rank)}
			offset += size
		}
	}
	return misses
}

@(private)
qwen4_mtp_gpu_begin_heat :: proc(state: ^Qwen4_Mtp_Vk_State, weights: ^Qwen4_Mtp_Weights) {
	gpu := &state.gpu
	if !gpu.persist || weights.file == nil || residency_profile_disk_cache_disabled() {
		return
	}
	paths := make([]string, len(weights.file.shards), context.temp_allocator)
	for shard, index in weights.file.shards {
		paths[index] = shard.path
	}
	fingerprint, fp_err := residency_profile_fingerprint(paths)
	if fp_err != .None {
		return
	}
	MTP_F32_HEAT_NAMESPACE :: u64(0x31933908b71a052e)
	fingerprint ~= MTP_F32_HEAT_NAMESPACE
	path, path_err := residency_profile_path(fingerprint, state.allocator)
	if path_err != .None {
		return
	}
	experts := state.dims.experts
	loaded, load_err := residency_profile_load(path, fingerprint, 1, experts, state.allocator)
	if load_err == .None {
		gpu.heat = loaded
	} else if residency_profile_init(&gpu.heat, fingerprint, 1, experts, state.allocator) != .None {
		delete(path, state.allocator)
		return
	}
	gpu.heat_path = path
	gpu.heat_count = min(4, experts)
}

@(private)
qwen4_mtp_gpu_save_heat :: proc(state: ^Qwen4_Mtp_Vk_State) {
	gpu := &state.gpu
	if !state.ready || state.err != .None || state.drafts == 0 || gpu.heat_path == "" {
		return
	}
	counts := mtp_host_u32(gpu.heat_buffer, state.dims.experts)
	for &score, expert in gpu.heat.scores {
		score = RESIDENCY_PROFILE_PRIOR_WEIGHT*score + f32(counts[expert])
	}
	residency_profile_record_tokens(&gpu.heat, state.drafts)
	if gpu.heat_sync.worker != nil {
		_ = residency_sync_request_scores(&gpu.heat_sync, gpu.heat.scores)
	}
	_, _ = residency_profile_save_atomic(gpu.heat_path, &gpu.heat)
}

@(private)
qwen4_mtp_gpu_rank :: proc(router: Tensor_View, row: []f32, scores: []f32, heat: []f32) {
	peak: f64
	norms: [QWEN4_MTP_VK_MAX_EXPERTS]f64
	for expert in 0 ..< len(scores) {
		cpu.embed_row(router.data, router.dtype, expert, router.cols, row)
		for value in row {
			norms[expert] += f64(value)*f64(value)
		}
		peak = max(peak, norms[expert])
	}
	for &score, expert in scores {
		score = f32(0.25 + 0.5*norms[expert]/max(peak, 1.0e-30))
		if expert < len(heat) {
			score += heat[expert]
		}
	}
}

@(private)
qwen4_mtp_gpu_upload :: proc(state: ^Qwen4_Mtp_Vk_State, weights: ^Qwen4_Mtp_Weights, router, shared_gate: []f32) -> Qwen4_Mtp_Vk_Error {
	vk.copy_scope("copy.weights_upload")
	gpu := &state.gpu
	dims := state.dims
	bank := gpu.bank
	qwen4_mtp_gpu_begin_heat(state, weights)
	scores: [QWEN4_MTP_VK_MAX_EXPERTS]f32
	row := mtp_host_f32(state.bufs.staging, dims.width)
	qwen4_mtp_gpu_rank(state.block.ffn_gate_inp, row, scores[:dims.experts], gpu.heat.scores)
	top, rank_err := residency_profile_top_experts(scores[:dims.experts], 1, dims.experts, bank.count, state.allocator)
	if rank_err != .None {
		return .Out_Of_Memory
	}
	defer delete(top, state.allocator)
	if len(top) != bank.count {
		return .Unsupported_Weights
	}
	for &slot in gpu.slots {
		slot = max(u32)
	}
	mtp_alloc(state, &gpu.experts, bank.bytes, .Device_Local)
	if state.err != .None {
		return state.err
	}
	staging := &state.bufs.staging
	stride := bank.stride
	per_copy := int(staging.size/stride)
	if per_copy == 0 {
		return .Unsupported_Weights
	}
	block := &state.block
	for first := 0; first < len(top); first += per_copy {
		group := top[first:min(first+per_copy, len(top))]
		for selected, index in group {
			gpu.slots[selected.expert] = u32(first+index)
			offset := u64(index)*stride
			for view, projection in ([3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}) {
				data := expert_slice(view, selected.expert)
				matrix_bytes := bank.matrix_bytes[projection]
				if view.dtype == .Q8_0 {
					if !quant.repack_q8_0_for_gpu_into(([^]u8)(staging.mapped)[offset:offset + matrix_bytes], data) {
						return .Unsupported_Weights
					}
				} else {
					if u64(len(data)) != matrix_bytes {
						return .Unsupported_Weights
					}
					copy(([^]u8)(staging.mapped)[offset:offset+matrix_bytes], data)
				}
				offset += matrix_bytes
			}
		}
		if err := vk.copy_buffer(&state.ctx, &gpu.experts, staging, u64(len(group))*stride, u64(first)*stride); err != .None {
			return qwen4_mtp_vk_fail(state, err)
		}
	}
	mtp_upload(state, &gpu.resident, mem.slice_to_bytes(gpu.slots[:dims.experts]))
	mtp_upload(state, &gpu.hidden_norm, block.nextn_hnorm.data)
	mtp_upload(state, &gpu.embed_norm, block.nextn_enorm.data)
	if block.ffn_gate_inp.dtype != .F32 {
		mtp_upload_view(state, &state.bufs.router, block.ffn_gate_inp)
		mtp_upload_view(state, &gpu.shared_gate, block.ffn_gate_inp_shexp)
		return state.err
	}
	router_and_gate, alloc_err := make([]f32, (dims.experts+1)*dims.width, state.allocator)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	defer delete(router_and_gate, state.allocator)
	copy(router_and_gate, router[:dims.experts*dims.width])
	copy(router_and_gate[dims.experts*dims.width:], shared_gate[:dims.width])
	mtp_upload(state, &state.bufs.router, mem.slice_to_bytes(router_and_gate))
	return state.err
}

@(private)
qwen4_mtp_gpu_allocate :: proc(state: ^Qwen4_Mtp_Vk_State) {
	dims := state.dims
	gpu := &state.gpu
	active := min(dims.top_k_experts, gpu.bank.count)
	// Large enough for a catch-up batch and for one batched KV prefill
	// chunk's embeddings.
	kv_rows := state.kv_batch.rows > 0 ? state.kv_batch.rows : QWEN4_MTP_KV_PREFILL_ROWS
	raw_floats := max(QWEN4_MTP_KV_BATCH_MAX*(dims.hidden+dims.width), kv_rows*dims.width)
	mtp_alloc(state, &gpu.raw_input, u64(raw_floats)*size_of(f32), .Staging)
	mtp_alloc(state, &state.bufs.router_logits, u64(dims.experts+1)*size_of(f32), .Device_Local)
	hybrid := qwen4_mtp_hybrid(state)
	mtp_alloc(state, &gpu.entries, u64(3*active)*size_of(Qwen4_Vk_Hybrid_Batched_Entry), .Staging if hybrid else .Device_Local)
	mtp_alloc(state, &gpu.weights, u64(active)*size_of(f32), .Staging if hybrid else .Device_Local)
	mtp_alloc(state, &gpu.heat_buffer, u64(dims.experts+1)*size_of(u32), .Readback)
	mtp_alloc(state, &gpu.gate, u64(active*dims.ff)*size_of(f32), .Device_Local)
	mtp_alloc(state, &gpu.up, u64(active*dims.ff)*size_of(f32), .Device_Local)
	mtp_alloc(state, &gpu.act, u64(active*dims.ff)*size_of(f32), .Device_Local)
	mtp_alloc(state, &gpu.outputs, u64(active*dims.width)*size_of(f32), .Device_Local)
	mtp_alloc(state, &gpu.winner, 4*size_of(u32), .Readback)
	if state.err == .None {
		mem.zero_slice(mtp_host_u32(gpu.heat_buffer, dims.experts+1))
	}
}

@(private)
qwen4_mtp_gpu_record_input :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command,
	hidden, embedding: []f32, reuse_hidden: bool, packed_embedding: []u8,
	leading_barrier := true,
) {
	gpu := &state.gpu
	dims := state.dims
	raw := mtp_host_f32(gpu.raw_input, dims.hidden+dims.width)
	if packed_embedding != nil {
		copy(mem.slice_to_bytes(raw[dims.hidden:]), packed_embedding)
	} else {
		copy(raw[dims.hidden:], embedding)
	}
	hidden_bind := mtp_whole(state.bufs.res)
	if !reuse_hidden {
		copy(raw[:dims.hidden], hidden)
		hidden_bind = mtp_whole(gpu.raw_input)
	}
	embedding_bind := mtp_whole(gpu.raw_input)
	params := Qwen4_Mtp_Gpu_Input_Params{
		width = u32(dims.width),
		streams = u32(dims.streams),
		eps = dims.eps,
		packed_embedding = u32(packed_embedding != nil),
		hidden_offset = 0,
		embed_offset = u32(dims.hidden),
	}
	binds := [5]Qwen4_Mtp_Vk_Bind{hidden_bind, embedding_bind, mtp_whole(gpu.hidden_norm), mtp_whole(gpu.embed_norm), mtp_whole(state.bufs.x_in)}
	if leading_barrier {
		mtp_barrier(cmd)
	}
	mtp_dispatch(state, cmd, &gpu.input_pipe, binds[:], &params, size_of(params), 1, 1)
	mtp_barrier(cmd)
}

@(private)
qwen4_mtp_gpu_project_plan :: proc(
	kernel: tensor.DType, rows, cols, projection, active: int, limits: [3]u32,
) -> (Qwen4_Vk_Hybrid_Batched_Down_Params, vk.Gemv_Dispatch_Plan, bool) {
	params, geometry, ok := qwen4_vk_hybrid_gemv_plan(kernel, rows, cols, 0)
	if !ok {
		return {}, {}, false
	}
	if kernel == .F32 {
		params.lanes_per_row_log2 = 6
		geometry.rows_per_workgroup = 4
	}
	plan, plan_err := vk.gemv_plan_make(u32(rows), geometry.rows_per_workgroup, u32(active), limits)
	project := Qwen4_Vk_Hybrid_Batched_Down_Params{
		n = u32(rows), k = u32(cols), table_base = u32(projection*active),
		act_stride = u32(cols if projection == 2 else 0), out_stride = u32(rows),
		lanes_per_row_log2 = params.lanes_per_row_log2,
	}
	return project, plan, plan_err == .None
}

@(private)
qwen4_mtp_gpu_project :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, input, output: vk.Buffer, rows, cols, projection: int, active := 0) {
	gpu := &state.gpu
	kernel := gpu.project_dtypes[projection]
	project, plan, ok := qwen4_mtp_gpu_project_plan(kernel, rows, cols, projection, active if active > 0 else gpu.active, state.ctx.caps.max_compute_workgroup_count)
	if !ok {
		state.err = .Unsupported_Weights
		return
	}
	binds := [4]Qwen4_Mtp_Vk_Bind{mtp_whole(gpu.experts), mtp_whole(input), mtp_whole(output), mtp_whole(gpu.entries)}
	pipe := &gpu.project[int(kernel)]
	if mtp_bind_pipeline(state, cmd, pipe, binds[:], &project, size_of(project)) {
		qwen4_trace_matrix(cmd, kernel, rows, cols, int(plan.batch), int(plan.batch))
		vk.cmd_dispatch_gemv(cmd, plan)
	}
}

@(private)
qwen4_mtp_gpu_record_route :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command) {
	gpu := &state.gpu
	b := &state.bufs
	dims := state.dims
	kernel := state.block.ffn_gate_inp.dtype
	rows := dims.experts + int(kernel == .F32)
	mtp_gemv(state, cmd, kernel, mtp_whole(b.router), mtp_whole(b.mixed_ffn), mtp_whole(b.router_logits), rows, dims.width, 0)
	if kernel != .F32 {
		mtp_gemv(state, cmd, .F32, mtp_whole(gpu.shared_gate), mtp_whole(b.mixed_ffn), mtp_whole(b.router_logits), 1, dims.width, dims.experts)
	}
	mtp_barrier(cmd)
	params := Qwen4_Mtp_Gpu_Route_Params{
		experts = u32(dims.experts), active = u32(gpu.active),
		gate_stride = u32(gpu.bank.matrix_bytes[0]/16),
		up_stride = u32(gpu.bank.matrix_bytes[1]/16),
		down_stride = u32(gpu.bank.matrix_bytes[2]/16),
		heat_count = u32(gpu.heat_count),
	}
	binds := [6]Qwen4_Mtp_Vk_Bind{
		mtp_whole(b.router_logits), mtp_whole(gpu.resident), mtp_whole(gpu.entries),
		mtp_whole(gpu.weights), mtp_whole(b.gate_scalar), mtp_whole(gpu.heat_buffer),
	}
	mtp_dispatch(state, cmd, &gpu.route_pipe, binds[:], &params, size_of(params), 1, 1)
	mtp_barrier(cmd)
}

@(private)
qwen4_mtp_gpu_record_experts :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, active: int) {
	gpu := &state.gpu
	b := &state.bufs
	dims := state.dims
	qwen4_mtp_gpu_project(state, cmd, b.mixed_ffn, gpu.gate, dims.ff, dims.width, 0, active)
	qwen4_mtp_gpu_project(state, cmd, b.mixed_ffn, gpu.up, dims.ff, dims.width, 1, active)
	mtp_barrier(cmd)
	mtp_swiglu(state, cmd, mtp_whole(gpu.gate), mtp_whole(gpu.up), mtp_whole(gpu.act), active*dims.ff)
	mtp_barrier(cmd)
	qwen4_mtp_gpu_project(state, cmd, gpu.act, gpu.outputs, dims.width, dims.ff, 2, active)
}
