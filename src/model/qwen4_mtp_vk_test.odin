package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import "vendor:vulkan"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

@(test)
test_qwen4_mtp_host_mixed_prefers_readback_mirror :: proc(t: ^testing.T) {
	device_side := [2]f32{1, 2}
	mirror := [2]f32{3, 4}
	state := Qwen4_Mtp_Vk_State{dims = {width = 2}}
	state.bufs.mixed_ffn.mapped = &device_side[0]
	testing.expect_value(t, qwen4_mtp_vk_host_mixed(&state)[0], f32(1))
	state.bufs.mixed_ffn.mapped = nil
	state.bufs.mixed_ffn_readback.mapped = &mirror[0]
	testing.expect_value(t, qwen4_mtp_vk_host_mixed(&state)[1], f32(4))
}

@(test)
test_qwen4_mtp_hybrid_without_misses_skips_cpu_partial :: proc(t: ^testing.T) {
	partial := [2]f32{7, 7}
	state := Qwen4_Mtp_Vk_State{dims = {width = 2, experts = 256, top_k_experts = 8}}
	state.gpu.active = 8
	state.gpu.bank.count = 64
	state.bufs.cpu_partial.mapped = &partial[0]
	testing.expect(t, qwen4_mtp_hybrid(&state))
	testing.expect_value(t, qwen4_mtp_vk_host_routed(&state, nil, 0), Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, partial, [2]f32{7, 7})
	testing.expect_value(t, state.profile.routed_ns, u64(0))
}

@(test)
test_qwen4_mtp_gpu_set_active :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{dims = {experts = 256, top_k_experts = 8}}
	testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, 8), Qwen4_Mtp_Vk_Error.Invalid_Argument)
	state.gpu.active = 2
	state.gpu.bank.count = 64
	// The resident router is already loaded, so no pipeline is created here.
	state.gpu.route_pipe.pipeline = vk_test_fake_pipeline()
	for bad in ([3]int{0, 9, -1}) {
		testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, bad), Qwen4_Mtp_Vk_Error.Invalid_Argument)
		testing.expect_value(t, state.gpu.active, 2)
	}
	testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, 4), Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, state.gpu.active, 4)
	// Hybrid needs the host-expert buffers a resident-only init never made.
	testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, 8), Qwen4_Mtp_Vk_Error.Invalid_Argument)
	testing.expect_value(t, state.gpu.active, 4)
	state.bufs.mixed_ffn_readback.handle = transmute(type_of(state.bufs.mixed_ffn_readback.handle))u64(1)
	testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, 8), Qwen4_Mtp_Vk_Error.None)
	testing.expect(t, qwen4_mtp_hybrid(&state))
	state.gpu.bank.count = 3
	testing.expect_value(t, qwen4_mtp_gpu_set_active(&state, 4), Qwen4_Mtp_Vk_Error.Invalid_Argument)
}

@(private = "file")
vk_test_fake_pipeline :: proc() -> type_of(Qwen4_Mtp_Gpu_State{}.route_pipe.pipeline) {
	return transmute(type_of(Qwen4_Mtp_Gpu_State{}.route_pipe.pipeline))u64(1)
}

@(test)
test_qwen4_mtp_matrix_views :: proc(t: ^testing.T) {
	bytes: [2048]u8
	for dtype in QWEN4_PROJECTION_DTYPES {
		size := 2*tensor.dtype_byte_size(dtype, 256)
		view := Tensor_View{rows = 2, cols = 256, dtype = dtype, data = bytes[:size]}
		testing.expect(t, qwen4_mtp_projection_ok(view))
		view.data = view.data[:size-1]
		testing.expect(t, !qwen4_mtp_projection_ok(view))
	}
}

@(test)
test_qwen4_mtp_embedding_staging :: proc(t: ^testing.T) {
	words := [?]u16{0, 0, 0x4080, 0xc000}
	bf := Tensor_View{dtype = .BF16, rows = 2, cols = 2, data = mem.slice_to_bytes(words[:])}
	row: [2]f32
	testing.expect(t, mtp_stage_embedding(row[:], bf, 1))
	testing.expect_value(t, row, [2]f32{4, -2})
	testing.expect(t, !mtp_stage_embedding(row[:], bf, 2))
	testing.expect(t, !mtp_stage_embedding(row[:1], bf, 0))
	encoded: [36]u8
	for &value, index in encoded {
		value = u8(index)
	}
	packed := Tensor_View{dtype = .IQ4_NL, rows = 2, cols = 32, data = encoded[:]}
	slot: [32]f32
	testing.expect(t, mtp_stage_embedding(slot[:], packed, 1))
	testing.expect(t, slice.equal(mem.slice_to_bytes(slot[:])[:18], encoded[18:]))
}

@(test)
test_qwen4_mtp_vk_reuses_submit_slot :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{allocator = context.allocator}
	if err := vk.vk_init(&state.ctx); err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped submit-slot reuse test: Vulkan unavailable (%v)", err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)

	bucket: u64
	cmd1, err1 := vk.cmd_begin_reuse(&state.ctx, &state.submit)
	if !testing.expect_value(t, err1, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, mtp_submit(&state, &cmd1, &bucket), Qwen4_Mtp_Vk_Error.None) {
		return
	}
	buf_handle := state.submit.buffer
	fence_handle := state.submit.fence
	testing.expect(t, buf_handle != nil && fence_handle != 0)
	testing.expect_value(t, state.submit.reuse_count, u64(1))

	cmd2, err2 := vk.cmd_begin_reuse(&state.ctx, &state.submit)
	if !testing.expect_value(t, err2, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, mtp_submit(&state, &cmd2, &bucket), Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect_value(t, state.submit.buffer, buf_handle)
	testing.expect_value(t, state.submit.fence, fence_handle)
	testing.expect_value(t, state.submit.reuse_count, u64(2))
	testing.expect_value(t, state.profile.fences, u64(2))
}

@(test)
test_qwen4_mtp_vk_reservation_requires_supported_geometry :: proc(t: ^testing.T) {
	weights: Qwen4_Mtp_Weights
	bytes, err := qwen4_mtp_vk_shared_reserve_bytes(&weights, 1024)
	testing.expect_value(t, err, Qwen4_Mtp_Vk_Error.Unsupported_Weights)
	testing.expect_value(t, bytes, u64(0))
	_, err = qwen4_mtp_vk_shared_reserve_bytes(&weights, 0)
	testing.expect_value(t, err, Qwen4_Mtp_Vk_Error.Invalid_Argument)
}

@(test)
test_qwen4_mtp_gpu_f32_experts :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{width = 2048, ff = 256, experts = 256}
	bank := qwen4_mtp_gpu_bank_layout(dims, {.F32, .F32, .F32}, 64, 32<<20)
	testing.expect_value(t, bank.count, 5)
	testing.expect_value(t, bank.bytes, u64(30<<20))
	mixed := qwen4_mtp_gpu_bank_layout(dims, {.F32, .Q4_K, .F32}, 1, 0)
	testing.expect_value(t, mixed.matrix_bytes, [3]u64{2<<20, 294_912, 2<<20})
	for projection in 0 ..< 3 {
		rows := dims.width if projection == 2 else dims.ff
		cols := dims.ff if projection == 2 else dims.width
		params, plan, ok := qwen4_mtp_gpu_project_plan(.F32, rows, cols, projection, 3, {512, 3, 1})
		testing.expect(t, ok)
		testing.expect_value(t, params.lanes_per_row_log2, u32(6))
		testing.expect_value(t, params.table_base, u32(projection*3))
		testing.expect_value(t, params.act_stride, u32(cols if projection == 2 else 0))
		testing.expect_value(t, params.out_stride, u32(rows))
		testing.expect_value(t, plan.groups, [3]u32{u32(rows/4), 3, 1})
	}
}

@(test)
test_qwen4_mtp_gpu_bank_and_heat :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{width = 2048, ff = 512, experts = 256}
	q4_bytes := u64(589_824)
	q5_bytes := u64(720_896)
	mixed := [3]tensor.DType{.Q4_K, .Q5_K, .Q4_K}
	stride := 2*q4_bytes + q5_bytes
	bank := qwen4_mtp_gpu_bank_layout(dims, mixed, 64, 32<<20)
	testing.expect_value(t, bank.count, int((32<<20)/stride))
	testing.expect_value(t, bank.matrix_bytes, [3]u64{q4_bytes, q5_bytes, q4_bytes})
	testing.expect_value(t, bank.stride, stride)
	testing.expect_value(t, bank.bytes, u64(bank.count)*stride)
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, mixed, 64, stride-1).count, 0)
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, {.Q4_K, .Q4_K, .Q4_K}, 64, 0).bytes, u64(108<<20))
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, {.Q5_K, .Q5_K, .Q5_K}, 64, 0).bytes, u64(132<<20))
	formats := [3]tensor.DType{.IQ3_XXS, .Q8_0, .Q6_K}
	other := qwen4_mtp_gpu_bank_layout(dims, formats, 1, 0)
	testing.expect_value(t, other.count, 1)
	for dtype, index in formats {
		cols := dims.ff if index == 2 else dims.width
		rows := dims.width if index == 2 else dims.ff
		testing.expect_value(t, other.matrix_bytes[index], u64(qwen4_vk_hybrid_weight_row_bytes(dtype, cols))*u64(rows))
	}

	router := [?]f32{1, 1, 2, 2, 3, 3}
	view := Tensor_View{rows = 3, cols = 2, dtype = .F32, data = mem.slice_to_bytes(router[:])}
	row: [2]f32
	scores: [3]f32
	qwen4_mtp_gpu_rank(view, row[:], scores[:], nil)
	testing.expect(t, scores[2] > scores[1] && scores[1] > scores[0])
	qwen4_mtp_gpu_rank(view, row[:], scores[:], []f32{4, 0, 0})
	top, err := residency_profile_top_experts(scores[:], 1, 3, 2)
	if !testing.expect_value(t, err, Residency_Profile_Error.None) {
		return
	}
	defer delete(top)
	if testing.expect_value(t, len(top), 2) {
		testing.expect_value(t, top[0].expert, 0)
		testing.expect_value(t, top[1].expert, 2)
	}
}

@(test)
test_qwen4_mtp_gpu_q4_projection_parity :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{allocator = context.allocator}
	if err := vk.vk_init(&state.ctx); err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped: Vulkan unavailable (%v)", err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)
	state.owned = make([dynamic]vk.Buffer, 0, 16)
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, 8)
	state.arena, state.vk_error = vk.descriptor_arena_create(&state.ctx, 8, 32)
	if !testing.expect_value(t, state.vk_error, vk.Vk_Error.None) {
		return
	}
	state.gpu.active = 2
	state.gpu.project_dtypes = {.Q4_K, .Q4_K, .Q4_K}
	pipeline_err := qwen4_mtp_vk_load_pipelines(&state)
	if state.vk_error == .Shader_Not_Found {
		fmt.printfln("[qwen4-mtp-vk] skipped: build shaders with mise run shaders")
		return
	}
	if !testing.expect_value(t, pipeline_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}

	ROWS :: 7
	COLS :: 2*quant.QK_K
	ROW_BLOCKS :: COLS/quant.QK_K
	MATRIX_BLOCKS :: ROWS*ROW_BLOCKS
	MATRIX_BYTES :: MATRIX_BLOCKS*size_of(quant.Block_Q4_K)
	bank: [6*MATRIX_BLOCKS]quant.Block_Q4_K
	for &block, index in bank {
		block.d = 0x2400 + u16(index)
		block.dmin = 0x2000 + u16(index)
		for &scale, channel in block.scales {
			scale = u8(3*channel+11*index)
		}
		for &value, channel in block.qs {
			value = u8(channel*17+index)
		}
	}
	input: [2*COLS]f32
	qwen4_mtp_vk_test_inputs(input[:], 101)
	input[0] = 1
	router: [4*COLS]f32
	router[0], router[COLS], router[2*COLS], router[3*COLS] = 0.5, 4.0, 1.5, -0.125
	resident := [3]u32{0, max(u32), 1}
	state.dims = {width = COLS, experts = len(resident)}
	gpu := &state.gpu
	gpu.bank.matrix_bytes = {MATRIX_BYTES, MATRIX_BYTES, MATRIX_BYTES}
	mtp_alloc(&state, &state.bufs.staging, 16<<10, .Staging)
	mtp_upload(&state, &gpu.experts, mem.slice_to_bytes(bank[:]))
	mtp_upload(&state, &gpu.act, mem.slice_to_bytes(input[:]))
	mtp_upload(&state, &gpu.resident, mem.slice_to_bytes(resident[:]))
	mtp_upload(&state, &state.bufs.router, mem.slice_to_bytes(router[:]))
	mtp_upload(&state, &state.bufs.mixed_ffn, mem.slice_to_bytes(input[:COLS]))
	mtp_alloc(&state, &state.bufs.router_logits, 4*size_of(f32), .Device_Local)
	mtp_alloc(&state, &state.bufs.gate_scalar, size_of(f32), .Readback)
	mtp_alloc(&state, &gpu.entries, 6*size_of(Qwen4_Vk_Hybrid_Batched_Entry), .Device_Local)
	mtp_alloc(&state, &gpu.heat_buffer, 4*size_of(u32), .Device_Local)
	mtp_alloc(&state, &gpu.weights, 2*size_of(f32), .Readback)
	mtp_alloc(&state, &gpu.outputs, 2*ROWS*size_of(f32), .Readback)
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	cmd, cmd_err := vk.cmd_begin_reuse(&state.ctx, &state.submit)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return
	}
	qwen4_mtp_gpu_record_route(&state, &cmd)
	qwen4_mtp_gpu_project(&state, &cmd, gpu.act, gpu.outputs, ROWS, COLS, 2)
	vk.cmd_barrier_host_read(&cmd)
	elapsed: u64
	if !testing.expect_value(t, mtp_submit(&state, &cmd, &elapsed), Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect_value(t, mtp_host_f32(state.bufs.gate_scalar, 1)[0], f32(-0.125))
	route_weights := mtp_host_f32(gpu.weights, 2)
	testing.expect(t, math.abs(route_weights[0]-1/(1+math.exp_f32(-1))) <= 1e-6)
	testing.expect(t, math.abs(route_weights[0]+route_weights[1]-1) <= 1e-6)
	result := mtp_host_f32(gpu.outputs, 2*ROWS)
	slot_offsets := [2]int{5*MATRIX_BLOCKS, 2*MATRIX_BLOCKS}
	for offset, slot in slot_offsets {
		input_f64: [COLS]f64
		for value, channel in input[slot*COLS:][:COLS] {
			input_f64[channel] = f64(value)
		}
		expected: [ROWS]f64
		mtp_ref_gemv(expected[:], mem.slice_to_bytes(bank[offset:][:MATRIX_BLOCKS]), .Q4_K, 0, ROWS, COLS, input_f64[:])
		for value, row in expected {
			actual := f64(result[slot*ROWS+row])
			testing.expectf(t, math.abs(actual-value) <= 2e-5*max(1, math.abs(value)),
				"slot %d row %d: GPU %.8f vs CPU %.8f", slot, row, actual, value)
		}
	}
}

// The batched MTP KV prefill used to bind a fresh slice of index_keys for every
// chunk, which filled the 160-set static cache after the 8192-token prompt plus
// the draft's other sets. A long prefill (more than 160 chunk starts) must now
// reuse one whole-buffer descriptor set for the cache-offset GEMM, keep that
// set across rewind, max-length draft offsets and a second session, and write
// each chunk at its pushed output_offset.
@(test)
test_qwen4_mtp_vk_prefill_descriptors_are_position_independent :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{allocator = context.allocator}
	if err := vk.vk_init(&state.ctx); err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped descriptor regression: Vulkan unavailable (%v)", err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)

	shader, shader_err := vk.load_shader("gemm_bf16.spv", state.allocator, &state.ctx)
	if shader_err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped descriptor regression: gemm_bf16.spv unavailable (%v)", shader_err)
		return
	}
	pipeline, pipeline_err := vk.create_compute_pipeline(&state.ctx, shader, 3, size_of(vk.Gemm_Params))
	vk.destroy_shader(&shader, state.allocator)
	if !testing.expect_value(t, pipeline_err, vk.Vk_Error.None) {
		return
	}
	state.kv_batch.gemm[int(tensor.DType.BF16)] = pipeline
	state.owned = make([dynamic]vk.Buffer, 0, 4)
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, QWEN4_MTP_VK_MAX_SETS)
	arena, arena_err := vk.descriptor_arena_create(
		&state.ctx,
		QWEN4_MTP_VK_MAX_SETS,
		QWEN4_MTP_VK_MAX_SETS*QWEN4_MTP_VK_MAX_BINDINGS,
	)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	state.arena = arena

	ROWS :: 4
	COLS :: 32
	CHUNK_ROWS :: QWEN4_MTP_KV_PREFILL_ROWS
	PREFILL_TOKENS :: (QWEN4_MTP_VK_MAX_SETS + 2)*CHUNK_ROWS - 1
	weights := make([]u16, ROWS*COLS)
	defer delete(weights)
	for &value, index in weights {
		value = quant.f32_to_bf16(f32((index*7%13)-6)/16.0)
	}
	activation := make([]f32, CHUNK_ROWS*COLS)
	defer delete(activation)
	for &value, index in activation {
		col := index % COLS
		value = f32((col*13+5)%17-8)/32.0
	}
	want: [ROWS]f32
	for row in 0 ..< ROWS {
		sum: f32
		for col in 0 ..< COLS {
			sum += quant.bf16_to_f32(weights[row*COLS+col])*activation[col]
		}
		want[row] = sum
	}

	weight_buf, act_buf, out_buf: vk.Buffer
	mtp_alloc(&state, &weight_buf, u64(len(weights)*size_of(u16)), .Device_Local)
	mtp_alloc(&state, &act_buf, u64(len(activation)*size_of(f32)), .Device_Local)
	output_values := make([]f32, PREFILL_TOKENS*ROWS)
	defer delete(output_values)
	for &value in output_values {
		value = -7.25
	}
	mtp_alloc(&state, &out_buf, u64(len(output_values)*size_of(f32)), .Device_Local)
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, vk.upload_bytes(&state.ctx, &weight_buf, slice.to_bytes(weights)), vk.Vk_Error.None) ||
	   !testing.expect_value(t, vk.upload_bytes(&state.ctx, &act_buf, slice.to_bytes(activation)), vk.Vk_Error.None) ||
	   !testing.expect_value(t, vk.upload_bytes(&state.ctx, &out_buf, slice.to_bytes(output_values)), vk.Vk_Error.None) {
		return
	}

	command, cmd_err := vk.cmd_begin(&state.ctx)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return
	}
	pos := 0
	chunks := 0
	for pos < PREFILL_TOKENS {
		count := min(CHUNK_ROWS, PREFILL_TOKENS-pos)
		mtp_gemm(&state, &command, .BF16, mtp_whole(weight_buf), mtp_whole(act_buf), mtp_whole(out_buf), ROWS, COLS, count, pos)
		if state.err != .None {
			break
		}
		pos += count
		chunks += 1
	}
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		vk.cmd_cancel(&command)
		return
	}
	testing.expect_value(t, chunks, QWEN4_MTP_VK_MAX_SETS+2)
	testing.expect_value(t, len(state.sets), 1)
	if !testing.expect_value(t, vk.cmd_end_and_submit(&command), vk.Vk_Error.None) {
		return
	}

	got := make([]f32, len(output_values))
	defer delete(got)
	if !testing.expect_value(t, vk.download_bytes(&state.ctx, &out_buf, slice.to_bytes(got)), vk.Vk_Error.None) {
		return
	}
	mismatches := 0
	for token in 0 ..< PREFILL_TOKENS {
		for row in 0 ..< ROWS {
			actual := got[token*ROWS+row]
			if math.abs(actual-want[row]) > 1e-4*max(1, math.abs(want[row])) {
				if mismatches < 4 {
					fmt.printfln(
						"[qwen4-mtp-vk] prefill offset mismatch token=%d row=%d got=%v want=%v",
						token, row, actual, want[row],
					)
				}
				mismatches += 1
			}
		}
	}
	testing.expectf(t, mismatches == 0, "%d shifted prefill outputs differ", mismatches)

	// Reuse the live cache for a rewind/reset pass with max-length draft
	// offsets: this must neither allocate new sets nor mutate old ones.
	sets_before := len(state.sets)
	replay, replay_err := vk.cmd_begin(&state.ctx)
	if !testing.expect_value(t, replay_err, vk.Vk_Error.None) {
		return
	}
	qwen4_mtp_vk_reset(&state)
	draft_base := PREFILL_TOKENS - QWEN4_VK_SPEC_MAX_DRAFT_MTP - 1
	for step in 0 ..< QWEN4_VK_SPEC_MAX_DRAFT_MTP {
		mtp_gemm(&state, &replay, .BF16, mtp_whole(weight_buf), mtp_whole(act_buf), mtp_whole(out_buf), ROWS, COLS, 1, draft_base+1+step)
	}
	mtp_gemm(&state, &replay, .BF16, mtp_whole(weight_buf), mtp_whole(act_buf), mtp_whole(out_buf), ROWS, COLS, 1, draft_base+1)
	mtp_gemm(&state, &replay, .BF16, mtp_whole(weight_buf), mtp_whole(act_buf), mtp_whole(out_buf), ROWS, COLS, 63, CHUNK_ROWS)
	mtp_gemm(&state, &replay, .BF16, mtp_whole(weight_buf), mtp_whole(act_buf), mtp_whole(out_buf), ROWS, COLS, 17, PREFILL_TOKENS-17)
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		vk.cmd_cancel(&replay)
		return
	}
	testing.expect_value(t, len(state.sets), sets_before)
	testing.expect_value(t, vk.cmd_end_and_submit(&replay), vk.Vk_Error.None)
}

@(test)
test_qwen4_mtp_vk_descriptor_cache_limit_error :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{}
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, QWEN4_MTP_VK_MAX_SETS)
	defer delete(state.sets)
	for _ in 0 ..< QWEN4_MTP_VK_MAX_SETS {
		append(&state.sets, Qwen4_Mtp_Vk_Set{})
	}
	pipe := vk.Compute_Pipeline{bindings = 1}
	binds := [1]Qwen4_Mtp_Vk_Bind{{buffer = vulkan.Buffer(1), range = 16}}
	_ = mtp_bind_set(&state, &pipe, binds[:])
	testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.Descriptor_Cache_Full)
	testing.expect_value(t, state.vk_error, vk.Vk_Error.None)
	testing.expect_value(t, qwen4_mtp_vk_error_string(.Descriptor_Cache_Full), "MTP descriptor set cache capacity exhausted")
}

// Real-model tests load the observed Qwen4 GGUF. Each one returns without
// failing when the file is absent, so the suite runs on machines without the
// model. Parity thresholds follow the MTP Vulkan contract.
// QWEN4_MTP_VK_TEST_MIN_COSINE is the GPU-vs-CPU parity floor. The CPU
// reference (`qwen4_mtp_forward_step`) quantizes activations to Q8_K inside
// `cpu.mat_vec`, while the GPU kernels run exact FP32 math, so the two agree
// to about 0.999, not to 1. The GPU path is itself exact against an
// f64-accumulated reference with exact dequantized weights, which the
// exactness test below holds to QWEN4_MTP_VK_TEST_EXACT_COSINE; the gap here
// is the CPU reference's activation quantization, not GPU error, and no Q8_K
// emulation is added to chase it. When that Q8_K gap crosses a near-tie at the
// 8th top-k router boundary (1/8 flipped experts while pre-MoE `mixed_ffn`
// still clears QWEN4_MTP_VK_TEST_MIN_COSINE), post-MoE cosine drops slightly;
// the flip floors below bound that case without loosening exact-route steps.
@(private)
QWEN4_MTP_VK_TEST_MIN_COSINE :: 0.9985

@(private)
QWEN4_MTP_VK_TEST_FLIP_LOGIT_COSINE :: 0.99

@(private)
QWEN4_MTP_VK_TEST_FLIP_H_COSINE :: 0.995

@(private)
QWEN4_MTP_VK_TEST_EXACT_COSINE :: 0.999999

@(private)
QWEN4_MTP_VK_TEST_SHORTLIST_TOLERANCE :: 1e-5

// The rewind replay repeats the same inputs into the same cache slots with
// the same kernels, so it is bit-identical and the tolerance is exactly zero.
@(private)
QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE :: 0.0

@(private)
QWEN4_MTP_VK_TEST_STEPS :: 3

@(private)
QWEN4_MTP_VK_TEST_POOL_THREADS :: 8

@(private)
Qwen4_Mtp_Vk_Test_Model :: struct {
	file:  ^gguf.File,
	trunk: Qwen4_Weights,
	mtp:   Qwen4_Mtp_Weights,
	loaded: bool,
}

@(private)
qwen4_mtp_vk_test_open :: proc(t: ^testing.T, model: ^Qwen4_Mtp_Vk_Test_Model) -> bool {
	path := qwen4_mtp_vk_test_model_path()
	ngram := qwen4_mtp_vk_test_ngram_path()
	file: ^gguf.File
	open_err: gguf.Error
	if ngram == "" {
		file, open_err = gguf.open(path, .Auto)
	} else {
		file, open_err = gguf.open_split_with_companion(path, ngram, QWEN4_PLE_TABLE_NAME, .Auto)
	}
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return false
	}
	model.file = file
	trunk, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load trunk weights: %s", qwen4_error_string(load_err)) {
		gguf.close(file)
		return false
	}
	model.trunk = trunk
	mtp, mtp_err := qwen4_mtp_weights_load(file, trunk.cfg)
	if !testing.expectf(t, mtp_err == .None, "load blk.40 MTP weights: %s", qwen4_error_string(mtp_err)) {
		qwen4_weights_destroy(&model.trunk)
		gguf.close(file)
		return false
	}
	model.mtp = mtp
	model.loaded = true
	return true
}

@(private)
qwen4_mtp_vk_test_close :: proc(model: ^Qwen4_Mtp_Vk_Test_Model) {
	if !model.loaded {
		return
	}
	qwen4_mtp_weights_destroy(&model.mtp)
	qwen4_weights_destroy(&model.trunk)
	gguf.close(model.file)
	model^ = {}
}

@(private)
qwen4_mtp_vk_test_model_path :: proc() -> string {
	path := os.get_env("TERNSHIFT_TEST_QWEN4_MTP_MODEL", context.temp_allocator)
	return path if path != "" else modeldir.path(.Qwen4)
}

@(private)
qwen4_mtp_vk_test_ngram_path :: proc() -> string {
	path := os.get_env("TERNSHIFT_TEST_QWEN4_MTP_NGRAM", context.temp_allocator)
	return path if path != "" else modeldir.path(.Qwen4_Ngram)
}

@(private)
qwen4_mtp_vk_test_model_present :: proc(t: ^testing.T) -> bool {
	path := qwen4_mtp_vk_test_model_path()
	if !os.exists(path) {
		fmt.printfln("[qwen4-mtp-vk] skipped: model not found at %s", path)
		return false
	}
	ngram := qwen4_mtp_vk_test_ngram_path()
	if ngram != "" && !os.exists(ngram) {
		fmt.printfln("[qwen4-mtp-vk] skipped: ngram companion not found at %s", ngram)
		return false
	}
	return true
}

// qwen4_mtp_vk_test_inputs fills a deterministic trunk state in [-1, 1) and
// returns a pseudo-random seed for the next call. The values are not a trunk
// output, but they exercise the same arithmetic on every stream.
@(private)
qwen4_mtp_vk_test_inputs :: proc(values: []f32, seed: u32) -> u32 {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = f32(state>>8)/f32(1<<23) - 1
	}
	return state
}

@(private)
qwen4_mtp_vk_cosine :: proc(a, b: []f32) -> f64 {
	dot, norm_a, norm_b := f64(0), f64(0), f64(0)
	for index in 0 ..< len(a) {
		x := f64(a[index])
		y := f64(b[index])
		dot += x * y
		norm_a += x * x
		norm_b += y * y
	}
	if norm_a == 0 || norm_b == 0 {
		return 0
	}
	return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
}

@(private)
qwen4_mtp_vk_max_abs_diff :: proc(a, b: []f32) -> f64 {
	worst := f64(0)
	for index in 0 ..< len(a) {
		worst = max(worst, math.abs(f64(a[index]) - f64(b[index])))
	}
	return worst
}

@(private)
qwen4_mtp_vk_cache_bytes :: proc(state: ^Qwen4_Mtp_Vk_State) -> u64 {
	b := &state.bufs
	return b.k_cache.size + b.v_cache.size + b.index_keys.size + b.pool_keys.size + b.pool_scores.size + b.token_list.size
}

@(private)
qwen4_mtp_vk_vram_excluding_output :: proc(state: ^Qwen4_Mtp_Vk_State) -> u64 {
	total := state.vram_device_bytes
	if state.output_owned {
		total -= state.bufs.output.size
	}
	return total
}

// qwen4_mtp_vk_test_embedding fills `dst` with the trunk token embedding.
@(private)
qwen4_mtp_vk_test_embedding :: proc(model: ^Qwen4_Mtp_Vk_Test_Model, token: i32, dst: []f32) {
	cpu.embed_row(model.trunk.token_embd.data, model.trunk.token_embd.dtype, int(token), model.trunk.cfg.embedding_length, dst)
}

@(test)
qwen4_mtp_vk_shortlist_builder :: proc(t: ^testing.T) {
	ids := [4]u32{}
	recent := [5]i32{5, 3, 5, -1, 300}
	count := qwen4_mtp_vk_build_shortlist(ids[:], recent[:], 10)
	testing.expect_value(t, count, 4)
	testing.expect_value(t, ids, [4]u32{5, 3, 0, 1})

	empty := qwen4_mtp_vk_build_shortlist(ids[:0], recent[:], 10)
	testing.expect_value(t, empty, 0)

	short := [3]u32{}
	count = qwen4_mtp_vk_build_shortlist(short[:], nil, 2)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, short[0], u32(0))
	testing.expect_value(t, short[1], u32(1))
}

// The MTP shortlist runs the indexed GEMV of the output.weight format, so every
// LM-head format the full head accepts, not just Q6_K, must have one built.
@(test)
qwen4_mtp_vk_shortlist_shader_per_format :: proc(t: ^testing.T) {
	cases := [?]struct {
		dtype: tensor.DType,
		name:  string,
	}{
		{.Q6_K, "gemv_indexed_q6_k.spv"},
		{.Q5_K, "gemv_indexed_q5_k.spv"},
		{.Q8_0, "gemv_indexed_q8_0.spv"},
		{.Q4_K, "gemv_indexed_q4_k.spv"},
		{.BF16, "gemv_indexed_bf16.spv"},
	}
	for c in cases {
		name := qwen4_mtp_vk_shortlist_shader(c.dtype)
		testing.expect_value(t, name, c.name)
		shader, err := vk.load_shader(name)
		testing.expectf(t, err == .None && len(shader.words) > 0, "%s: %v", name, err)
		vk.destroy_shader(&shader)
	}
}

@(test)
test_qwen4_vk_spec_align_mtp_prefill :: proc(t: ^testing.T) {
	spec: Qwen4_Vk_Spec_State
	state: Qwen4_State
	// An inactive drafter needs no alignment.
	testing.expect(t, qwen4_vk_spec_align_mtp_prefill(&spec, 5))
	spec.state = &state
	spec.mtp_ready = true
	spec.mtp.ready = true
	spec.mtp.gpu.active = 1
	spec.mtp.capacity = 16
	spec.mtp.pos = 10

	// Restoring an earlier prompt only moves the cursor backwards, preserving
	// the prefix rows written by that prompt's prefill.
	testing.expect(t, qwen4_vk_spec_align_mtp_prefill(&spec, 5))
	testing.expect_value(t, spec.mtp.pos, 5)
	testing.expect(t, !qwen4_vk_spec_align_mtp_prefill(&spec, 6))
	testing.expect_value(t, spec.mtp.pos, 5)

	// A skipped MTP cache is already excluded from prefill.
	spec.mtp.prefill_skipped = true
	testing.expect(t, qwen4_vk_spec_align_mtp_prefill(&spec, 1))
	testing.expect_value(t, spec.mtp.pos, 5)
}

@(test)
qwen4_mtp_vk_init_rejects_nil_arguments :: proc(t: ^testing.T) {
	state: Qwen4_Mtp_Vk_State
	testing.expect_value(t, qwen4_mtp_vk_init(&state, nil, 4, nil), Qwen4_Mtp_Vk_Error.Invalid_Argument)
	testing.expect_value(t, qwen4_mtp_vk_rewind(&state, 0), false)
	testing.expect_value(t, state.ready, false)
	qwen4_mtp_vk_destroy(&state)
}

// qwen4_mtp_vk_test_state_init opens the real model and builds a GPU drafter.
// It returns false, after logging, when the drafter cannot be created.
@(private)
qwen4_mtp_vk_test_state_init :: proc(
	t: ^testing.T,
	model: ^Qwen4_Mtp_Vk_Test_Model,
	state: ^Qwen4_Mtp_Vk_State,
	pool: ^tensor.Thread_Pool,
	max_seq: int,
	options := Qwen4_Mtp_Vk_Options{},
) -> bool {
	err := qwen4_mtp_vk_init(state, &model.mtp, max_seq, pool, options)
	return testing.expectf(t, err == .None, "MTP Vulkan init: %s (vk=%v)", qwen4_mtp_vk_error_string(err), state.vk_error)
}

@(test)
qwen4_mtp_vk_q8_gpu_router :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	if model.mtp.block.nextn_eh_proj.dtype != .Q5_K {
		fmt.printfln("[qwen4-mtp-vk] skipped: legacy Q8_0 router requires the Q5_K drafter")
		return
	}
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, nil, 4, {router_mode = .Q8_0_GPU}) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)
	testing.expect_value(t, len(gpu.router_quantized.blocks), 0)
	testing.expect_value(t, gpu.router_mode, Qwen4_Router_Mode.Q8_0_GPU)

	h_trunk := make([]f32, gpu.dims.hidden)
	defer delete(h_trunk)
	embedding := make([]f32, gpu.dims.width)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	qwen4_mtp_vk_test_embedding(&model, 1, embedding)
	_, step_err := qwen4_mtp_vk_forward_step(&gpu, nil, h_trunk, embedding)
	if !testing.expect_value(t, step_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	sum: f32
	for expert, slot in gpu.route_ids[:gpu.dims.top_k_experts] {
		testing.expect(t, 0 <= expert && int(expert) < gpu.dims.experts)
		for previous in gpu.route_ids[:slot] {
			testing.expect(t, previous != expert)
		}
		sum += gpu.route_weights[slot]
	}
	testing.expect(t, math.abs(sum - 1) <= 1.0e-5)
}

@(private)
qwen4_mtp_vk_route_flips :: proc(a: []int, b: []i32) -> int {
	flips := 0
	for id in a {
		if !slice.contains(b, i32(id)) {
			flips += 1
		}
	}
	return flips
}

@(test)
qwen4_mtp_vk_full_vocab_parity :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	max_seq := 8
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, max_seq) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	cpu_state, cpu_err := qwen4_mtp_state_init(&model.mtp, max_seq)
	if !testing.expectf(t, cpu_err == .None, "CPU MTP state init: %s", qwen4_error_string(cpu_err)) {
		return
	}
	defer qwen4_mtp_state_destroy(&cpu_state)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, hidden); scratch_err != nil {
		testing.expect(t, false, "CPU scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)

	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	cpu_logits_copy := make([]f32, model.trunk.cfg.vocab_size)
	cpu_h_copy := make([]f32, hidden)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(cpu_logits_copy)
	defer delete(cpu_h_copy)

	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	token := i32(1)
	top_k := gpu.dims.top_k_experts
	for step in 0 ..< QWEN4_MTP_VK_TEST_STEPS {
		qwen4_mtp_vk_test_embedding(&model, token, embedding)
		cpu_result, valid := qwen4_mtp_forward_step(&model.mtp, &cpu_state, &scratch, &pool, h_trunk, embedding)
		if !testing.expect(t, valid) {
			return
		}
		copy(cpu_logits_copy, cpu_result.logits)
		copy(cpu_h_copy, cpu_result.h_nextn)
		cpu_token := cpu_result.draft_token

		gpu_result, gpu_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
		if !testing.expectf(t, gpu_err == .None, "step %d: GPU forward failed: %s", step, qwen4_mtp_vk_error_string(gpu_err)) {
			return
		}
		mixed_cos := qwen4_mtp_vk_cosine(cpu_state.inner.scratch.mixed[:width], qwen4_mtp_vk_host_mixed(&gpu))
		logit_cos := qwen4_mtp_vk_cosine(cpu_logits_copy, gpu_result.logits)
		h_cos := qwen4_mtp_vk_cosine(cpu_h_copy, gpu_result.h_nextn)
		flips := qwen4_mtp_vk_route_flips(cpu_state.inner.scratch.experts[:top_k], gpu.route_ids[:top_k])
		fmt.printf(
			"[qwen4-mtp-vk] parity step=%d mixed_cos=%.8f logit_cos=%.8f h_nextn_cos=%.8f route_flips=%d/%d logit_max_abs=%.3e cpu_token=%d gpu_token=%d\n",
			step,
			mixed_cos,
			logit_cos,
			h_cos,
			flips,
			top_k,
			qwen4_mtp_vk_max_abs_diff(cpu_logits_copy, gpu_result.logits),
			cpu_token,
			gpu_result.draft_token,
		)
		testing.expectf(t, mixed_cos >= QWEN4_MTP_VK_TEST_MIN_COSINE, "step %d: mixed_ffn cosine %.8f below %.4f", step, mixed_cos, QWEN4_MTP_VK_TEST_MIN_COSINE)
		testing.expectf(t, flips <= 1, "step %d: routed expert flips %d/%d exceeds 1", step, flips, top_k)
		min_logit_cos := QWEN4_MTP_VK_TEST_MIN_COSINE if flips == 0 else QWEN4_MTP_VK_TEST_FLIP_LOGIT_COSINE
		min_h_cos := QWEN4_MTP_VK_TEST_MIN_COSINE if flips == 0 else QWEN4_MTP_VK_TEST_FLIP_H_COSINE
		testing.expectf(t, logit_cos >= min_logit_cos, "step %d: logit cosine %.8f below %.4f (flips=%d)", step, logit_cos, min_logit_cos, flips)
		testing.expectf(t, h_cos >= min_h_cos, "step %d: h_nextn cosine %.8f below %.4f (flips=%d)", step, h_cos, min_h_cos, flips)
		testing.expectf(t, cpu_token == gpu_result.draft_token, "step %d: argmax CPU %d vs GPU %d", step, cpu_token, gpu_result.draft_token)
		// The GPU argmax from the mapped partials must equal the host scan of the same logits.
		host_index := qwen4_mtp_vk_argmax(gpu_result.logits)
		testing.expectf(t, gpu_result.argmax_index == host_index, "step %d: GPU argmax index %d vs host scan %d", step, gpu_result.argmax_index, host_index)
		testing.expectf(t, int(gpu_result.draft_token) == host_index, "step %d: GPU draft token %d vs host scan %d", step, gpu_result.draft_token, host_index)
		testing.expectf(t, gpu_result.argmax_value == gpu_result.logits[host_index], "step %d: GPU argmax value %.8f vs logit %.8f", step, gpu_result.argmax_value, gpu_result.logits[host_index])

		copy(h_trunk, cpu_h_copy)
		token = cpu_token
	}
}

// qwen4_mtp_vk_f64_exactness pins the GPU math itself, independent of the CPU
// reference and its Q8_K activation quantization: one step at position 0 is
// recomputed in f64 with exact dequantized weights and must agree with the
// GPU logits and residual to QWEN4_MTP_VK_TEST_EXACT_COSINE. At position 0 the
// attention softmax has a single cell, so the context is V gated by
// sigmoid(gate) and the indexer cannot affect the result. The routed experts
// are the one part of the step that does not run on the GPU: they stream on
// the host through the same Q8_K-quantizing `cpu.mat_vec` kernels as the CPU
// reference, by design, so the reference conditions on the GPU run's own host
// partial and pins everything the GPU computes (nextn fusion, the three HC
// pre-mixes, QSA attention, the shared expert, the combine, and both heads).
// The parity test above cross-checks the routed path end to end.
@(test)
qwen4_mtp_vk_f64_exactness :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 4) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	defer delete(h_trunk)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	qwen4_mtp_vk_test_embedding(&model, 1, embedding)

	result, err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
	if !testing.expectf(t, err == .None, "exactness step: %s", qwen4_mtp_vk_error_string(err)) {
		return
	}
	gpu_logits := make([]f32, vocab)
	gpu_h := make([]f32, hidden)
	defer delete(gpu_logits)
	defer delete(gpu_h)
	copy(gpu_logits, result.logits)
	copy(gpu_h, result.h_nextn)
	cpu_partial := make([]f32, width)
	defer delete(cpu_partial)
	copy(cpu_partial, mtp_host_f32(gpu.bufs.cpu_partial, width))

	ref_logits, ref_h := qwen4_mtp_vk_ref_step_pos0(&model, h_trunk, embedding, cpu_partial)
	defer delete(ref_logits)
	defer delete(ref_h)
	logit_cos := qwen4_mtp_vk_cosine(ref_logits, gpu_logits)
	h_cos := qwen4_mtp_vk_cosine(ref_h, gpu_h)
	fmt.printf("[qwen4-mtp-vk] f64 exactness logit_cos=%.8f h_nextn_cos=%.8f\n", logit_cos, h_cos)
	testing.expectf(t, logit_cos >= QWEN4_MTP_VK_TEST_EXACT_COSINE, "GPU logits vs f64 reference cosine %.8f below %.6f", logit_cos, QWEN4_MTP_VK_TEST_EXACT_COSINE)
	testing.expectf(t, h_cos >= QWEN4_MTP_VK_TEST_EXACT_COSINE, "GPU h_nextn vs f64 reference cosine %.8f below %.6f", h_cos, QWEN4_MTP_VK_TEST_EXACT_COSINE)
}

@(private)
mtp_ref_sigmoid :: proc(x: f64) -> f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

@(private)
mtp_ref_silu :: proc(x: f64) -> f64 {
	return x * mtp_ref_sigmoid(x)
}

@(private)
mtp_ref_f32 :: proc(view: Tensor_View) -> []f32 {
	values, _ := tensor_view_f32(view)
	return values
}

// mtp_ref_dot_q5k dequantizes one Q5_K row in f64 (the f16 scales and the
// integer codes are exact in f64, so every weight is exact) and dots it with
// `x`, mirroring `quant.dequantize_q5_k` term for term.
@(private)
mtp_ref_dot_q5k :: proc(row: []u8, x: []f64) -> f64 {
	sum := f64(0)
	for block_index := 0; block_index*size_of(quant.Block_Q5_K) < len(row); block_index += 1 {
		base := block_index*size_of(quant.Block_Q5_K)
		elem_base := block_index*quant.QK_K
		block := (^quant.Block_Q5_K)(raw_data(row[base:]))
		d := f64(quant.f16_to_f32(block.d))
		dmin := f64(quant.f16_to_f32(block.dmin))
		for chunk in 0 ..< 4 {
			scale0, min0 := quant.get_scale_min_k4(chunk*2, block.scales)
			scale1, min1 := quant.get_scale_min_k4(chunk*2+1, block.scales)
			qbase := chunk*32
			ybase := chunk*64
			high0 := u8(1) << u8(2*chunk)
			high1 := u8(2) << u8(2*chunk)
			for i in 0 ..< 32 {
				q := block.qs[qbase+i]
				high := block.qh[i]
				q0 := i32(q&0x0f)
				q1 := i32(q>>4)
				if high&high0 != 0 {
					q0 += 16
				}
				if high&high1 != 0 {
					q1 += 16
				}
				sum += (d*f64(scale0)*f64(q0) - dmin*f64(min0)) * x[elem_base+ybase+i]
				sum += (d*f64(scale1)*f64(q1) - dmin*f64(min1)) * x[elem_base+ybase+i+32]
			}
		}
	}
	return sum
}

// mtp_ref_dot_q6k is the Q6_K counterpart of mtp_ref_dot_q5k.
@(private)
mtp_ref_dot_q6k :: proc(row: []u8, x: []f64) -> f64 {
	sum := f64(0)
	for block_index := 0; block_index*size_of(quant.Block_Q6_K) < len(row); block_index += 1 {
		base := block_index*size_of(quant.Block_Q6_K)
		elem_base := block_index*quant.QK_K
		block := (^quant.Block_Q6_K)(raw_data(row[base:]))
		d := f64(quant.f16_to_f32(block.d))
		for half in 0 ..< 2 {
			qlbase := half*64
			qhbase := half*32
			scbase := half*8
			ybase := half*128
			for l in 0 ..< 32 {
				is := l/16
				ql0 := block.ql[qlbase+l]
				ql1 := block.ql[qlbase+l+32]
				qh := block.qh[qhbase+l]
				q1 := i32((ql0&0x0f)|((qh&0x03)<<4)) - 32
				q2 := i32((ql1&0x0f)|(((qh>>2)&0x03)<<4)) - 32
				q3 := i32((ql0>>4)|(((qh>>4)&0x03)<<4)) - 32
				q4 := i32((ql1>>4)|(((qh>>6)&0x03)<<4)) - 32
				sum += d*f64(block.scales[scbase+is])*f64(q1) * x[elem_base+ybase+l]
				sum += d*f64(block.scales[scbase+is+2])*f64(q2) * x[elem_base+ybase+l+32]
				sum += d*f64(block.scales[scbase+is+4])*f64(q3) * x[elem_base+ybase+l+64]
				sum += d*f64(block.scales[scbase+is+6])*f64(q4) * x[elem_base+ybase+l+96]
			}
		}
	}
	return sum
}

// mtp_ref_gemv writes `rows` f64 dot products of the Q5_K or Q6_K weight rows
// starting at `row_start` against `x` into `dst`.
@(private)
mtp_ref_gemv :: proc(dst: []f64, bytes: []u8, dtype: tensor.DType, row_start, rows, cols: int, x: []f64) {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	for r in 0 ..< rows {
		row := bytes[(row_start+r)*row_bytes:][:row_bytes]
		#partial switch dtype {
		case .Q6_K:
			dst[r] = mtp_ref_dot_q6k(row, x)
		case .Q5_K:
			dst[r] = mtp_ref_dot_q5k(row, x)
		case .Q4_K:
			dst[r] = 0
			for block, block_index in mem.slice_data_cast([]quant.Block_Q4_K, row) {
				for weight, channel in quant.dequantize_q4_k(block) {
					dst[r] += f64(weight)*x[block_index*quant.QK_K+channel]
				}
			}
		case:
			unreachable()
		}
	}
}

@(private)
mtp_ref_rms_norm :: proc(dst, src: []f64, weight: []f32, eps: f64) {
	squares := f64(0)
	for value in src {
		squares += value*value
	}
	inv_rms := 1.0 / math.sqrt(squares/f64(len(src)) + eps)
	for value, index in src {
		dst[index] = value * inv_rms * f64(weight[index])
	}
}

// mtp_ref_hc_mix mirrors `cpu.qwen4_hc_mix` in f64: per-stream RMSNorm, the
// down projection divided by `streams` with SwiGLU on the low-rank part, the
// up gate, and the sigmoid stream mix. A nil `inject` (the head mixer) writes
// no injection logits.
@(private)
mtp_ref_hc_mix :: proc(mixed, inject, res: []f64, norm: []f32, down, up: Tensor_View, width, streams, low_rank: int, eps: f64) {
	flat := streams*width
	normed := make([]f64, flat)
	defer delete(normed)
	for stream in 0 ..< streams {
		mtp_ref_rms_norm(normed[stream*width:][:width], res[stream*width:][:width], norm[stream*width:][:width], eps)
	}
	proj := make([]f64, down.rows)
	defer delete(proj)
	mtp_ref_gemv(proj, down.data, down.dtype, 0, down.rows, flat, normed)
	for index in 0 ..< down.rows {
		proj[index] /= f64(streams)
	}
	for index in 0 ..< low_rank {
		proj[index] = mtp_ref_silu(proj[index])
	}
	if len(inject) > 0 {
		for stream in 0 ..< streams {
			inject[stream] = proj[low_rank+stream]
		}
	}
	gate := make([]f64, flat)
	defer delete(gate)
	mtp_ref_gemv(gate, up.data, up.dtype, 0, flat, low_rank, proj)
	for channel in 0 ..< width {
		acc := f64(0)
		for stream in 0 ..< streams {
			index := stream*width + channel
			acc += normed[index] * mtp_ref_sigmoid(gate[index])
		}
		mixed[channel] = acc / f64(streams)
	}
}

@(private)
mtp_ref_inject :: proc(res, out, inject: []f64, streams, width: int) {
	for stream in 0 ..< streams {
		weight := 2.0 * mtp_ref_sigmoid(inject[stream])
		base := stream*width
		for channel in 0 ..< width {
			res[base+channel] += out[channel] * weight
		}
	}
}

// qwen4_mtp_vk_ref_step_pos0 recomputes one position-0 draft step of blk.40
// end to end in f64 and returns the logits and residual as f32 for comparison.
// `cpu_partial` is the routed-expert sum the host kernels produced for this
// step: those kernels quantize activations to Q8_K by design (see the
// exactness test), so their output is taken as given and every GPU-computed
// stage around it is recomputed exactly.
@(private)
qwen4_mtp_vk_ref_step_pos0 :: proc(
	model: ^Qwen4_Mtp_Vk_Test_Model,
	h_trunk, embedding: []f32,
	cpu_partial: []f32,
) -> (logits, h: []f32) {
	cfg := model.mtp.cfg
	block := &model.mtp.block
	width := cfg.embedding_length
	streams := cfg.hc_count
	hidden := streams*width
	low_rank := cfg.hc_low_rank
	eps := f64(cfg.rms_epsilon)
	shared_ff := cfg.shared_ff_len
	head_dim := cfg.key_length
	n_heads := cfg.head_count
	n_kv := cfg.head_count_kv

	h64 := make([]f64, hidden)
	defer delete(h64)
	for value, index in h_trunk {
		h64[index] = f64(value)
	}
	e64 := make([]f64, width)
	defer delete(e64)
	for value, index in embedding {
		e64[index] = f64(value)
	}

	res := make([]f64, hidden)
	defer delete(res)
	h_normed := make([]f64, hidden)
	defer delete(h_normed)
	joined := make([]f64, 2*width)
	defer delete(joined)
	mtp_ref_rms_norm(joined[:width], e64, mtp_ref_f32(block.nextn_enorm), eps)
	mtp_ref_rms_norm(h_normed, h64, mtp_ref_f32(block.nextn_hnorm), eps)
	for stream in 0 ..< streams {
		copy(joined[width:], h_normed[stream*width:][:width])
		mtp_ref_gemv(res[stream*width:][:width], block.nextn_eh_proj.data, block.nextn_eh_proj.dtype, 0, width, 2*width, joined)
	}

	mixed := make([]f64, width)
	defer delete(mixed)
	inject := make([]f64, streams)
	defer delete(inject)
	mtp_ref_hc_mix(mixed, inject, res, mtp_ref_f32(block.hc_attn_norm), block.hc_attn_down_inject, block.hc_attn_up, width, streams, low_rank, eps)

	// Position 0 attention: one cell, so the context of each head is its kv
	// head's V row gated by sigmoid(gate), whatever Q and the indexer do.
	gate := make([]f64, n_heads*head_dim)
	defer delete(gate)
	for head in 0 ..< n_heads {
		mtp_ref_gemv(gate[head*head_dim:][:head_dim], block.attn_q.data, block.attn_q.dtype, head*2*head_dim+head_dim, head_dim, width, mixed)
	}
	v := make([]f64, n_kv*head_dim)
	defer delete(v)
	mtp_ref_gemv(v, block.attn_v.data, block.attn_v.dtype, 0, n_kv*head_dim, width, mixed)
	ctx := make([]f64, n_heads*head_dim)
	defer delete(ctx)
	for head in 0 ..< n_heads {
		kv_head := head*n_kv/n_heads
		for channel in 0 ..< head_dim {
			ctx[head*head_dim+channel] = v[kv_head*head_dim+channel] * mtp_ref_sigmoid(gate[head*head_dim+channel])
		}
	}
	attn_layer := make([]f64, width)
	defer delete(attn_layer)
	mtp_ref_gemv(attn_layer, block.attn_output.data, block.attn_output.dtype, 0, width, n_heads*head_dim, ctx)
	mtp_ref_inject(res, attn_layer, inject, streams, width)

	mtp_ref_hc_mix(mixed, inject, res, mtp_ref_f32(block.hc_ffn_norm), block.hc_ffn_down_inject, block.hc_ffn_up, width, streams, low_rank, eps)

	ffn_layer := make([]f64, width)
	defer delete(ffn_layer)
	for channel in 0 ..< width {
		ffn_layer[channel] = f64(cpu_partial[channel])
	}
	shared_gate := make([]f64, shared_ff)
	defer delete(shared_gate)
	shared_up := make([]f64, shared_ff)
	defer delete(shared_up)
	shared_act := make([]f64, shared_ff)
	defer delete(shared_act)
	shared_out := make([]f64, width)
	defer delete(shared_out)
	mtp_ref_gemv(shared_gate, block.ffn_gate_shexp.data, block.ffn_gate_shexp.dtype, 0, shared_ff, width, mixed)
	mtp_ref_gemv(shared_up, block.ffn_up_shexp.data, block.ffn_up_shexp.dtype, 0, shared_ff, width, mixed)
	for index in 0 ..< shared_ff {
		shared_act[index] = mtp_ref_silu(shared_gate[index]) * shared_up[index]
	}
	mtp_ref_gemv(shared_out, block.ffn_down_shexp.data, block.ffn_down_shexp.dtype, 0, width, shared_ff, shared_act)
	gate_weight := mtp_ref_f32(block.ffn_gate_inp_shexp)
	gate_dot := f64(0)
	for index in 0 ..< width {
		gate_dot += f64(gate_weight[index]) * mixed[index]
	}
	shared_scale := mtp_ref_sigmoid(gate_dot)
	for channel in 0 ..< width {
		ffn_layer[channel] += shared_scale * shared_out[channel]
	}
	mtp_ref_inject(res, ffn_layer, inject, streams, width)

	head_vec := make([]f64, width)
	defer delete(head_vec)
	mtp_ref_hc_mix(head_vec, nil, res, mtp_ref_f32(block.nextn_hc_head_norm), block.nextn_hc_head_down, block.nextn_hc_head_up, width, streams, low_rank, eps)

	logits64 := make([]f64, cfg.vocab_size)
	defer delete(logits64)
	mtp_ref_gemv(logits64, model.mtp.output.data, model.mtp.output.dtype, 0, cfg.vocab_size, width, head_vec)

	logits = make([]f32, cfg.vocab_size)
	h = make([]f32, hidden)
	for value, index in logits64 {
		logits[index] = f32(value)
	}
	for value, index in res {
		h[index] = f32(value)
	}
	return logits, h
}

@(test)
qwen4_mtp_vk_shortlist_parity :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 4) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	full_logits := make([]f32, vocab)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(full_logits)
	qwen4_mtp_vk_test_inputs(h_trunk, 11)
	qwen4_mtp_vk_test_embedding(&model, 42, embedding)

	full, full_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
	if !testing.expectf(t, full_err == .None, "full-vocab step: %s", qwen4_mtp_vk_error_string(full_err)) {
		return
	}
	copy(full_logits, full.logits)
	target := int(full.draft_token)
	testing.expect(t, target >= 0 && target < vocab, "full-vocab argmax must be in the vocabulary")

	// The shortlist holds the full argmax first, then a fixed base of other ids.
	// Restoring pos 0 makes the second step see the same cache state as the first.
	shortlist := make([]u32, 64)
	defer delete(shortlist)
	recent := [1]i32{i32(target)}
	count := qwen4_mtp_vk_build_shortlist(shortlist, recent[:], vocab)
	testing.expect_value(t, count, len(shortlist))
	testing.expect(t, qwen4_mtp_vk_rewind(&gpu, 0), "rewind to the first position must succeed")
	short, short_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding, shortlist[:count])
	if !testing.expectf(t, short_err == .None, "shortlist step: %s", qwen4_mtp_vk_error_string(short_err)) {
		return
	}
	testing.expect_value(t, int(short.draft_token), target)
	// The shortlist puts the full-vocab argmax first, so the GPU argmax index
	// is 0 and the host must map it through shortlist_ids to the token.
	testing.expect_value(t, short.argmax_index, 0)
	testing.expect_value(t, short.argmax_value, short.logits[0])
	testing.expect_value(t, len(short.logits), count)
	diff := math.abs(f64(short.logits[0]) - f64(full_logits[target]))
	fmt.printf("[qwen4-mtp-vk] shortlist argmax=%d full_logit=%.8f shortlist_logit=%.8f abs_diff=%.3e\n", target, full_logits[target], short.logits[0], diff)
	testing.expectf(t, diff <= QWEN4_MTP_VK_TEST_SHORTLIST_TOLERANCE, "shortlist logit differs by %.3e", diff)
}

// qwen4_mtp_vk_gpu_argmax_matches_host pins the GPU argmax path end to end: for
// the same fixed inputs at every step, the full-vocabulary head and both
// shortlist sizes must return the host-scan argmax whether the caller
// requests the logits copy or takes the fast nil-output path, and the fast
// path must return no output slices. Each mode is rewound to the step's start
// so all modes see identical inputs and cache state.
@(test)
qwen4_mtp_vk_gpu_argmax_matches_host :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 8) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	logits_out := make([]f32, vocab)
	h_out := make([]f32, hidden)
	next_h := make([]f32, hidden)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(logits_out)
	defer delete(h_out)
	defer delete(next_h)

	shortlist_32k := make([]u32, 32768)
	shortlist_16k := make([]u32, 16384)
	defer delete(shortlist_32k)
	defer delete(shortlist_16k)
	n32 := qwen4_mtp_vk_build_shortlist(shortlist_32k, nil, vocab)
	n16 := qwen4_mtp_vk_build_shortlist(shortlist_16k, nil, vocab)

	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	qwen4_mtp_vk_profile_reset(&gpu)
	token := i32(1)
	for step in 0 ..< QWEN4_MTP_VK_TEST_STEPS {
		qwen4_mtp_vk_test_embedding(&model, token, embedding)
		start_pos := gpu.pos
		next_token: i32
		modes := [3]struct {
			name:      string,
			shortlist: []u32,
			count:     int,
		}{
			{"full-248K", nil, vocab},
			{"shortlist-32K", shortlist_32k[:n32], n32},
			{"shortlist-16K", shortlist_16k[:n16], n16},
		}
		for mode, mode_index in modes {
			testing.expect(t, qwen4_mtp_vk_rewind(&gpu, start_pos), "rewind to step start must succeed")
			got, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, logits_out = logits_out[:mode.count], h_nextn_out = h_out, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "step %d %s: %s", step, mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			host_index := qwen4_mtp_vk_argmax(logits_out[:mode.count])
			want_token := i32(host_index)
			if mode.shortlist != nil {
				want_token = i32(mode.shortlist[host_index])
			}
			testing.expectf(t, got.argmax_index == host_index, "step %d %s: GPU argmax index %d vs host scan %d", step, mode.name, got.argmax_index, host_index)
			testing.expectf(t, got.draft_token == want_token, "step %d %s: draft token %d, want %d", step, mode.name, got.draft_token, want_token)
			testing.expectf(t, got.argmax_value == logits_out[host_index], "step %d %s: GPU argmax value %.8f vs logit %.8f", step, mode.name, got.argmax_value, logits_out[host_index])
			testing.expectf(t, len(got.logits) == mode.count && len(got.h_nextn) == hidden, "step %d %s: requested outputs not returned", step, mode.name)
			fmt.printf("[qwen4-mtp-vk] gpu-argmax step=%d mode=%s gpu_index=%d host_index=%d draft=%d value=%.4f\n", step, mode.name, got.argmax_index, host_index, got.draft_token, got.argmax_value)
			if mode_index == 0 {
				copy(next_h, h_out)
				next_token = want_token
			}

			// The fast path requests no outputs: it must agree exactly and
			// return nil slices, without the host reading logits or h_nextn.
			testing.expect(t, qwen4_mtp_vk_rewind(&gpu, start_pos), "rewind before fast path must succeed")
			fast, fast_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, fast_err == .None, "step %d %s fast: %s", step, mode.name, qwen4_mtp_vk_error_string(fast_err)) {
				return
			}
			testing.expectf(t, fast.argmax_index == got.argmax_index && fast.draft_token == got.draft_token && fast.argmax_value == got.argmax_value, "step %d %s: fast argmax (%d, %d) vs requested (%d, %d)", step, mode.name, fast.argmax_index, fast.draft_token, got.argmax_index, got.draft_token)
			testing.expectf(t, fast.logits == nil && fast.h_nextn == nil, "step %d %s: fast path returned unrequested outputs", step, mode.name)
		}
		copy(h_trunk, next_h)
		token = next_token
	}

	// Two runs (requested + fast) per mode per step, two fences each.
	p := gpu.profile
	testing.expectf(t, p.drafts == 18 && p.fences == 36, "expected 18 drafts and 36 fences, got %d drafts and %d fences", p.drafts, p.fences)

	// Wrong-sized output slices are rejected before any submission runs.
	bad := make([]f32, 3)
	defer delete(bad)
	pos_before := gpu.pos
	fences_before := gpu.profile.fences
	_, bad_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, logits_out = bad)
	testing.expect_value(t, bad_err, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	_, bad_h_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, h_nextn_out = bad)
	testing.expect_value(t, bad_h_err, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	testing.expect_value(t, gpu.pos, pos_before)
	testing.expect_value(t, gpu.profile.fences, fences_before)
}

@(test)
qwen4_mtp_vk_rewind_determinism :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 8) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	inputs := make([][]f32, 3)
	embeddings := make([][]f32, 3)
	defer {
		for values in inputs {
			delete(values)
		}
		delete(inputs)
		for values in embeddings {
			delete(values)
		}
		delete(embeddings)
	}
	tokens := [3]i32{3, 19, 77}
	for step in 0 ..< 3 {
		inputs[step] = make([]f32, hidden)
		embeddings[step] = make([]f32, width)
		qwen4_mtp_vk_test_inputs(inputs[step], u32(100+step))
		qwen4_mtp_vk_test_embedding(&model, tokens[step], embeddings[step])
	}

	first := make([]f32, vocab)
	first_h := make([]f32, hidden)
	defer delete(first)
	defer delete(first_h)
	for step in 0 ..< 3 {
		result, err := qwen4_mtp_vk_forward_step(&gpu, &pool, inputs[step], embeddings[step])
		if !testing.expectf(t, err == .None, "warm-up step %d: %s", step, qwen4_mtp_vk_error_string(err)) {
			return
		}
		if step == 1 {
			copy(first, result.logits)
			copy(first_h, result.h_nextn)
		}
	}
	testing.expect_value(t, gpu.pos, 3)

	testing.expect_value(t, qwen4_mtp_vk_rewind(&gpu, 5), false)
	testing.expect_value(t, qwen4_mtp_vk_rewind(&gpu, -1), false)
	testing.expect(t, qwen4_mtp_vk_rewind(&gpu, 1), "rewind to position 1 must succeed")
	testing.expect_value(t, gpu.pos, 1)

	// Replay position 1 after rewinding to it. The replay must match the original
	// run at that position, since positions 0 and 1 are rewritten identically.
	second, second_err := qwen4_mtp_vk_forward_step(&gpu, &pool, inputs[1], embeddings[1])
	if !testing.expectf(t, second_err == .None, "replay step: %s", qwen4_mtp_vk_error_string(second_err)) {
		return
	}
	logit_diff := qwen4_mtp_vk_max_abs_diff(first, second.logits)
	h_diff := qwen4_mtp_vk_max_abs_diff(first_h, second.h_nextn)
	fmt.printf("[qwen4-mtp-vk] rewind replay logit_max_abs=%.3e h_nextn_max_abs=%.3e draft=%d\n", logit_diff, h_diff, second.draft_token)
	testing.expectf(t, logit_diff <= QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE, "replayed logits differ by %.3e", logit_diff)
	testing.expectf(t, h_diff <= QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE, "replayed h_nextn differs by %.3e", h_diff)
}

@(test)
qwen4_mtp_vk_latency_and_vram :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	BENCH_WARMUP :: 2
	BENCH_DRAFTS :: 16
	max_seq := BENCH_WARMUP + BENCH_DRAFTS + 2
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, max_seq) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	defer delete(h_trunk)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 23)
	qwen4_mtp_vk_test_embedding(&model, 5, embedding)

	shortlist_32k := make([]u32, 32768)
	shortlist_16k := make([]u32, 16384)
	defer delete(shortlist_32k)
	defer delete(shortlist_16k)
	n32 := qwen4_mtp_vk_build_shortlist(shortlist_32k, nil, vocab)
	n16 := qwen4_mtp_vk_build_shortlist(shortlist_16k, nil, vocab)

	// Steady state only: fault the routed-expert pages of blk.40 in before any
	// timing, so a cold NVMe page fault on a first-touched expert cannot pass
	// for routed-expert cost. One layer of eight Q5_K experts is about
	// 16.4 MiB, which warm RAM streams in well under a millisecond; the draft
	// numbers that looked like 80-145 ms were cold faults (and unoptimized
	// `-debug` builds of the host kernels), not bandwidth.
	qwen4_mtp_vk_bench_touch_experts(&model.mtp.block)

	modes := [3]struct {
		name:      string,
		shortlist: []u32,
	}{
		{"shortlist-32K", shortlist_32k[:n32]},
		{"shortlist-16K", shortlist_16k[:n16]},
		{"full-248K", nil},
	}
	for mode in modes {
		qwen4_mtp_vk_reset(&gpu)
		// The benchmark drives the fast greedy path: nil output slices, so the
		// draft token comes from the GPU argmax partials and neither the logits
		// nor h_nextn crosses PCIe. The printed total is therefore the honest
		// warm ms/draft a greedy caller pays.
		for _ in 0 ..< BENCH_WARMUP {
			warm, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "%s warm-up: %s", mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			testing.expectf(t, warm.logits == nil && warm.h_nextn == nil, "%s warm-up: fast path must not request outputs", mode.name)
		}
		qwen4_mtp_vk_reset(&gpu)
		qwen4_mtp_vk_profile_reset(&gpu)
		start := time.now()
		last: Qwen4_Mtp_Vk_Result
		for _ in 0 ..< BENCH_DRAFTS {
			step, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "%s timed step: %s", mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			last = step
		}
		elapsed_ms := time.duration_milliseconds(time.since(start))
		p := gpu.profile
		// Wall-clock phases are reported, never asserted: concurrent GPU
		// workers on the same machine legitimately move them. The fence
		// count below is structural and is asserted.
		fmt.printf(
			"[qwen4-mtp-vk] bench mode=%s ms/draft=%.3f drafts=%d fences=%d draft=%d argmax_value=%.4f | per draft ms: gpu_pre=%.3f cpu_moe=%.3f (route=%.3f routed=%.3f) gpu_post_lmhead=%.3f total=%.3f\n",
			mode.name,
			elapsed_ms/f64(BENCH_DRAFTS),
			BENCH_DRAFTS,
			p.fences,
			last.draft_token,
			last.argmax_value,
			f64(p.pre_ns)/1e6/f64(p.drafts),
			f64(p.route_ns+p.routed_ns)/1e6/f64(p.drafts),
			f64(p.route_ns)/1e6/f64(p.drafts),
			f64(p.routed_ns)/1e6/f64(p.drafts),
			f64(p.post_ns)/1e6/f64(p.drafts),
			f64(p.total_ns)/1e6/f64(p.drafts),
		)
		testing.expectf(t, p.fences == 2*p.drafts, "%s: expected exactly 2 blocking fences per draft, got %d for %d drafts", mode.name, p.fences, p.drafts)
		testing.expectf(t, last.logits == nil && last.h_nextn == nil, "%s: fast path returned requested outputs", mode.name)
		testing.expectf(t, last.draft_token >= 0 && int(last.draft_token) < vocab, "%s: draft token %d outside vocabulary", mode.name, last.draft_token)
		qwen4_mtp_vk_profile_reset(&gpu)
	}

	weights_scratch := qwen4_mtp_vk_vram_excluding_output(&gpu) - qwen4_mtp_vk_cache_bytes(&gpu)
	fmt.printf(
		"[qwen4-mtp-vk] vram weights+scratch excl shared output=%d bytes (%.2f MiB); caches at max_seq=%d: %d bytes; host-visible=%d bytes (%.2f MiB); shared output owned=%v\n",
		weights_scratch,
		f64(weights_scratch)/(1<<20),
		max_seq,
		qwen4_mtp_vk_cache_bytes(&gpu),
		gpu.vram_host_bytes,
		f64(gpu.vram_host_bytes)/(1<<20),
		gpu.output_owned,
	)
	testing.expectf(t, weights_scratch <= 48<<20, "device weights+scratch excl shared output %d exceeds 48 MiB", weights_scratch)
	testing.expectf(t, gpu.vram_host_bytes <= 8<<20, "steady-state host-visible scratch %d exceeds 8 MiB (upload staging must be released)", gpu.vram_host_bytes)
}

// qwen4_mtp_vk_bench_touch_experts faults in one byte of every page of blk.40's
// routed-expert tensors and returns a checksum of the touches. It runs before
// the benchmark loop so timed drafts stream warm RAM, not cold NVMe faults.
@(private)
qwen4_mtp_vk_bench_touch_experts :: proc(block: ^Qwen4_Block_Weights) -> int {
	sink := 0
	views := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	for view in views {
		for offset := 0; offset < len(view.data); offset += 4096 {
			sink += int(view.data[offset])
		}
	}
	return sink
}

// The batched MTP KV prefill must fill the K, V, index-key and pool-key caches
// like the per-token path, over two chunks that cross index pools. GEMM and
// GEMV sum in different orders, so the check is a tight tolerance, not bits.
@(test)
qwen4_mtp_vk_batched_kv_prefill_matches_per_token :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)
	TOKENS :: QWEN4_MTP_KV_PREFILL_ROWS + 9
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, nil, TOKENS + 8, {gpu = {resident_experts = 8}}) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)
	if !gpu.kv_batch.ready {
		fmt.println("[qwen4-mtp-vk] skipped: batched KV prefill unavailable")
		return
	}
	hidden := make([]f32, TOKENS*gpu.dims.hidden)
	defer delete(hidden)
	qwen4_mtp_vk_test_inputs(hidden, 0x6b76)
	h_buf, h_err := vk.create_buffer(&gpu.ctx, u64(len(hidden)*size_of(f32)), .Device_Local)
	if !testing.expect_value(t, h_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&gpu.ctx, &h_buf)
	testing.expect_value(t, vk.upload_bytes(&gpu.ctx, &h_buf, slice.to_bytes(hidden)), vk.Vk_Error.None)
	tokens: [TOKENS]i32
	for &token, index in tokens {
		token = i32(1 + index*37 % 1000)
	}
	caches := [4]^vk.Buffer{&gpu.bufs.k_cache, &gpu.bufs.v_cache, &gpu.bufs.index_keys, &gpu.bufs.pool_keys}
	lengths := [4]int{TOKENS*gpu.dims.kv_dim, TOKENS*gpu.dims.kv_dim, TOKENS*gpu.dims.idx_dim, TOKENS/gpu.dims.kpool*gpu.dims.idx_dim}
	results: [2][4][]f32
	defer for &pass in results {
		for values in pass {
			delete(values)
		}
	}
	for per_token, pass in ([2]bool{true, false}) {
		gpu.kv_batch_disabled = per_token
		qwen4_mtp_vk_reset(&gpu)
		err := qwen4_mtp_vk_prefill_kv_gpu(&gpu, &h_buf, 0, tokens[:], model.trunk.token_embd, 0)
		if !testing.expectf(t, err == .None, "prefill (per_token=%v): %s", per_token, qwen4_mtp_vk_error_string(err)) {
			return
		}
		for cache, index in caches {
			values := make([]f32, int(cache.size)/size_of(f32))
			testing.expect_value(t, vk.download_bytes(&gpu.ctx, cache, slice.to_bytes(values)), vk.Vk_Error.None)
			results[pass][index] = values[:lengths[index]]
		}
	}
	names := [4]string{"k_cache", "v_cache", "index_keys", "pool_keys"}
	for name, index in names {
		cosine := qwen4_mtp_vk_cosine(results[0][index], results[1][index])
		diff := qwen4_mtp_vk_max_abs_diff(results[0][index], results[1][index])
		fmt.printfln("[qwen4-mtp-vk] batched KV prefill %s cosine=%.8f max_abs=%.3e", name, cosine, diff)
		testing.expectf(t, cosine >= 0.99999, "%s cosine %.8f", name, cosine)
	}
}

@(test)
test_qwen4_mtp_tight_vram_sizing_and_fallback :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{
		width         = 2048,
		streams       = 4,
		hidden        = 8192,
		low_rank      = 64,
		n_heads       = 16,
		n_kv          = 2,
		head_dim      = 256,
		kv_dim        = 512,
		rope_dim      = 64,
		idx_heads     = 4,
		idx_dim       = 128,
		top_k         = 128,
		kpool         = 4,
		vocab         = 248320,
		experts       = 256,
		top_k_experts = 8,
		ff            = 512,
		shared_ff     = 512,
	}
	dtypes := [3]tensor.DType{.Q4_K, .Q4_K, .Q4_K}
	single := qwen4_mtp_gpu_bank_layout(dims, dtypes, 1, 0)
	testing.expect_value(t, single.count, 1)

	// Fit bank clamps cleanly to available VRAM and falls back to 0 when < 1 expert fits.
	testing.expect_value(t, qwen4_mtp_gpu_fit_bank(dims, dtypes, 0, 0, 100 << 20).count, 0)
	testing.expect_value(t, qwen4_mtp_gpu_fit_bank(dims, dtypes, 64, 0, 0).count, 64)
	testing.expect_value(t, qwen4_mtp_gpu_fit_bank(dims, dtypes, 64, 0, single.stride - 1).count, 0)
	testing.expect_value(t, qwen4_mtp_gpu_fit_bank(dims, dtypes, 64, 0, single.stride * 12 + 1024).count, 12)
	testing.expect_value(t, qwen4_mtp_gpu_fit_bank(dims, dtypes, 10, 0, single.stride * 64).count, 10)

	// Tight budget (< 5 GiB) shrinks initial KV and batched KV prefill rows.
	tight_budget := u64(3328) << 20
	normal_budget := u64(8192) << 20
	testing.expect_value(t, qwen4_mtp_kv_prefill_rows(0), QWEN4_MTP_KV_PREFILL_ROWS)
	testing.expect_value(t, qwen4_mtp_kv_prefill_rows(normal_budget), QWEN4_MTP_KV_PREFILL_ROWS)
	testing.expect_value(t, qwen4_mtp_kv_prefill_rows(tight_budget), QWEN4_MTP_KV_PREFILL_ROWS_TIGHT)
	testing.expect_value(t, qwen4_mtp_vk_initial_capacity(32768, 0, normal_budget), QWEN4_VK_HYBRID_KV_INITIAL_ROWS)
	testing.expect_value(t, qwen4_mtp_vk_initial_capacity(32768, 0, tight_budget), 1024)
	testing.expect_value(t, qwen4_mtp_vk_initial_capacity(256, 0, tight_budget), 256)

	// Batched KV prefill scratch shrinks 4x under tight VRAM and stays below the old unaliased layout.
	kv_full := qwen4_mtp_vk_kv_batch_bytes(dims, QWEN4_MTP_KV_PREFILL_ROWS)
	kv_tight := qwen4_mtp_vk_kv_batch_bytes(dims, QWEN4_MTP_KV_PREFILL_ROWS_TIGHT)
	testing.expect_value(t, qwen4_mtp_vk_kv_batch_bytes(dims, 0), u64(0))
	testing.expect_value(t, kv_full, kv_tight * 4)
	testing.expect(t, kv_tight < 4 << 20)

	// Fixed-bytes accounting reflects KV rows, kv_batch rows, and GPU MoE overhead.
	block: Qwen4_Block_Weights
	block.ffn_gate_inp.dtype = .F32
	fixed_cpu := qwen4_mtp_vk_fixed_device_bytes(dims, &block, 1024, false, 0, false)
	fixed_gpu_no_kv := qwen4_mtp_vk_fixed_device_bytes(dims, &block, 1024, true, 0, true)
	fixed_gpu_tight := qwen4_mtp_vk_fixed_device_bytes(dims, &block, 1024, true, QWEN4_MTP_KV_PREFILL_ROWS_TIGHT, true)
	fixed_gpu_full := qwen4_mtp_vk_fixed_device_bytes(dims, &block, 4096, true, QWEN4_MTP_KV_PREFILL_ROWS, true)
	testing.expect(t, fixed_cpu < fixed_gpu_no_kv)
	testing.expect(t, fixed_gpu_no_kv < fixed_gpu_tight)
	testing.expect(t, fixed_gpu_tight < fixed_gpu_full)
	testing.expect(t, fixed_gpu_full - fixed_gpu_tight > 20 << 20)
}

@(test)
test_qwen4_mtp_vk_ensure_capacity_accounts_peak_and_decrements_vram :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{kv_dim = 64, idx_dim = 32, kpool = 4}
	small := qwen4_mtp_vk_cache_bytes_for(dims, 16)
	large := qwen4_mtp_vk_cache_bytes_for(dims, 32)
	testing.expect(t, small > 0 && large > small)
	testing.expect(t, qwen4_mtp_vk_cache_row_bytes(dims) > 0)
	testing.expect_value(t, qwen4_mtp_vk_cache_bytes_for(dims, 0), u64(0))

	// Rejects growth beyond max_seq.
	overflow_state := Qwen4_Mtp_Vk_State{ready = true, dims = dims, capacity = 16, max_seq = 16}
	testing.expect_value(t, qwen4_mtp_vk_ensure_capacity(&overflow_state, 17), Qwen4_Mtp_Vk_Error.Position_Overflow)

	// Real buffer growth decrements `vram_device_bytes`, destroys the attached
	// executor's lazy batch first, shrinks its slab pool for `old + new`, and
	// records `mtp_kv_growth_bytes`.
	state: Qwen4_Mtp_Vk_State
	if vk_err := vk.vk_init(&state.ctx); vk_err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped capacity test: vk_init=%v", vk_err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)
	state.allocator = context.allocator
	state.dims = dims
	state.capacity = 16
	state.max_seq = 64
	state.pos = 8
	state.ready = true
	state.owned = make([dynamic]vk.Buffer, 0, 16, context.allocator)
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, 4, context.allocator)
	arena, arena_err := vk.descriptor_arena_create(&state.ctx, 4, 8)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	state.arena = arena
	pool_cap := max(1, state.capacity/dims.kpool)
	mtp_alloc(&state, &state.bufs.k_cache, u64(state.capacity*dims.kv_dim*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.v_cache, u64(state.capacity*dims.kv_dim*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.index_keys, u64(state.capacity*dims.idx_dim*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.pool_keys, u64(pool_cap*dims.idx_dim*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.pool_scores, u64(pool_cap*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.token_list, u64(qwen4_vk_qsa_list_words(state.capacity, dims.kpool)*size_of(u32)), .Device_Local)
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect_value(t, state.vram_device_bytes, small)

	executor: Qwen4_Vk_Hybrid_Executor
	executor.ctx = state.ctx
	executor.allocator = context.allocator
	executor.plan_budget_bytes = RESIDENCY_HEADROOM_BYTES + qwen4_mtp_vk_cache_bytes_for(dims, 32) + 4096
	layout := Residency_Layout{
		expert_slab_bytes = 1024,
		total_experts     = 4,
		vram_budget_bytes = executor.plan_budget_bytes,
	}
	if !testing.expect_value(t, residency_manager_init(&executor.residency, layout, 1, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	batch := new(Qwen4_Vk_Hybrid_Batch)
	batch.allocator = context.allocator
	if !testing.expect_value(t, qwen4_vk_hybrid_create_buffer(&executor, &batch.res_b, 4096, .Device_Local), Qwen4_Vk_Hybrid_Error.None) {
		free(batch)
		return
	}
	executor.batch = batch
	state.owner_executor = &executor
	defer {
		state.owner_executor = nil
		executor.ctx = {}
	}

	err := qwen4_mtp_vk_ensure_capacity(&state, 17)
	if !testing.expect_value(t, err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect(t, executor.batch == nil, "MTP ensure_capacity must destroy owner executor batch")
	testing.expect_value(t, state.capacity, 32)
	testing.expect_value(t, state.vram_device_bytes, large)
	testing.expect_value(t, len(state.owned), 6)
	testing.expect_value(t, executor.mtp_kv_growth_bytes, large - small)
	testing.expect_value(t, executor.residency.kv_ssm_bytes, large - small)
	testing.expect_value(t, executor.vram_accounted_bytes, u64(0))
}

@(test)
test_qwen4_mtp_shared_reserve_tight_budget :: proc(t: ^testing.T) {
	// Minimal valid synthetic block for reserve calculation (no Vulkan needed).
	weights: Qwen4_Mtp_Weights
	weights.cfg = Qwen4_Config{
		embedding_length   = 256,
		hc_count           = 4,
		hc_low_rank        = 32,
		head_count         = 4,
		head_count_kv      = 2,
		key_length         = 256,
		rope_dim           = 64,
		indexer_head_count = 2,
		indexer_key_length = 64,
		indexer_top_k      = 16,
		vocab_size         = 1024,
		expert_count       = 64,
		expert_used_count  = 4,
		expert_ff_len      = 256,
		shared_ff_len      = 256,
		trunk_block_count  = 1,
		rope_freq_base     = 10000,
		rms_epsilon        = 1e-6,
		compress_ratios    = []i32{4},
	}
	dummy_bytes := make([]u8, 64 * 256 * 256 * size_of(f32))
	defer delete(dummy_bytes)
	view :: proc(buf: []u8, dtype: tensor.DType, rows, cols: int) -> Tensor_View {
		n := rows * tensor.dtype_byte_size(dtype, cols)
		return {dtype = dtype, rows = rows, cols = cols, data = buf[:n]}
	}
	b := &weights.block
	b.nextn_eh_proj = view(dummy_bytes, .Q4_K, 256, 512)
	b.attn_q = view(dummy_bytes, .Q4_K, 2*4*256, 256)
	b.attn_k = view(dummy_bytes, .Q4_K, 2*256, 256)
	b.attn_v = view(dummy_bytes, .Q4_K, 2*256, 256)
	b.attn_output = view(dummy_bytes, .Q4_K, 256, 4*256)
	b.indexer_q_proj = view(dummy_bytes, .Q4_K, 2*64, 256)
	b.indexer_k_proj = view(dummy_bytes, .Q4_K, 64, 256)
	b.hc_attn_down_inject = view(dummy_bytes, .Q4_K, 36, 1024)
	b.hc_attn_up = view(dummy_bytes, .F32, 1024, 32)
	b.hc_ffn_down_inject = view(dummy_bytes, .Q4_K, 36, 1024)
	b.hc_ffn_up = view(dummy_bytes, .F32, 1024, 32)
	b.nextn_hc_head_down = view(dummy_bytes, .Q4_K, 32, 1024)
	b.nextn_hc_head_up = view(dummy_bytes, .F32, 1024, 32)
	b.ffn_gate_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_up_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_down_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_gate_inp = view(dummy_bytes, .F32, 64, 256)
	b.ffn_gate_inp_shexp = view(dummy_bytes, .F32, 1, 256)
	exp_info := gguf.Tensor{n_dims = 3, dims = {256, 256, 64, 0}}
	b.ffn_gate_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_up_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_down_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_gate_exps.info = &exp_info
	b.ffn_up_exps.info = &exp_info
	b.ffn_down_exps.info = &exp_info

	full_reserve, full_err := qwen4_mtp_vk_shared_reserve_bytes(&weights, 8192, 64, u64(8192) << 20)
	tight_reserve, tight_err := qwen4_mtp_vk_shared_reserve_bytes(&weights, 8192, 64, u64(3328) << 20)
	testing.expect_value(t, full_err, Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, tight_err, Qwen4_Mtp_Vk_Error.None)
	testing.expect(t, tight_reserve < full_reserve)
	dims, dims_err := qwen4_mtp_vk_dims(&weights.cfg)
	testing.expect_value(t, dims_err, Qwen4_Mtp_Vk_Error.None)
	bank := qwen4_mtp_gpu_bank_layout(dims, qwen4_mtp_expert_dtypes(b), 64, 0)
	testing.expect(t, full_reserve - tight_reserve > bank.bytes)
}

@(test)
test_qwen4_mtp_bind_set_rejects_null_and_zero_range :: proc(t: ^testing.T) {
	pipe := vk.Compute_Pipeline{bindings = 1}
	state: Qwen4_Mtp_Vk_State
	null_bind := [1]Qwen4_Mtp_Vk_Bind{{buffer = 0, offset = 0, range = 16}}
	testing.expect_value(t, mtp_bind_set(&state, &pipe, null_bind[:]), vulkan.DescriptorSet(0))
	testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.Invalid_Argument)

	state = {}
	zero_range := [1]Qwen4_Mtp_Vk_Bind{{buffer = vulkan.Buffer(1), offset = 0, range = 0}}
	testing.expect_value(t, mtp_bind_set(&state, &pipe, zero_range[:]), vulkan.DescriptorSet(0))
	testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.Invalid_Argument)

	// Growth path in prefill_kv_gpu must reject null/destroyed h_buf without touching GPU.
	grow_state := Qwen4_Mtp_Vk_State{ready = true, dims = {hidden = 4}, gpu = {active = 1}, capacity = 4, max_seq = 16, pos = 2}
	zero_buf: vk.Buffer
	tokens := [3]i32{1, 2, 3}
	testing.expect_value(t, qwen4_mtp_vk_prefill_kv_gpu(&grow_state, &zero_buf, 0, tokens[:], {}, 2), Qwen4_Mtp_Vk_Error.Invalid_Argument)
}
