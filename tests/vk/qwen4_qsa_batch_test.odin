package vk

// Parity tests for the batched Wave64 QSA shader
// (qwen4_qsa_batch.comp): T tokens at pos_offset, checked token-by-token
// against the sequential M=1 CPU reference (cpu.qwen4_qsa_* helpers and the
// reference attention from qwen4_qsa_test.odin).

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../cpu"
import "../quant"

Qwen4_QSA_Batch_Params :: struct #packed {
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
	// Token slice; zero means the whole batch (see attn_qsa.bento).
	token_base:  u32,
	slice_rows:  u32,
	rope_delta:  u32,
	rope_base:   u32,
	rope_h:      u32,
	rope_w:      u32,
	rope_t:      u32,
	rope_sections: u32,
	score_row:   u32,
}

#assert(size_of(Qwen4_QSA_Batch_Params) == 104)

qwen4_qsa_batch_params :: proc(
	operation: u32,
	seq_len, pos_offset, token_count: int,
) -> Qwen4_QSA_Batch_Params {
	return Qwen4_QSA_Batch_Params{
		operation   = operation,
		seq_len     = u32(seq_len),
		pos_offset  = u32(pos_offset),
		token_count = u32(token_count),
		max_seq     = u32(seq_len),
		n_head      = QWEN4_QSA_N_HEAD,
		n_head_kv   = QWEN4_QSA_N_HEAD_KV,
		head_dim    = QWEN4_QSA_HEAD_DIM,
		idx_heads   = QWEN4_QSA_IDX_HEADS,
		idx_dim     = QWEN4_QSA_IDX_DIM,
		kpool       = QWEN4_QSA_KPOOL,
		top_k       = QWEN4_QSA_TOP_K,
		pool_top_k  = QWEN4_QSA_POOL_TOP_K,
		n_rot       = QWEN4_QSA_N_ROT,
		freq_base   = QWEN4_QSA_FREQ_BASE,
		eps         = QWEN4_QSA_EPS,
		scale       = QWEN4_QSA_SCALE,
	}
}

// Every KV cache format must store V like the CPU quantizer, whose half-float
// rounding may differ in the last bit, and give
// the attention of the F16 cache up to the format's rounding, through each of
// the decode paths: serial, split, grouped and one key for each lane.
@(test)
qwen4_qsa_typed_kv_matches_f16 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA KV format test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	TOKENS :: 70
	KV_F16 :: u32(1) << 31
	KV_DIM :: QWEN4_QSA_N_HEAD_KV*QWEN4_QSA_HEAD_DIM
	Q_DIM :: QWEN4_QSA_N_HEAD*QWEN4_QSA_HEAD_DIM
	SPLITS :: (TOKENS+63)/64
	Format :: struct { dtype: quant.KV_Cache_Type, name: string, tolerance: f32 }
	formats := [?]Format{{.F16, "F16", 0}, {.F32, "F32", 0.002}, {.Q8_0, "Q8_0", 0.02}, {.Q4_0, "Q4_0", 0.25}}
	Path :: struct { name: string, ops: [2]u32, groups: [2][2]u32 }
	paths := [?]Path{
		{"serial", {4, 0}, {{16, 1}, {}}},
		{"split", {5, 6}, {{16, SPLITS}, {16, 1}}},
		{"grouped 4", {10, 0}, {{4, 1}, {}}},
		{"grouped 8", {12, 0}, {{2, 1}, {}}},
		{"grouped split", {11, 14}, {{4, SPLITS}, {16, QWEN4_QSA_HEAD_DIM/64}}},
		{"lane split", {13, 14}, {{2, SPLITS}, {16, QWEN4_QSA_HEAD_DIM/64}}},
	}
	queries := make([]f32, TOKENS*Q_DIM)
	keys := make([]f32, TOKENS*KV_DIM)
	values := make([]f32, TOKENS*KV_DIM)
	gates := make([]f32, TOKENS*Q_DIM)
	reference := make([]f32, len(paths)*TOKENS*Q_DIM)
	norm := make([]f32, QWEN4_QSA_HEAD_DIM)
	defer { delete(queries); delete(keys); delete(values); delete(gates); delete(reference); delete(norm) }
	qwen4_fill_random(queries, 0x51a1, 0.8)
	qwen4_fill_random(keys, 0x51a2, 0.8)
	qwen4_fill_random(values, 0x51a3, 1.5)
	slice.fill(norm, 1)

	for format in formats {
		features := [2]Bento_Feature{
			{feature = "attn_core::KvSpec", field = "Key", value = format.name},
			{feature = "attn_core::KvSpec", field = "Value", value = format.name},
		}
		pipeline, ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)), features[:])
		if !ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		split: Qwen4_Test_Pipeline
		if split, ok = qwen4_pipeline_create(t, &ctx, "attn_qsa_split.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)), features[:]); !ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &split)
		uploads: [5]Buffer
		defer for &buffer in uploads { destroy_buffer(&ctx, &buffer) }
		for source, index in ([5][]f32{queries, keys, values, norm, gates}) {
			uploads[index], ok = qwen4_upload_f32(t, &ctx, source)
			if !ok {
				return
			}
		}
		head_bytes := quant.kv_device_row_bytes(format.dtype, QWEN4_QSA_HEAD_DIM)
		row_bytes := head_bytes*QWEN4_QSA_N_HEAD_KV
		sizes := [4]int{TOKENS*row_bytes, TOKENS*row_bytes, TOKENS*SPLITS*QWEN4_QSA_N_HEAD*(QWEN4_QSA_HEAD_DIM+2)*4, TOKENS*Q_DIM*4}
		results: [4]Buffer
		defer for &buffer in results { destroy_buffer(&ctx, &buffer) }
		for size, index in sizes {
			err: Vk_Error
			results[index], err = create_buffer(&ctx, u64(size), .Readback)
			if !testing.expect_value(t, err, Vk_Error.None) {
				return
			}
		}
		buffers: [16]^Buffer
		for &buffer in buffers {
			buffer = &uploads[4]
		}
		buffers[0], buffers[1], buffers[2] = &uploads[0], &uploads[1], &uploads[2]
		buffers[3], buffers[4] = &uploads[3], &uploads[3]
		buffers[5], buffers[6], buffers[12], buffers[14] = &results[0], &results[1], &results[2], &results[3]

		// A set must not change while a command buffer that uses it is recorded.
		sets := [2]vulkan.DescriptorSet{pipeline.set, split.set}
		for set in sets {
			if !testing.expect_value(t, update_descriptor_buffers(&ctx, set, buffers[:]), Vk_Error.None) {
				return
			}
		}
		for path_index in -1 ..< len(paths) {
			command, command_err := cmd_begin(&ctx)
			if !testing.expect_value(t, command_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, command.layout, 0, 1, &pipeline.set, 0, nil)
			if path_index < 0 {
				params := qwen4_qsa_batch_params(KV_F16, TOKENS, 0, TOKENS)
				cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, QWEN4_QSA_N_HEAD+QWEN4_QSA_N_HEAD_KV, TOKENS)
			} else {
				path := paths[path_index]
				for op, step in path.ops {
					if op == 0 {
						continue
					}
					used := &split if op == 13 else &pipeline
					cmd_bind_pipeline(&command, &used.pipeline)
					vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, command.layout, 0, 1, &used.set, 0, nil)
					params := qwen4_qsa_batch_params(KV_F16|op, TOKENS, 0, TOKENS)
					cmd_push_constants(&command, &used.pipeline, &params, u32(size_of(params)))
					cmd_dispatch(&command, path.groups[step][0], TOKENS, path.groups[step][1])
					cmd_barrier_compute(&command)
				}
			}
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
			if path_index < 0 {
				packed := make([]u8, quant.kv_row_bytes(format.dtype, KV_DIM), context.temp_allocator)
				want := make([]f32, KV_DIM, context.temp_allocator)
				got := make([]f32, KV_DIM, context.temp_allocator)
				tolerance := format.dtype == .F32 ? 0 : max(format.tolerance, 0.002)
				worst: f32
				stored := slice.from_ptr((^u8)(results[1].mapped), TOKENS*row_bytes)
				for row in 0 ..< TOKENS {
					quant.quantize_kv_row(format.dtype, values[row*KV_DIM:][:KV_DIM], packed)
					quant.dequantize_kv_row(format.dtype, packed, want)
					quant.kv_row_from_device(format.dtype, stored[row*row_bytes:][:row_bytes], packed)
					quant.dequantize_kv_row(format.dtype, packed, got)
					for value, index in got {
						worst = max(worst, math.is_nan(value) ? math.INF_F32 : abs(value-want[index]))
					}
				}
				testing.expectf(t, worst <= tolerance, "%s: V differs from the CPU quantizer by %f", format.name, worst)
				fmt.printfln("%s: V differs from the CPU quantizer by at most %f", format.name, worst)
				continue
			}
			got := slice.from_ptr((^f32)(results[3].mapped), TOKENS*Q_DIM)
			want := reference[path_index*TOKENS*Q_DIM:][:TOKENS*Q_DIM]
			if format.dtype == .F16 {
				copy(want, got)
				continue
			}
			error, peak: f32
			for value, index in got {
				if math.is_nan(value) {
					error = math.INF_F32
				}
				error = max(error, abs(value-want[index]))
				peak = max(peak, abs(want[index]))
			}
			fmt.printfln("%s %s: error %f of peak %f", format.name, paths[path_index].name, error, peak)
			testing.expectf(t, peak > 0.01 && error <= format.tolerance*peak, "%s %s: error %f of peak %f", format.name, paths[path_index].name, error, peak)
		}
	}
	for path_index in 1 ..< len(paths) {
		error: f32
		for value, index in reference[path_index*TOKENS*Q_DIM:][:TOKENS*Q_DIM] {
			error = max(error, abs(value-reference[index]))
		}
		testing.expectf(t, error < 1e-3, "F16 %s differs from serial by %f", paths[path_index].name, error)
	}
}

// The lane kernel must score each row and pool as operation 2 does, for a slice
// that starts inside the batch, a last workgroup that is not full and pools that
// a row cannot see yet.
@(test)
qwen4_qsa_lane_score_matches_operation_2 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA score test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	POOLS :: 131
	SEQ :: POOLS*QWEN4_QSA_KPOOL
	TOKENS :: 11
	BASE :: 2
	ROWS :: 7
	query := make([]f32, TOKENS*QWEN4_QSA_IDX_HEADS*QWEN4_QSA_IDX_DIM, context.temp_allocator)
	values := make([]f32, POOLS*QWEN4_QSA_IDX_DIM, context.temp_allocator)
	keys := make([]f32, len(values)/2, context.temp_allocator)
	qwen4_fill_random(query, 0x61a1, 1)
	qwen4_fill_random(values, 0x61a2, 1)
	for &key, index in keys {
		key = transmute(f32)[2]f16{f16(values[2*index]), f16(values[2*index+1])}
	}
	inputs: [3]Buffer
	defer for &buffer in inputs { destroy_buffer(&ctx, &buffer) }
	for source, index in ([3][]f32{query, keys, values}) {
		ok: bool
		if inputs[index], ok = qwen4_upload_f32(t, &ctx, source); !ok {
			return
		}
	}
	// The drafter keeps its keys in F32.
	for f32_keys in ([2]bool{false, true}) {
		scores: [2]Buffer
		defer for &buffer in scores { destroy_buffer(&ctx, &buffer) }
		for shader, index in ([2]string{"attn_qsa.spv", f32_keys ? "qsa_score_drafter.spv" : "qsa_score.spv"}) {
			pipeline, ok := qwen4_pipeline_create(t, &ctx, shader, 16, u32(size_of(Qwen4_QSA_Batch_Params)))
			if !ok {
				return
			}
			defer qwen4_pipeline_destroy(&ctx, &pipeline)
			err: Vk_Error
			scores[index], err = create_buffer(&ctx, ROWS*POOLS*size_of(f32), .Readback)
			if !testing.expect_value(t, err, Vk_Error.None) || !testing.expect_value(t, zero_buffer(&ctx, &scores[index]), Vk_Error.None) {
				return
			}
			buffers: [16]^Buffer
			for &buffer in buffers {
				buffer = &inputs[f32_keys ? 2 : 1]
			}
			buffers[7], buffers[12] = &inputs[0], &scores[index]
			params := qwen4_qsa_batch_params((f32_keys ? 0 : 0x20000000)|2, SEQ, SEQ-TOKENS, TOKENS)
			params.token_base, params.slice_rows, params.score_row = BASE, ROWS, BASE
			command, command_err := cmd_begin(&ctx)
			if !testing.expect_value(t, command_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
				return
			}
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			if index == 0 {
				cmd_dispatch(&command, POOLS, ROWS)
			} else {
				cmd_dispatch(&command, (POOLS+63)/64, f32_keys ? ROWS : (ROWS+3)/4)
			}
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
		}
		want := ([^]f32)(scores[0].mapped)[:ROWS*POOLS]
		got := ([^]f32)(scores[1].mapped)[:ROWS*POOLS]
		hidden, positive := 0, 0
		for value, index in want {
			if math.is_inf(value) {
				hidden += 1
				testing.expect_value(t, got[index], value)
				continue
			}
			positive += int(value > 0)
			testing.expectf(t, abs(got[index]-value) <= 1e-5, "row %d pool %d: %v, want %v", index/POOLS, index%POOLS, got[index], value)
		}
		testing.expect(t, hidden > 0 && positive > ROWS*POOLS/2)
	}
}

// The prefill kernel and the split decode kernel must match grouped op 10 for rows with different sparse
// token lists and a non-zero pool tail in both F16 and Q8_0.
@(test)
qwen4_qsa_prefill_matches_grouped_path :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA prefill test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	SEQ :: QWEN4_QSA_TOP_K + 67
	ROWS :: 8
	LIST_STRIDE :: QWEN4_QSA_TOP_K + QWEN4_QSA_KPOOL
	POS_OFFSET :: SEQ - ROWS

	query := make([]f32, ROWS*QWEN4_QSA_N_HEAD*2*QWEN4_QSA_HEAD_DIM, context.temp_allocator)
	qwen4_fill_random(query, 0x71b1, 0.25)
	query_buf, q_ok := qwen4_upload_f32(t, &ctx, query)
	if !q_ok {
		return
	}
	defer destroy_buffer(&ctx, &query_buf)

	dummy, d_ok := qwen4_buffer_create(t, &ctx, 4096, .Device_Local)
	if !d_ok {
		return
	}
	defer destroy_buffer(&ctx, &dummy)

	list := make([]u32, ROWS*LIST_STRIDE, context.temp_allocator)
	for row in 0 ..< ROWS {
		visible := POS_OFFSET + row + 1
		tail := visible % QWEN4_QSA_KPOOL
		pool_count := visible / QWEN4_QSA_KPOOL
		base := row * LIST_STRIDE
		selected_pools := min(pool_count, QWEN4_QSA_POOL_TOP_K)
		list[base] = u32(selected_pools*QWEN4_QSA_KPOOL + tail)
		for p in 0 ..< selected_pools {
			// Shift each row's selected pools so neighbouring rows attend to different sets.
			pool := (p + row*3) % pool_count
			for m in 0 ..< QWEN4_QSA_KPOOL {
				list[base + 1 + p*QWEN4_QSA_KPOOL + m] = u32(pool*QWEN4_QSA_KPOOL + m)
			}
		}
		for m in 0 ..< tail {
			list[base + 1 + selected_pools*QWEN4_QSA_KPOOL + m] = u32(pool_count*QWEN4_QSA_KPOOL + m)
		}
	}
	list_buf, l_ok := qwen4_buffer_create(t, &ctx, u64(len(list)*size_of(u32)), .Device_Local)
	if !l_ok {
		return
	}
	defer destroy_buffer(&ctx, &list_buf)
	if !testing.expect_value(t, upload_bytes(&ctx, &list_buf, slice.to_bytes(list)), Vk_Error.None) {
		return
	}

	out_bytes := u64(ROWS*QWEN4_QSA_N_HEAD*QWEN4_QSA_HEAD_DIM*size_of(f32))
	partials, p_ok := qwen4_buffer_create(t, &ctx, ROWS*QWEN4_QSA_N_HEAD*((LIST_STRIDE+63)/64)*(QWEN4_QSA_HEAD_DIM+2)*size_of(f32), .Device_Local)
	if !p_ok {
		return
	}
	defer destroy_buffer(&ctx, &partials)
	out_bufs: [3]Buffer
	defer for &b in out_bufs { destroy_buffer(&ctx, &b) }
	for &b in out_bufs {
		ok: bool
		if b, ok = qwen4_buffer_create(t, &ctx, out_bytes, .Readback); !ok {
			return
		}
	}

	formats := [2]struct {
		dtype: quant.KV_Cache_Type,
		name:  string,
	}{
		{.F16, "F16"},
		{.Q8_0, "Q8_0"},
	}
	for format in formats {
		features := [2]Bento_Feature{
			{feature = "attn_core::KvSpec", field = "Key", value = format.name},
			{feature = "attn_core::KvSpec", field = "Value", value = format.name},
		}
		row_bytes := quant.kv_device_row_bytes(format.dtype, QWEN4_QSA_HEAD_DIM) * QWEN4_QSA_N_HEAD_KV
		ggml_head_bytes := quant.kv_row_bytes(format.dtype, QWEN4_QSA_HEAD_DIM)
		packed := make([]u8, ggml_head_bytes, context.temp_allocator)
		kv_f32 := make([]f32, SEQ*QWEN4_QSA_N_HEAD_KV*QWEN4_QSA_HEAD_DIM, context.temp_allocator)
		k_raw := make([]u8, SEQ*row_bytes, context.temp_allocator)
		v_raw := make([]u8, SEQ*row_bytes, context.temp_allocator)
		qwen4_fill_random(kv_f32, 0x71b2, 0.5)
		for row in 0 ..< SEQ {
			for head in 0 ..< QWEN4_QSA_N_HEAD_KV {
				src := kv_f32[(row*QWEN4_QSA_N_HEAD_KV + head)*QWEN4_QSA_HEAD_DIM:][:QWEN4_QSA_HEAD_DIM]
				head_bytes := row_bytes / QWEN4_QSA_N_HEAD_KV
				dst_k := k_raw[row*row_bytes + head*head_bytes:][:head_bytes]
				dst_v := v_raw[row*row_bytes + head*head_bytes:][:head_bytes]
				quant.quantize_kv_row(format.dtype, src, packed)
				quant.kv_row_to_device(format.dtype, packed, dst_k)
				quant.kv_row_to_device(format.dtype, packed, dst_v)
			}
		}
		k_buf, k_ok := qwen4_buffer_create(t, &ctx, u64(len(k_raw)), .Device_Local)
		if !k_ok {
			return
		}
		defer destroy_buffer(&ctx, &k_buf)
		v_buf, v_ok := qwen4_buffer_create(t, &ctx, u64(len(v_raw)), .Device_Local)
		if !v_ok {
			return
		}
		defer destroy_buffer(&ctx, &v_buf)
		if !testing.expect_value(t, upload_bytes(&ctx, &k_buf, k_raw), Vk_Error.None) {
			return
		}
		if !testing.expect_value(t, upload_bytes(&ctx, &v_buf, v_raw), Vk_Error.None) {
			return
		}
		buffers := [16]^Buffer{
			&query_buf, &dummy, &dummy, &dummy, &dummy,
			&k_buf, &v_buf, &dummy, &dummy, &dummy, &dummy, &dummy,
			&partials, &list_buf, &out_bufs[0], &dummy,
		}
		shaders := [3]string{"attn_qsa.spv", "attn_qsa_prefill.spv", "attn_qsa_split.spv"}
		merge, merge_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)), features[:])
		if !merge_ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &merge)
		for shader, index in shaders {
			buffers[14] = &out_bufs[index]
			pipeline, ok := qwen4_pipeline_create(t, &ctx, shader, 16, u32(size_of(Qwen4_QSA_Batch_Params)), features[:])
			if !ok {
				return
			}
			defer qwen4_pipeline_destroy(&ctx, &pipeline)
			params := qwen4_qsa_batch_params(10, SEQ, POS_OFFSET, ROWS)
			params.operation |= (u32(1) << 31) | (u32(1) << 30) | (u32(1) << 29)
			params.token_base = 0
			params.slice_rows = ROWS
			command, command_err := cmd_begin(&ctx)
			if !testing.expect_value(t, command_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
				return
			}
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			if index < 2 {
				cmd_dispatch(&command, QWEN4_QSA_N_HEAD/4, ROWS)
			} else {
				cmd_dispatch(&command, QWEN4_QSA_N_HEAD/8, ROWS, (LIST_STRIDE+62)/64)
				cmd_barrier_compute(&command)
				cmd_bind_pipeline(&command, &merge.pipeline)
				if !testing.expect_value(t, cmd_bind_buffers(&command, merge.set, buffers[:]), Vk_Error.None) {
					return
				}
				params.operation += 4
				cmd_push_constants(&command, &merge.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, QWEN4_QSA_N_HEAD, ROWS, QWEN4_QSA_HEAD_DIM/64)
			}
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
		}
		want := ([^]f32)(out_bufs[0].mapped)[:ROWS*QWEN4_QSA_N_HEAD*QWEN4_QSA_HEAD_DIM]
		for name, index in ([2]string{"prefill", "split"}) {
			got := ([^]f32)(out_bufs[index+1].mapped)[:len(want)]
			max_err, peak: f32
			for value, i in got {
				if math.is_nan(value) {
					max_err = math.INF_F32
				}
				max_err = max(max_err, abs(value-want[i]))
				peak = max(peak, abs(want[i]))
			}
			testing.expectf(t, peak > 0.01 && max_err <= 1e-5*peak, "%s %s error %f of peak %f", format.name, name, max_err, peak)
		}
	}
}

// The 16-row entry of qsa_score.bento must match the 4-row one, also for a partial
// tile, a slice that starts after the first row, and hidden pools of future rows.
@(test)
qwen4_qsa_score_prefill_matches_lane_score :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA score prefill test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	POOLS :: 131
	SEQ :: POOLS*QWEN4_QSA_KPOOL
	TOKENS :: 23
	BASE :: 2
	ROWS :: 19
	query := make([]f32, TOKENS*QWEN4_QSA_IDX_HEADS*QWEN4_QSA_IDX_DIM, context.temp_allocator)
	values := make([]f32, POOLS*QWEN4_QSA_IDX_DIM, context.temp_allocator)
	keys := make([]f32, len(values)/2, context.temp_allocator)
	qwen4_fill_random(query, 0x81a1, 1)
	qwen4_fill_random(values, 0x81a2, 1)
	for &key, index in keys {
		key = transmute(f32)[2]f16{f16(values[2*index]), f16(values[2*index+1])}
	}
	inputs: [2]Buffer
	defer for &b in inputs { destroy_buffer(&ctx, &b) }
	for source, index in ([2][]f32{query, keys}) {
		ok: bool
		if inputs[index], ok = qwen4_upload_f32(t, &ctx, source); !ok {
			return
		}
	}
	scores: [2]Buffer
	defer for &b in scores { destroy_buffer(&ctx, &b) }
	for shader, index in ([2]string{"qsa_score.spv", "qsa_score_prefill.spv"}) {
		ok: bool
		if scores[index], ok = qwen4_buffer_create(t, &ctx, u64(ROWS*POOLS*size_of(f32)), .Readback); !ok {
			return
		}
		pipeline, p_ok := qwen4_pipeline_create(t, &ctx, shader, 16, u32(size_of(Qwen4_QSA_Batch_Params)))
		if !p_ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		buffers := [16]^Buffer{
			&inputs[0], &inputs[0], &inputs[0], &inputs[0], &inputs[0], &inputs[0], &inputs[0],
			&inputs[0], &inputs[1], &inputs[0], &inputs[0], &inputs[1], &scores[index], &scores[index],
			&scores[index], &inputs[0],
		}
		params := qwen4_qsa_batch_params(2, SEQ, SEQ-TOKENS, TOKENS)
		params.token_base, params.slice_rows, params.score_row = BASE, ROWS, BASE
		command, command_err := cmd_begin(&ctx)
		if !testing.expect_value(t, command_err, Vk_Error.None) {
			return
		}
		defer cmd_cancel(&command)
		cmd_bind_pipeline(&command, &pipeline.pipeline)
		if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
			return
		}
		cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
		gy := u32((ROWS + 3) / 4) if index == 0 else u32((ROWS + 15) / 16)
		cmd_dispatch(&command, (POOLS+63)/64, gy)
		cmd_barrier_host_read(&command)
		if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
			return
		}
	}
	want := ([^]f32)(scores[0].mapped)[:ROWS*POOLS]
	got := ([^]f32)(scores[1].mapped)[:ROWS*POOLS]
	hidden, positive := 0, 0
	for value, index in want {
		if math.is_inf(value) {
			hidden += 1
			testing.expect_value(t, got[index], value)
			continue
		}
		positive += int(value > 0)
		testing.expectf(t, got[index] == value, "row %d pool %d: %v, want %v", index/POOLS, index%POOLS, got[index], value)
	}
	testing.expect(t, hidden > 0 && positive > ROWS*POOLS/2)
}

// The selection must write the lists of attn_qsa operation 3 for each kind
// of row: a cutoff bin that fits in shared memory and one that does not, ties across
// the cutoff, hidden pools, NaN pools, a tail, and rows short enough to be dense.
@(test)
qwen4_qsa_select_matches_op3 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA select test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	SEQ :: 3000*QWEN4_QSA_KPOOL + 3
	KINDS :: 10
	BASE :: 2
	ROWS :: 2*KINDS
	TOKENS :: BASE + ROWS + 1
	LIST_STRIDE :: QWEN4_QSA_TOP_K + QWEN4_QSA_KPOOL
	pipelines: [2]Qwen4_Test_Pipeline
	defer for &p in pipelines { qwen4_pipeline_destroy(&ctx, &p) }
	for shader, index in ([2]string{"attn_qsa.spv", "qsa_select.spv"}) {
		ok: bool
		if pipelines[index], ok = qwen4_pipeline_create(t, &ctx, shader, 16, u32(size_of(Qwen4_QSA_Batch_Params))); !ok {
			return
		}
	}
	for seq in ([2]int{SEQ, QWEN4_QSA_TOP_K + 11}) {
		pools := seq / QWEN4_QSA_KPOOL
		scores := make([]f32, ROWS*pools, context.temp_allocator)
		for &score, index in scores {
			row, p := index/pools, index%pools
			if p >= (seq-TOKENS+BASE+row+1)/QWEN4_QSA_KPOOL {
				score = math.NEG_INF_F32
				continue
			}
			mixed := (p*7919) % 3001
			switch row % KINDS {
			case 0: // different scores
				score = f32(mixed+1) * 0.01
			case 1: // ties at the cutoff, small bins
				score = f32(mixed%100) * 0.1
			case 2: // fewer positive pools than the list holds
				score = f32(mixed) if mixed < 200 else 0
			case 3:
				score = 0
			case 4: // more pools above the cutoff bin than below it
				score = 1.0 if p%6 == 0 else f32(p%7) * 0.05
			case 5: // different scores, all in one bin
				score = 1.0 + f32(mixed)*0.00005
			case 6: // too few valid pools
				score = f32(mixed) if mixed < 300 else math.nan_f32()
			case 8: // above and below the window of the first histogram
				score = 1e6 + f32(mixed)
			case 9:
				score = f32(mixed) * 1e-9
			case 7: // all the ties of the cutoff are selected
				score = 2.0 if p < QWEN4_QSA_POOL_TOP_K/2 else (1.0 if p >= pools-300 && p < pools-300+QWEN4_QSA_POOL_TOP_K/2 else 0.5)
			}
		}
		score_buf, s_ok := qwen4_upload_f32(t, &ctx, scores)
		if !s_ok {
			return
		}
		defer destroy_buffer(&ctx, &score_buf)
		lists: [2]Buffer
		defer for &b in lists { destroy_buffer(&ctx, &b) }
		words: [2][]u32
		for &pipeline, index in pipelines {
			ok: bool
			if lists[index], ok = qwen4_buffer_create(t, &ctx, u64(TOKENS*LIST_STRIDE*size_of(u32)), .Readback); !ok {
				return
			}
			words[index] = ([^]u32)(lists[index].mapped)[:TOKENS*LIST_STRIDE]
			slice.fill(words[index], 0xabababab)
			buffers: [16]^Buffer
			for &buffer in buffers { buffer = &score_buf }
			buffers[13] = &lists[index]
			params := qwen4_qsa_batch_params(3, seq, seq-TOKENS, TOKENS)
			params.token_base, params.slice_rows, params.score_row = BASE, ROWS, BASE
			command, command_err := cmd_begin(&ctx)
			if !testing.expect_value(t, command_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
				return
			}
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&command, 1, ROWS)
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
		}
		for want, index in words[0] {
			if !testing.expectf(t, words[1][index] == want, "seq %d row %d word %d: %d, want %d", seq, index/LIST_STRIDE-BASE, index%LIST_STRIDE, words[1][index], want) {
				break
			}
		}
		testing.expect(t, words[0][BASE*LIST_STRIDE] == (0xabababab if seq < SEQ else QWEN4_QSA_TOP_K+u32((seq-TOKENS+BASE+1)%QWEN4_QSA_KPOOL)))
	}
}

// The selection must match the CPU reference at select_count 128 with the
// real kpool 16. The rows cover both refined and exact searches, the fast emit
// path, and the slow path.
@(test)
qwen4_qsa_select_matches_cpu_at_128 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA select CPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	KPOOL :: 16
	TOP_K :: 2048
	POOL_TOP_K :: 512
	SELECT_COUNT :: 128
	POOLS :: 5625
	SEQ :: POOLS*KPOOL + 7
	BASE :: 2
	ROWS :: 4
	TOKENS :: BASE + ROWS + 1
	POS_OFFSET :: SEQ - TOKENS
	LIST_STRIDE :: TOP_K + KPOOL
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "qsa_select.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	scores := make([]f32, ROWS*POOLS, context.temp_allocator)
	for &score in scores {
		score = 0.0
	}
	// Row 0: refined search with distinct scores and the fast emit path.
	for k in 0 ..< 400 {
		p := (k*7919 + 17) % POOLS
		scores[0*POOLS + p] = 100.0 + f32(k)*0.25
	}
	// Row 1: refined search with 400 ties at the cutoff and the slow path.
	for k in 0 ..< 100 {
		scores[1*POOLS + k] = 50.0 + f32(k)*0.5
	}
	for p in 1000 ..< 1400 {
		scores[1*POOLS + p] = 10.0
	}
	// Row 2: all zero scores with hidden NaN and -Inf values. The zero cutoff
	// gives the exact search and the slow path.
	for p in 0 ..< 20 {
		scores[2*POOLS + p] = (p & 1) == 0 ? math.nan_f32() : -math.INF_F32
	}
	// Row 3: refined search with 28 cutoff ties, all selected, and the fast
	// emit path.
	for k in 0 ..< 100 {
		scores[3*POOLS + k] = 50.0 + f32(k)*0.5
	}
	for p in 2000 ..< 2028 {
		scores[3*POOLS + p] = 10.0
	}
	score_buf, s_ok := qwen4_upload_f32(t, &ctx, scores)
	if !s_ok {
		return
	}
	defer destroy_buffer(&ctx, &score_buf)
	list_words := make([]u32, TOKENS*LIST_STRIDE, context.temp_allocator)
	slice.fill(list_words, 0xabababab)
	list_buf, l_ok := qwen4_buffer_create(t, &ctx, u64(len(list_words)*size_of(u32)), .Readback)
	if !l_ok {
		return
	}
	defer destroy_buffer(&ctx, &list_buf)
	slice.fill(([^]u32)(list_buf.mapped)[:len(list_words)], 0xabababab)
	buffers: [16]^Buffer
	for &buffer in buffers {
		buffer = &score_buf
	}
	buffers[12], buffers[13] = &score_buf, &list_buf
	params := qwen4_qsa_batch_params(3, SEQ, POS_OFFSET, TOKENS)
	params.kpool = KPOOL
	params.top_k = TOP_K
	params.pool_top_k = POOL_TOP_K
	params.token_base = BASE
	params.slice_rows = ROWS
	params.score_row = BASE
	command, command_err := cmd_begin(&ctx)
	if !testing.expect_value(t, command_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&command)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
		return
	}
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, 1, ROWS)
	cmd_barrier_host_read(&command)
	if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
		return
	}

	got := ([^]u32)(list_buf.mapped)[:len(list_words)]
	for row in 0 ..< ROWS {
		token := BASE + row
		visible := POS_OFFSET + token + 1
		pool_count := visible / KPOOL
		tail := visible - pool_count*KPOOL
		if !testing.expectf(t, pool_count == POOLS, "row %d: %d pools, want %d", row, pool_count, POOLS) {
			return
		}
		row_scores := scores[row*POOLS:][:pool_count]
		selected := make([]int, POOL_TOP_K, context.temp_allocator)
		working := make([]f32, pool_count, context.temp_allocator)
		count := cpu.qwen4_qsa_select_pools(selected, row_scores, working, nil, pool_count, TOP_K, KPOOL)
		if !testing.expectf(t, count == SELECT_COUNT, "row %d: selected %d pools, want %d", row, count, SELECT_COUNT) {
			return
		}
		slice.sort(selected[:count])
		base := token*LIST_STRIDE
		list_words[base] = u32(count*KPOOL + tail)
		for i in 0 ..< count {
			first := selected[i]*KPOOL
			out := base + 1 + i*KPOOL
			for m in 0 ..< KPOOL {
				list_words[out + m] = u32(first + m)
			}
		}
		for m in 0 ..< tail {
			list_words[base + 1 + count*KPOOL + m] = u32(pool_count*KPOOL + m)
		}
	}
	for value, index in got {
		if !testing.expectf(t, value == list_words[index], "word %d (token %d word %d): %d, want %d", index, index/LIST_STRIDE, index%LIST_STRIDE, value, list_words[index]) {
			break
		}
	}
}
