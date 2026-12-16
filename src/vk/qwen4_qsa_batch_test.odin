package vk

// Parity and benchmark tests for the batched Wave64 QSA shader
// (qwen4_qsa_batch.comp): T tokens at pos_offset, checked token-by-token
// against the sequential M=1 CPU reference (cpu.qwen4_qsa_* helpers and the
// reference attention from qwen4_qsa_test.odin).

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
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
}

#assert(size_of(Qwen4_QSA_Batch_Params) == 100)

QWEN4_QSA_BATCH_TOLERANCE :: f32(1.0e-5)
QWEN4_QSA_BATCH_LAYERS :: 10
QWEN4_QSA_BATCH_BENCH_PASSES :: 3

qwen4_qsa_batch_list_stride :: proc(seq_len: int) -> int {
	return seq_len <= QWEN4_QSA_TOP_K ? 1 : QWEN4_QSA_TOP_K+QWEN4_QSA_KPOOL
}

qwen4_qsa_batch_expect_token_list :: proc(t: ^testing.T, row: int, got: []u32, expected: []bool) {
	count := 0
	for selected, position in expected {
		if selected {
			if !testing.expectf(t, got[count+1] == u32(position), "row %d position %d: got %d, want %d", row, count, got[count+1], position) {
				return
			}
			count += 1
		}
	}
	testing.expect_value(t, got[0], u32(count))
}

@(test)
qwen4_qsa_decode_op2_pool_groups_match :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA decode op2 test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	MAX_SEQ :: 9216
	MAX_POOLS :: MAX_SEQ/QWEN4_QSA_KPOOL
	RANK_TILE :: 256
	SCRATCH_WORDS :: MAX_POOLS+((MAX_POOLS+RANK_TILE-1)/RANK_TILE)*RANK_TILE+2
	LIST_WORDS :: QWEN4_QSA_TOP_K+QWEN4_QSA_KPOOL
	INDEX_F16 :: u32(0x2000_0000)
	query_data: [QWEN4_QSA_IDX_HEADS*QWEN4_QSA_IDX_DIM]f32
	for &value, index in query_data {
		head := index/QWEN4_QSA_IDX_DIM
		value = f32((index%8+1)*(head+1))*0.0625
		if head%2 != 0 {
			value = -value
		}
	}
	key_data := make([]f32, MAX_POOLS*QWEN4_QSA_IDX_DIM)
	defer delete(key_data)
	packed_keys := make([]u16, len(key_data))
	defer delete(packed_keys)
	for &value, index in key_data {
		pool := index/QWEN4_QSA_IDX_DIM
		dim := index%QWEN4_QSA_IDX_DIM
		value = f32((pool%17-8)*(dim%9+1))*0.001953125
		packed_keys[index] = quant.f32_to_f16(value)
	}
	query, query_ok := qwen4_upload_f32(t, &ctx, query_data[:])
	if !query_ok {
		return
	}
	defer destroy_buffer(&ctx, &query)
	keys, keys_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(packed_keys))
	if !keys_ok {
		return
	}
	defer destroy_buffer(&ctx, &keys)
	scratch, scratch_ok := qwen4_buffer_create(t, &ctx, SCRATCH_WORDS*size_of(u32), .Device_Local)
	if !scratch_ok {
		return
	}
	defer destroy_buffer(&ctx, &scratch)
	list, list_ok := qwen4_buffer_create(t, &ctx, LIST_WORDS*size_of(u32), .Readback)
	if !list_ok {
		return
	}
	defer destroy_buffer(&ctx, &list)
	queries, query_err := create_timestamp_queries(&ctx, 2)
	if !testing.expect_value(t, query_err, Vk_Error.None) {
		return
	}
	defer destroy_timestamp_queries(&ctx, &queries)

	buffers: [16]^Buffer
	for &buffer in buffers {
		buffer = &scratch
	}
	buffers[7] = &query
	buffers[11] = &keys
	buffers[13] = &list
	token_list := slice.from_ptr((^u32)(list.mapped), LIST_WORDS)
	scores, baseline, expected_scores, work, unwritten_scores: [MAX_POOLS]f32
	for &score in unwritten_scores {
		score = -1
	}
	expected_mask: [MAX_SEQ]bool
	selected: [QWEN4_QSA_POOL_TOP_K]int
	for visible in ([?]int{2047, 2048, 2049, 2050, 2051, 2052, 4100, 8192, 8197, 9215, MAX_SEQ}) {
		pools := visible/QWEN4_QSA_KPOOL
		tiles := (pools+RANK_TILE-1)/RANK_TILE
		cpu.qwen4_qsa_scores(expected_scores[:], query_data[:], key_data, nil, pools, QWEN4_QSA_IDX_HEADS, QWEN4_QSA_IDX_DIM)
		count := cpu.qwen4_qsa_select_pools(selected[:], expected_scores[:], work[:], nil, pools, QWEN4_QSA_TOP_K, QWEN4_QSA_KPOOL)
		slice.zero(expected_mask[:visible])
		for pool in selected[:count] {
			for token in pool*QWEN4_QSA_KPOOL..<(pool+1)*QWEN4_QSA_KPOOL {
				expected_mask[token] = true
			}
		}
		for token in pools*QWEN4_QSA_KPOOL..<visible {
			expected_mask[token] = true
		}
		for pools_per_group in ([?]int{1, 4, 8}) {
			groups := u32((pools+pools_per_group-1)/pools_per_group)
			if !testing.expect_value(t, upload_bytes(&ctx, &scratch, slice.to_bytes(unwritten_scores[:pools])), Vk_Error.None) {
				return
			}
			slice.zero(token_list)
			command, begin_err := cmd_begin(&ctx)
			if !testing.expect_value(t, begin_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
				return
			}
			cmd_reset_timestamps(&command, &queries)
			params := qwen4_qsa_batch_params(2 | INDEX_F16, visible, visible-1, 1)
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&command, groups)
			cmd_barrier_compute(&command)
			cmd_write_timestamp(&command, &queries, 0)
			cmd_dispatch(&command, groups)
			cmd_barrier_compute(&command)
			cmd_write_timestamp(&command, &queries, 1)
			if visible > QWEN4_QSA_TOP_K && tiles > 4 {
				for grid, index in ([3]u32{u32(tiles), 1, u32(tiles)}) {
					params.operation = u32(7+index) | INDEX_F16
					cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
					cmd_dispatch(&command, grid)
					cmd_barrier_compute(&command)
				}
			} else if visible > QWEN4_QSA_TOP_K {
				params.operation = 3 | INDEX_F16
				cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, 1)
			}
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
			if !testing.expect_value(t, download_bytes(&ctx, &scratch, slice.to_bytes(scores[:pools])), Vk_Error.None) {
				return
			}
			if queries.valid && visible >= 8192 {
				nanos, timing_err := elapsed_ns(&ctx, queries, 0, 1)
				if testing.expect_value(t, timing_err, Vk_Error.None) {
					fmt.printfln("QSA plain decode op2, context %d, %d pools/group, %d groups: %d ns", visible, pools_per_group, groups, nanos)
				}
			}
			if pools_per_group == 1 {
				copy(baseline[:pools], scores[:pools])
				qwen4_qsa_batch_expect_max_abs(t, scores[:pools], expected_scores[:pools], fmt.tprintf("QSA op2 context %d", visible))
			} else {
				for score, pool in scores[:pools] {
					if !testing.expectf(t, transmute(u32)score == transmute(u32)baseline[pool],
					   "context %d, %d pools/group, pool %d: %g vs %g", visible, pools_per_group, pool, score, baseline[pool]) {
						return
					}
				}
			}
			if visible > QWEN4_QSA_TOP_K {
				qwen4_qsa_batch_expect_token_list(t, 0, token_list, expected_mask[:visible])
			}
		}
	}
}

@(test)
qwen4_qsa_batch_long_pool_rank_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA pool rank test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	seq_len :: 65_541
	token_count :: 4
	pools :: seq_len/QWEN4_QSA_KPOOL
	list_stride :: QWEN4_QSA_TOP_K+QWEN4_QSA_KPOOL
	scores := make([]f32, token_count*pools)
	defer delete(scores)
	for pool in 0 ..< pools {
		switch {
		case pool%317 == 0:
			scores[pool] = math.INF_F32
		case pool%313 == 0:
			scores[pool] = transmute(f32)u32(0x7fc0_0000)
		case pool%311 == 0:
			scores[pool] = -math.INF_F32
		case:
			scores[pool] = f32(pool%13-6)
		}
		scores[pools+pool] = -math.INF_F32
		scores[2*pools+pool] = transmute(f32)u32(0x7fc0_0000)
		scores[3*pools+pool] = transmute(f32)(u32(0x3f80_0000) + u32(pool%113))
	}
	scores[pools+1] = -2
	scores[pools+64] = -1
	scores_buffer, scores_ok := qwen4_upload_f32(t, &ctx, scores)
	if !scores_ok {
		return
	}
	defer destroy_buffer(&ctx, &scores_buffer)
	list, list_err := create_buffer(&ctx, token_count*list_stride*size_of(u32), .Readback)
	if !testing.expect_value(t, list_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(&ctx, &list)
	buffers: [16]^Buffer
	for &buffer in buffers {
		buffer = &scores_buffer
	}
	buffers[13] = &list
	command, command_err := cmd_begin(&ctx)
	if !testing.expect_value(t, command_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&command)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
		return
	}
	params := qwen4_qsa_batch_params(3, seq_len, seq_len-token_count, token_count)
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, 1, token_count)
	cmd_barrier_host_read(&command)
	if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
		return
	}

	working_scores := make([]f32, pools)
	defer delete(working_scores)
	expected := make([]bool, seq_len)
	defer delete(expected)
	actual := slice.from_ptr((^u32)(list.mapped), token_count*list_stride)
	for row in 0 ..< token_count {
		visible := seq_len-token_count+row+1
		visible_pools := visible/QWEN4_QSA_KPOOL
		selected: [QWEN4_QSA_POOL_TOP_K]int
		count := cpu.qwen4_qsa_select_pools(
			selected[:], scores[row*pools:][:pools], working_scores, nil,
			visible_pools, QWEN4_QSA_TOP_K, QWEN4_QSA_KPOOL,
		)
		slice.zero(expected)
		for pool in selected[:count] {
			for position in pool*QWEN4_QSA_KPOOL ..< (pool+1)*QWEN4_QSA_KPOOL {
				expected[position] = true
			}
		}
		for position in visible_pools*QWEN4_QSA_KPOOL ..< visible {
			expected[position] = true
		}
		qwen4_qsa_batch_expect_token_list(t, row, actual[row*list_stride:][:list_stride], expected[:visible])
		qwen4_qsa_tiled_rank_expect(t, &ctx, &pipeline, scores[row*pools:][:visible_pools], expected[:visible])
	}
}

qwen4_qsa_tiled_rank_expect :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	scores: []f32,
	expected: []bool,
) {
	TILE :: 256
	tiles := (len(scores)+TILE-1)/TILE
	words := make([]f32, len(scores)+tiles*TILE+2)
	defer delete(words)
	copy(words, scores)
	scratch, ok := qwen4_upload_f32(t, ctx, words)
	if !ok {
		return
	}
	defer destroy_buffer(ctx, &scratch)
	list_words := qwen4_qsa_batch_list_stride(len(expected))
	list, list_err := create_buffer(ctx, u64(list_words)*size_of(u32), .Readback)
	if !testing.expect_value(t, list_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(ctx, &list)
	buffers: [16]^Buffer
	for &buffer in buffers {
		buffer = &scratch
	}
	buffers[13] = &list
	command, begin_err := cmd_begin(ctx)
	if !testing.expect_value(t, begin_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&command)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
		return
	}
	params := qwen4_qsa_batch_params(7, len(expected), len(expected)-1, 1)
	for groups, index in ([3]u32{u32(tiles), 1, u32(tiles)}) {
		params.operation = u32(7+index)
		cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
		cmd_dispatch(&command, groups)
		cmd_barrier_compute(&command)
	}
	cmd_barrier_host_read(&command)
	if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
		return
	}
	qwen4_qsa_batch_expect_token_list(t, 0, slice.from_ptr((^u32)(list.mapped), list_words), expected)
}

qwen4_qsa_batch_expect_max_abs :: proc(t: ^testing.T, got, want: []f32, label: string) {
	qwen4_qsa_batch_expect_error(t, got, want, label, QWEN4_QSA_BATCH_TOLERANCE)
}

qwen4_qsa_batch_expect_error :: proc(t: ^testing.T, got, want: []f32, label: string, tolerance: f32) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	max_error: f32
	worst := 0
	for i in 0..<len(want) {
		error := math.abs(got[i] - want[i])
		if math.is_nan(error) {
			testing.expectf(t, false, "%s: non-finite comparison at %d (got %v, want %v)", label, i, got[i], want[i])
			return
		}
		if error > max_error {
			max_error = error
			worst = i
		}
	}
	fmt.printfln("%s: max_abs_err=%v at %d", label, max_error, worst)
	testing.expectf(
		t,
		max_error <= tolerance,
		"%s: max_abs_err=%v at %d exceeds %v (got %v, want %v)",
		label,
		max_error,
		worst,
		tolerance,
		got[worst],
		want[worst],
	)
}

qwen4_qsa_batch_norms :: proc(head_dim, idx_dim: int) -> (q_norm, k_norm, iq_norm, ik_norm: []f32) {
	q_norm = make([]f32, head_dim)
	k_norm = make([]f32, head_dim)
	iq_norm = make([]f32, idx_dim)
	ik_norm = make([]f32, idx_dim)
	for i in 0..<head_dim {
		q_norm[i] = 0.85 + f32(i%13)*0.0125
		k_norm[i] = 0.9 + f32(i%11)*0.01
	}
	for i in 0..<idx_dim {
		iq_norm[i] = 0.9 + f32(i%7)*0.015
		ik_norm[i] = 0.88 + f32(i%9)*0.0125
	}
	return
}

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

@(test)
qwen4_qsa_split_decode_short_matches_serial :: proc(t: ^testing.T) {
	qwen4_qsa_split_decode_matches_serial(t, {37, 257})
}

@(test)
qwen4_qsa_split_decode_long_matches_serial :: proc(t: ^testing.T) {
	qwen4_qsa_split_decode_matches_serial(t, {
		QWEN4_QSA_TOP_K, QWEN4_QSA_TOP_K+1, QWEN4_QSA_TOP_K+QWEN4_QSA_KPOOL, 32_767, 32_768,
	})
}

qwen4_qsa_split_decode_matches_serial :: proc(t: ^testing.T, context_lengths: []int) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA split decode test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	SPLIT_SIZE :: 32
	LIST_WORDS :: QWEN4_QSA_TOP_K+QWEN4_QSA_KPOOL
	MAX_SPLITS :: (LIST_WORDS-1+SPLIT_SIZE-1)/SPLIT_SIZE
	SCRATCH_WORDS :: MAX_SPLITS*QWEN4_QSA_N_HEAD*(QWEN4_QSA_HEAD_DIM+2)
	Q_WIDTH :: QWEN4_QSA_N_HEAD*QWEN4_QSA_HEAD_DIM
	KV_WIDTH :: QWEN4_QSA_N_HEAD_KV*QWEN4_QSA_HEAD_DIM
	FLAGS :: u32(0xc000_0000)

	q_packed: [2*Q_WIDTH]f32
	qwen4_fill_random(q_packed[:], 0xa501, 4)
	query, query_ok := qwen4_upload_f32(t, &ctx, q_packed[:])
	if !query_ok {
		return
	}
	defer destroy_buffer(&ctx, &query)
	max_seq := context_lengths[len(context_lengths)-1]
	cache_data := make([]u16, max_seq*KV_WIDTH)
	defer delete(cache_data)
	kv: [2]Buffer
	defer {
		for &buffer in kv {
			destroy_buffer(&ctx, &buffer)
		}
	}
	rng := u32(0xa502)
	for &buffer in kv {
		for &component in cache_data {
			component = quant.f32_to_f16(qwen4_rand(&rng))
		}
		ok: bool
		buffer, ok = qwen4_upload_raw(t, &ctx, slice.to_bytes(cache_data))
		if !ok {
			return
		}
	}
	scratch, scratch_ok := qwen4_buffer_create(t, &ctx, SCRATCH_WORDS*size_of(f32), .Device_Local)
	if !scratch_ok {
		return
	}
	defer destroy_buffer(&ctx, &scratch)
	list, list_ok := qwen4_buffer_create(t, &ctx, LIST_WORDS*size_of(u32), .Device_Local)
	if !list_ok {
		return
	}
	defer destroy_buffer(&ctx, &list)
	output, output_ok := qwen4_buffer_create(t, &ctx, Q_WIDTH*size_of(f32), .Readback)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output)
	buffers: [16]^Buffer
	for &buffer in buffers {
		buffer = &query
	}
	buffers[5] = &kv[0]
	buffers[6] = &kv[1]
	buffers[12] = &scratch
	buffers[13] = &list
	buffers[14] = &output

	scores := make([]f32, max_seq/QWEN4_QSA_KPOOL)
	defer delete(scores)
	for visible in context_lengths {
		sparse := visible > QWEN4_QSA_TOP_K
		if sparse {
			visible_scores := scores[:visible/QWEN4_QSA_KPOOL]
			for &score, pool in visible_scores {
				score = f32((pool*37)%101)
				if visible == 32_768 && pool%31 != 0 {
					score = -math.INF_F32
				}
			}
			if !testing.expect_value(t, upload_bytes(&ctx, &scratch, slice.to_bytes(visible_scores)), Vk_Error.None) {
				return
			}
		}
		serial: [Q_WIDTH]f32
		for pass in 0 ..< 5 {
			split_decode := pass == 1 || pass == 2 || pass == 3
			command, command_err := cmd_begin(&ctx)
			if !testing.expect_value(t, command_err, Vk_Error.None) {
				return
			}
			defer cmd_cancel(&command)
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, buffers[:]), Vk_Error.None) {
				return
			}
			params := qwen4_qsa_batch_params(FLAGS|4, visible, visible-1, 1)
			if pass == 0 && sparse {
				params.operation = FLAGS|3
				cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, 1)
				cmd_barrier_compute(&command)
			}
			params.operation = FLAGS|4
			groups := u32(QWEN4_QSA_N_HEAD)
			if pass == 4 {
				params.operation = FLAGS|12
				groups /= 8
			}
			if split_decode {
				count_bound := min(visible, QWEN4_QSA_TOP_K+visible%QWEN4_QSA_KPOOL)
				params.operation = FLAGS|5
				partition_groups := groups
				if pass == 2 {
					params.operation = FLAGS|11
					partition_groups /= 4
				} else if pass == 3 {
					params.operation = FLAGS|13
					partition_groups /= 8
				}
				cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, partition_groups, 1, u32((count_bound+SPLIT_SIZE-1)/SPLIT_SIZE))
				cmd_barrier_compute(&command)
				params.operation = FLAGS | (u32(14) if pass == 3 else u32(6))
			}
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&command, groups, 1, 4 if pass == 3 else 1)
			cmd_barrier_host_read(&command)
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
			got := slice.from_ptr((^f32)(output.mapped), Q_WIDTH)
			if pass != 0 {
				qwen4_qsa_batch_expect_max_abs(t, got, serial[:], fmt.tprintf("attention pass %d at context %d", pass, visible))
			} else {
				copy(serial[:], got)
			}
		}
	}
}

qwen4_qsa_batch_run_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	pos_offset, token_count: int,
	seed: u32,
	index_f16 := false,
	op2_tiled := false,
	slices := 1,
) {
	seq_len := pos_offset + token_count
	kv_dim := QWEN4_QSA_N_HEAD_KV * QWEN4_QSA_HEAD_DIM
	q_count := QWEN4_QSA_N_HEAD * QWEN4_QSA_HEAD_DIM
	idx_q_count := QWEN4_QSA_IDX_HEADS * QWEN4_QSA_IDX_DIM
	pool_total := seq_len / QWEN4_QSA_KPOOL
	first_pool := pos_offset / QWEN4_QSA_KPOOL
	new_pools := pool_total - first_pool
	list_stride := qwen4_qsa_batch_list_stride(seq_len)
	label := fmt.aprintf("batch P0=%d T=%d packed_index=%v", pos_offset, token_count, index_f16)
	defer delete(label)

	query_raw := make([]f32, token_count*q_count)
	defer delete(query_raw)
	qwen4_fill_random(query_raw, seed, 0.2)
	gate := make([]f32, token_count*q_count)
	defer delete(gate)
	qwen4_fill_random(gate, seed+1, 0.5)
	key_raw := make([]f32, seq_len*kv_dim)
	defer delete(key_raw)
	qwen4_fill_random(key_raw, seed+2, 0.15)
	value_raw := make([]f32, seq_len*kv_dim)
	defer delete(value_raw)
	qwen4_fill_random(value_raw, seed+3, 0.2)
	index_query_raw := make([]f32, token_count*idx_q_count)
	defer delete(index_query_raw)
	qwen4_fill_random(index_query_raw, seed+4, 0.25)
	index_keys_raw := make([]f32, seq_len*QWEN4_QSA_IDX_DIM)
	defer delete(index_keys_raw)
	qwen4_fill_random(index_keys_raw, seed+5, 0.25)
	if index_f16 {
		rounding_cases := [?]u32{
			0x0000_0000, 0x8000_0000, 0x3300_0000, 0xb300_0001,
			0x3380_0000, 0x387f_e000, 0x3880_0000, 0xb880_0000,
			0x3e00_1000, 0xbe00_1001, 0x3e00_3000, 0xbe00_3000,
		}
		for bits, index in rounding_cases {
			index_keys_raw[pos_offset*QWEN4_QSA_IDX_DIM+16+index] = transmute(f32)bits
		}
	}
	q_norm, k_norm, iq_norm, ik_norm := qwen4_qsa_batch_norms(QWEN4_QSA_HEAD_DIM, QWEN4_QSA_IDX_DIM)
	defer delete(q_norm)
	defer delete(k_norm)
	defer delete(iq_norm)
	defer delete(ik_norm)

	// Expected pooled indexer keys for every complete pool in the sequence.
	pool_keys_expected := make([]f32, pool_total*QWEN4_QSA_IDX_DIM)
	defer delete(pool_keys_expected)
	pool_keys_f32: []f32
	defer delete(pool_keys_f32)
	raw_prefix_f16: []u16
	defer delete(raw_prefix_f16)
	positions := make([]int, seq_len)
	defer delete(positions)
	for &value, i in positions {
		value = i
	}
	if pool_total > 0 {
		cpu.qwen4_qsa_pool_keys(
			pool_keys_expected,
			index_keys_raw,
			ik_norm,
			positions,
			pool_total,
			QWEN4_QSA_KPOOL,
			QWEN4_QSA_IDX_DIM,
			QWEN4_QSA_N_ROT,
			{11, 11, 10, 0},
			QWEN4_QSA_FREQ_BASE,
			QWEN4_QSA_EPS,
		)
		if index_f16 {
			pool_keys_f32 = slice.clone(pool_keys_expected)
			rounded_raw := make([]f32, len(index_keys_raw))
			defer delete(rounded_raw)
			raw_prefix_f16 = make([]u16, len(index_keys_raw))
			for value, index in index_keys_raw {
				packed := quant.f32_to_f16(value)
				rounded_raw[index] = quant.f16_to_f32(packed)
				if index < pos_offset*QWEN4_QSA_IDX_DIM {
					raw_prefix_f16[index] = packed
				}
			}
			cpu.qwen4_qsa_pool_keys(
				pool_keys_expected, rounded_raw, ik_norm, positions, pool_total, QWEN4_QSA_KPOOL,
				QWEN4_QSA_IDX_DIM, QWEN4_QSA_N_ROT, {11, 11, 10, 0}, QWEN4_QSA_FREQ_BASE, QWEN4_QSA_EPS,
			)
			for &value in pool_keys_expected {
				value = quant.f16_to_f32(quant.f32_to_f16(value))
			}
		}
	}

	// CPU KV cache carrying the prefix before this batch.
	cache: cpu.KV_Cache
	if err := cpu.kv_cache_init(&cache, seq_len, QWEN4_QSA_N_HEAD_KV, QWEN4_QSA_HEAD_DIM, .F32); err != nil {
		testing.expectf(t, false, "%s: kv_cache_init: %v", label, err)
		return
	}
	defer cpu.kv_cache_destroy(&cache)
	k_row := make([]f32, kv_dim)
	defer delete(k_row)
	v_row := make([]f32, kv_dim)
	defer delete(v_row)
	for pos in 0..<pos_offset {
		copy(k_row, key_raw[pos*kv_dim:(pos+1)*kv_dim])
		copy(v_row, value_raw[pos*kv_dim:(pos+1)*kv_dim])
		cpu.rms_norm_heads(k_row, k_norm, QWEN4_QSA_N_HEAD_KV, QWEN4_QSA_HEAD_DIM, QWEN4_QSA_EPS)
		cpu.rope_neox_heads(k_row, pos, QWEN4_QSA_N_HEAD_KV, QWEN4_QSA_HEAD_DIM, QWEN4_QSA_N_ROT, QWEN4_QSA_FREQ_BASE)
		cpu.kv_cache_store(&cache, pos, k_row, v_row)
	}
	k_cache_initial := make([]u8, len(cache.k_data))
	defer delete(k_cache_initial)
	copy(k_cache_initial, cache.k_data)
	v_cache_initial := make([]u8, len(cache.v_data))
	defer delete(v_cache_initial)
	copy(v_cache_initial, cache.v_data)

	// Sequential M=1 reference for every token in the batch, in order.
	query_expected := make([]f32, token_count*q_count)
	defer delete(query_expected)
	index_query_expected := make([]f32, token_count*idx_q_count)
	defer delete(index_query_expected)
	attention_expected := make([]f32, token_count*q_count)
	defer delete(attention_expected)
	scores_expected := make([]f32, token_count*pool_total)
	defer delete(scores_expected)
	for &value in scores_expected {
		value = -math.INF_F32
	}
	mask_expected := make([]bool, token_count*seq_len)
	defer delete(mask_expected)
	pool_members := make([]int, pool_total*QWEN4_QSA_KPOOL)
	defer delete(pool_members)
	for &value, i in pool_members {
		value = i
	}
	selected := make([]int, QWEN4_QSA_POOL_TOP_K)
	defer delete(selected)
	working_scores := make([]f32, pool_total)
	defer delete(working_scores)
	visible_pools := make([]bool, pool_total)
	defer delete(visible_pools)
	mask_bool := make([]bool, seq_len)
	defer delete(mask_bool)
	tail_scratch := make([]int, seq_len)
	defer delete(tail_scratch)
	k_current := make([]f32, kv_dim)
	defer delete(k_current)
	scores_f32 := make([]f32, pool_total)
	defer delete(scores_f32)

	for local in 0..<token_count {
		pos := pos_offset + local
		visible := pos + 1
		pool_t := visible / QWEN4_QSA_KPOOL
		q_row := query_expected[local*q_count:(local+1)*q_count]
		copy(q_row, query_raw[local*q_count:(local+1)*q_count])
		copy(k_current, key_raw[pos*kv_dim:(pos+1)*kv_dim])
		cpu.qwen4_full_attention_prepare_qk(
			q_row,
			k_current,
			q_norm,
			k_norm,
			pos,
			QWEN4_QSA_N_HEAD,
			QWEN4_QSA_N_HEAD_KV,
			QWEN4_QSA_HEAD_DIM,
			QWEN4_QSA_N_ROT,
			QWEN4_QSA_FREQ_BASE,
			QWEN4_QSA_EPS,
		)
		cpu.kv_cache_store(&cache, pos, k_current, value_raw[pos*kv_dim:(pos+1)*kv_dim])

		iq_row := index_query_expected[local*idx_q_count:(local+1)*idx_q_count]
		copy(iq_row, index_query_raw[local*idx_q_count:(local+1)*idx_q_count])
		cpu.rms_norm_heads(iq_row, iq_norm, QWEN4_QSA_IDX_HEADS, QWEN4_QSA_IDX_DIM, QWEN4_QSA_EPS)
		cpu.qwen4_rope_imrope(iq_row, {pos, pos, pos, 0}, QWEN4_QSA_IDX_HEADS, QWEN4_QSA_IDX_DIM, QWEN4_QSA_N_ROT, {11, 11, 10, 0}, QWEN4_QSA_FREQ_BASE)

		if pool_t > 0 {
			scores_row := scores_expected[local*pool_total : local*pool_total+pool_t]
			cpu.qwen4_qsa_scores(scores_row, iq_row, pool_keys_expected, nil, pool_t, QWEN4_QSA_IDX_HEADS, QWEN4_QSA_IDX_DIM)
			for &value in visible_pools {
				value = true
			}
			selected_count := cpu.qwen4_qsa_select_pools(
				selected,
				scores_row,
				working_scores,
				visible_pools,
				pool_t,
				QWEN4_QSA_TOP_K,
				QWEN4_QSA_KPOOL,
			)
			tail_start := pool_t * QWEN4_QSA_KPOOL
			tail := tail_scratch[:visible-tail_start]
			for &value, i in tail {
				value = tail_start + i
			}
			for i in 0..<visible {
				mask_bool[i] = false
			}
			cpu.qwen4_qsa_build_mask(mask_bool, selected[:selected_count], pool_members, tail, visible, QWEN4_QSA_KPOOL)
			if index_f16 && visible > QWEN4_QSA_TOP_K {
				cpu.qwen4_qsa_scores(scores_f32, iq_row, pool_keys_f32, nil, pool_t, QWEN4_QSA_IDX_HEADS, QWEN4_QSA_IDX_DIM)
				count := cpu.qwen4_qsa_select_pools(selected, scores_f32, working_scores, nil, pool_t, QWEN4_QSA_TOP_K, QWEN4_QSA_KPOOL)
				overlap := 0
				for pool in selected[:count] {
					overlap += int(mask_bool[pool*QWEN4_QSA_KPOOL])
				}
				fmt.printfln("%s F16/F32 selection overlap: %d/%d pools", label, overlap, count)
				testing.expectf(t, overlap*100 >= count*99, "%s: F16 selection overlap %d/%d", label, overlap, count)
			}
		} else {
			for i in 0..<visible {
				mask_bool[i] = true
			}
		}
		copy(mask_expected[local*seq_len:][:visible], mask_bool[:visible])
		qwen4_qsa_reference_attention(
			attention_expected[local*q_count:(local+1)*q_count],
			q_row,
			gate[local*q_count:(local+1)*q_count],
			&cache,
			mask_bool,
			visible,
		)
	}

	// GPU buffers.
	query_input := query_raw
	gate_or_projection := gate
	flags: u32
	append_groups := u32(QWEN4_QSA_N_HEAD + QWEN4_QSA_N_HEAD_KV)
	if index_f16 {
		flags = 0x6000_0000
		append_groups += 1
		query_input = make([]f32, 2*len(query_raw))
		gate_or_projection = index_keys_raw[pos_offset*QWEN4_QSA_IDX_DIM:]
		for head in 0 ..< token_count*QWEN4_QSA_N_HEAD {
			plain := head*QWEN4_QSA_HEAD_DIM
			packed := 2*plain
			copy(query_input[packed:], query_raw[plain:][:QWEN4_QSA_HEAD_DIM])
			copy(query_input[packed+QWEN4_QSA_HEAD_DIM:], gate[plain:][:QWEN4_QSA_HEAD_DIM])
		}
	}
	defer if index_f16 {
		delete(query_input)
	}
	query_buffer, query_ok := qwen4_upload_f32(t, ctx, query_input)
	if !query_ok {
		return
	}
	defer destroy_buffer(ctx, &query_buffer)
	key_buffer, key_ok := qwen4_upload_f32(t, ctx, key_raw[pos_offset*kv_dim:])
	if !key_ok {
		return
	}
	defer destroy_buffer(ctx, &key_buffer)
	value_buffer, value_ok := qwen4_upload_f32(t, ctx, value_raw[pos_offset*kv_dim:])
	if !value_ok {
		return
	}
	defer destroy_buffer(ctx, &value_buffer)
	q_norm_buffer, q_norm_ok := qwen4_upload_f32(t, ctx, q_norm)
	if !q_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &q_norm_buffer)
	k_norm_buffer, k_norm_ok := qwen4_upload_f32(t, ctx, k_norm)
	if !k_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &k_norm_buffer)
	k_cache_buffer, k_cache_ok := qwen4_upload_raw(t, ctx, k_cache_initial)
	if !k_cache_ok {
		return
	}
	defer destroy_buffer(ctx, &k_cache_buffer)
	v_cache_buffer, v_cache_ok := qwen4_upload_raw(t, ctx, v_cache_initial)
	if !v_cache_ok {
		return
	}
	defer destroy_buffer(ctx, &v_cache_buffer)
	index_query_buffer, iq_ok := qwen4_upload_f32(t, ctx, index_query_raw)
	if !iq_ok {
		return
	}
	defer destroy_buffer(ctx, &index_query_buffer)
	raw_bytes := slice.to_bytes(raw_prefix_f16) if index_f16 else slice.to_bytes(index_keys_raw)
	index_keys_buffer, ik_ok := qwen4_upload_raw(t, ctx, raw_bytes)
	if !ik_ok {
		return
	}
	defer destroy_buffer(ctx, &index_keys_buffer)
	iq_norm_buffer, iq_norm_ok := qwen4_upload_f32(t, ctx, iq_norm)
	if !iq_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &iq_norm_buffer)
	ik_norm_buffer, ik_norm_ok := qwen4_upload_f32(t, ctx, ik_norm)
	if !ik_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &ik_norm_buffer)
	pool_elements := pool_total*QWEN4_QSA_IDX_DIM
	pool_words := pool_elements/2 if index_f16 else pool_elements
	pool_keys_initial := make([]f32, pool_words)
	defer delete(pool_keys_initial)
	prefix := pool_keys_expected[:first_pool*QWEN4_QSA_IDX_DIM]
	if index_f16 {
		packed := slice.reinterpret([]u16, pool_keys_initial)
		for value, index in prefix {
			packed[index] = quant.f32_to_f16(value)
		}
	} else {
		copy(pool_keys_initial, prefix)
	}
	pool_keys_buffer, pool_keys_ok := qwen4_upload_f32(t, ctx, pool_keys_initial)
	if !pool_keys_ok {
		return
	}
	defer destroy_buffer(ctx, &pool_keys_buffer)
	scores_zero := make([]f32, token_count*pool_total)
	defer delete(scores_zero)
	scores_buffer, scores_ok := qwen4_upload_f32(t, ctx, scores_zero)
	if !scores_ok {
		return
	}
	defer destroy_buffer(ctx, &scores_buffer)
	list_zero := make([]u32, token_count*list_stride)
	defer delete(list_zero)
	list_buffer, list_ok := qwen4_upload_raw(t, ctx, slice.to_bytes(list_zero))
	if !list_ok {
		return
	}
	defer destroy_buffer(ctx, &list_buffer)
	attention_zero := make([]f32, token_count*q_count)
	defer delete(attention_zero)
	attention_buffer, attention_ok := qwen4_upload_f32(t, ctx, attention_zero)
	if !attention_ok {
		return
	}
	defer destroy_buffer(ctx, &attention_buffer)
	gate_buffer, gate_ok := qwen4_upload_f32(t, ctx, gate_or_projection)
	if !gate_ok {
		return
	}
	defer destroy_buffer(ctx, &gate_buffer)

	buffers := []^Buffer{
		&query_buffer,
		&key_buffer,
		&value_buffer,
		&q_norm_buffer,
		&k_norm_buffer,
		&k_cache_buffer,
		&v_cache_buffer,
		&index_query_buffer,
		&index_keys_buffer,
		&iq_norm_buffer,
		&ik_norm_buffer,
		&pool_keys_buffer,
		&scores_buffer,
		&list_buffer,
		&attention_buffer,
		&gate_buffer,
	}
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "%s: cmd_begin: %s", label, vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "%s: bind: %s", label, vk_error_string(bind_err))
		return
	}
	params := qwen4_qsa_batch_params(0, seq_len, pos_offset, token_count)
	op2_x := u32(pool_total)
	op2_y := u32(token_count)
	if op2_tiled && pool_total > 0 {
		op2_y = u32((token_count + 3) / 4)
		op2_x = u32((pool_total + 63) / 64)
		if op2_x < 1 {
			op2_x = 1
		}
	}
	groups := [5][2]u32{
		{append_groups, u32(token_count)},
		{u32(QWEN4_QSA_IDX_HEADS + new_pools), u32(token_count)},
		{op2_x, op2_y},
		{1, u32(token_count)},
		{QWEN4_QSA_N_HEAD, u32(token_count)},
	}
	for op in 0..<2 {
		params.operation = u32(op) | flags
		cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
		cmd_dispatch(&command, groups[op][0], groups[op][1])
		cmd_barrier_compute(&command)
	}
	// Ops 2-4 run per token slice, as the prefill host records them.
	slice_rows := max(1, (token_count + slices - 1) / max(slices, 1))
	for base := 0; base < token_count; base += slice_rows {
		rows := min(slice_rows, token_count - base)
		params.token_base = u32(base)
		params.slice_rows = slices > 1 ? u32(rows) : 0
		for op in 2..<5 {
			gx, gy := groups[op][0], u32(rows)
			if op == 2 && op2_tiled && pool_total > 0 {
				gy = u32((rows + 3) / 4)
			}
			if slices <= 1 {
				gy = groups[op][1]
			}
			params.operation = u32(op) | flags
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&command, gx, gy)
			cmd_barrier_compute(&command)
		}
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "%s: submit: %s", label, vk_error_string(submit_err))
		return
	}

	// Parity checks against the sequential reference.
	if index_f16 {
		raw_got := make([]u16, len(raw_prefix_f16))
		defer delete(raw_got)
		if !testing.expect_value(t, download_bytes(ctx, &index_keys_buffer, slice.to_bytes(raw_got)), Vk_Error.None) {
			return
		}
		for value, index in raw_got {
			source := index_keys_raw[index]
			expected := quant.f32_to_f16(source)
			if !testing.expectf(t, value == expected, "%s: packed index key %d from %g: got %#06x, want %#06x", label, index, source, value, expected) {
				return
			}
		}
	}
	if ctx.caps.subgroup_size == 64 {
		query_got, query_ok2 := qwen4_download_f32(t, ctx, &query_buffer, len(query_input))
		if !query_ok2 {
			return
		}
		defer delete(query_got)
		if index_f16 {
			for head in 0 ..< token_count*QWEN4_QSA_N_HEAD {
				plain := head*QWEN4_QSA_HEAD_DIM
				copy(query_got[plain:], query_got[2*plain:][:QWEN4_QSA_HEAD_DIM])
			}
		}
		qwen4_qsa_batch_expect_max_abs(t, query_got[:len(query_raw)], query_expected, fmt.tprintf("%s Q norm+RoPE", label))
		k_got, k_ok := qwen4_download_f32(t, ctx, &k_cache_buffer, seq_len*kv_dim)
		if !k_ok {
			return
		}
		defer delete(k_got)
		qwen4_qsa_batch_expect_max_abs(t, k_got, slice.reinterpret([]f32, cache.k_data), fmt.tprintf("%s K cache", label))
		v_got, v_ok := qwen4_download_f32(t, ctx, &v_cache_buffer, seq_len*kv_dim)
		if !v_ok {
			return
		}
		defer delete(v_got)
		qwen4_qsa_batch_expect_max_abs(t, v_got, slice.reinterpret([]f32, cache.v_data), fmt.tprintf("%s V cache", label))
		iq_got, iq_ok2 := qwen4_download_f32(t, ctx, &index_query_buffer, token_count*idx_q_count)
		if !iq_ok2 {
			return
		}
		defer delete(iq_got)
		qwen4_qsa_batch_expect_max_abs(t, iq_got, index_query_expected, fmt.tprintf("%s indexer Q", label))
	}
	pk_got, pk_ok := qwen4_download_f32(t, ctx, &pool_keys_buffer, pool_words)
	if !pk_ok {
		return
	}
	defer delete(pk_got)
	if index_f16 {
		unpacked := make([]f32, pool_elements)
		defer delete(unpacked)
		for value, index in slice.reinterpret([]u16, pk_got) {
			unpacked[index] = quant.f16_to_f32(value)
		}
		qwen4_qsa_batch_expect_error(t, unpacked, pool_keys_expected, fmt.tprintf("%s pool keys", label), 0.002)
	} else {
		qwen4_qsa_batch_expect_max_abs(t, pk_got, pool_keys_expected, fmt.tprintf("%s pool keys", label))
	}

	scores_got, scores_ok2 := qwen4_download_f32(t, ctx, &scores_buffer, token_count*pool_total)
	if !scores_ok2 {
		return
	}
	defer delete(scores_got)
	score_error: f32
	invalid_score_mismatches := 0
	for local in 0..<token_count {
		pool_t := (pos_offset + local + 1) / QWEN4_QSA_KPOOL
		for pool in 0..<pool_total {
			index := local*pool_total + pool
			if pool < pool_t {
				score_error = max(score_error, math.abs(scores_got[index] - scores_expected[index]))
			} else if !(scores_got[index] < -f32(1.0e30)) {
				invalid_score_mismatches += 1
			}
		}
	}
	fmt.printfln("%s scores: max_abs_err=%v invalid=%d", label, score_error, invalid_score_mismatches)
	testing.expectf(
		t,
		score_error <= (0.004 if index_f16 else QWEN4_QSA_BATCH_TOLERANCE),
		"%s scores max_abs_err=%v",
		label,
		score_error,
	)
	testing.expectf(t, invalid_score_mismatches == 0, "%s: %d causal-invalid scores not -inf", label, invalid_score_mismatches)

	list_bytes := make([]u8, token_count*list_stride*size_of(u32))
	defer delete(list_bytes)
	if err := download_bytes(ctx, &list_buffer, list_bytes); err != .None {
		testing.expectf(t, false, "%s: token list download: %s", label, vk_error_string(err))
		return
	}
	token_lists := slice.reinterpret([]u32, list_bytes)
	for row in 0 ..< token_count {
		visible := pos_offset+row+1
		if visible > QWEN4_QSA_TOP_K {
			qwen4_qsa_batch_expect_token_list(t, row, token_lists[row*list_stride:][:list_stride], mask_expected[row*seq_len:][:visible])
		}
	}

	attention_got, attention_ok2 := qwen4_download_f32(t, ctx, &attention_buffer, token_count*q_count)
	if !attention_ok2 {
		return
	}
	defer delete(attention_got)
	qwen4_qsa_batch_expect_max_abs(t, attention_got, attention_expected, fmt.tprintf("%s attention", label))
}

qwen4_qsa_batch_benchmark :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	pos_offset, token_count: int,
	seed: u32,
) -> f64 {
	seq_len := pos_offset + token_count
	kv_dim := QWEN4_QSA_N_HEAD_KV * QWEN4_QSA_HEAD_DIM
	q_count := QWEN4_QSA_N_HEAD * QWEN4_QSA_HEAD_DIM
	idx_q_count := QWEN4_QSA_IDX_HEADS * QWEN4_QSA_IDX_DIM
	pool_total := seq_len / QWEN4_QSA_KPOOL
	new_pools := pool_total - pos_offset / QWEN4_QSA_KPOOL
	list_stride := qwen4_qsa_batch_list_stride(seq_len)

	query := make([]f32, token_count*q_count)
	defer delete(query)
	qwen4_fill_random(query, seed, 0.2)
	key := make([]f32, token_count*kv_dim)
	defer delete(key)
	qwen4_fill_random(key, seed+1, 0.15)
	value := make([]f32, token_count*kv_dim)
	defer delete(value)
	qwen4_fill_random(value, seed+2, 0.2)
	gate := make([]f32, token_count*q_count)
	defer delete(gate)
	qwen4_fill_random(gate, seed+3, 0.5)
	index_query := make([]f32, token_count*idx_q_count)
	defer delete(index_query)
	qwen4_fill_random(index_query, seed+4, 0.25)
	index_keys := make([]f32, seq_len*QWEN4_QSA_IDX_DIM)
	defer delete(index_keys)
	qwen4_fill_random(index_keys, seed+5, 0.25)
	q_norm, k_norm, iq_norm, ik_norm := qwen4_qsa_batch_norms(QWEN4_QSA_HEAD_DIM, QWEN4_QSA_IDX_DIM)
	defer delete(q_norm)
	defer delete(k_norm)
	defer delete(iq_norm)
	defer delete(ik_norm)
	k_cache := make([]f32, seq_len*kv_dim)
	defer delete(k_cache)
	v_cache := make([]f32, seq_len*kv_dim)
	defer delete(v_cache)
	pool_keys := make([]f32, pool_total*QWEN4_QSA_IDX_DIM)
	defer delete(pool_keys)
	scores := make([]f32, token_count*pool_total)
	defer delete(scores)
	token_list := make([]u32, token_count*list_stride)
	defer delete(token_list)
	attention := make([]f32, token_count*q_count)
	defer delete(attention)

	query_buffer, ok1 := qwen4_upload_f32(t, ctx, query)
	if !ok1 {
		return 0
	}
	defer destroy_buffer(ctx, &query_buffer)
	key_buffer, ok2 := qwen4_upload_f32(t, ctx, key)
	if !ok2 {
		return 0
	}
	defer destroy_buffer(ctx, &key_buffer)
	value_buffer, ok3 := qwen4_upload_f32(t, ctx, value)
	if !ok3 {
		return 0
	}
	defer destroy_buffer(ctx, &value_buffer)
	q_norm_buffer, ok4 := qwen4_upload_f32(t, ctx, q_norm)
	if !ok4 {
		return 0
	}
	defer destroy_buffer(ctx, &q_norm_buffer)
	k_norm_buffer, ok5 := qwen4_upload_f32(t, ctx, k_norm)
	if !ok5 {
		return 0
	}
	defer destroy_buffer(ctx, &k_norm_buffer)
	k_cache_buffer, ok6 := qwen4_upload_f32(t, ctx, k_cache)
	if !ok6 {
		return 0
	}
	defer destroy_buffer(ctx, &k_cache_buffer)
	v_cache_buffer, ok7 := qwen4_upload_f32(t, ctx, v_cache)
	if !ok7 {
		return 0
	}
	defer destroy_buffer(ctx, &v_cache_buffer)
	iq_buffer, ok8 := qwen4_upload_f32(t, ctx, index_query)
	if !ok8 {
		return 0
	}
	defer destroy_buffer(ctx, &iq_buffer)
	ik_buffer, ok9 := qwen4_upload_f32(t, ctx, index_keys)
	if !ok9 {
		return 0
	}
	defer destroy_buffer(ctx, &ik_buffer)
	iq_norm_buffer, ok10 := qwen4_upload_f32(t, ctx, iq_norm)
	if !ok10 {
		return 0
	}
	defer destroy_buffer(ctx, &iq_norm_buffer)
	ik_norm_buffer, ok11 := qwen4_upload_f32(t, ctx, ik_norm)
	if !ok11 {
		return 0
	}
	defer destroy_buffer(ctx, &ik_norm_buffer)
	pool_keys_buffer, ok12 := qwen4_upload_f32(t, ctx, pool_keys)
	if !ok12 {
		return 0
	}
	defer destroy_buffer(ctx, &pool_keys_buffer)
	scores_buffer, ok13 := qwen4_upload_f32(t, ctx, scores)
	if !ok13 {
		return 0
	}
	defer destroy_buffer(ctx, &scores_buffer)
	list_buffer, list_ok := qwen4_upload_raw(t, ctx, slice.to_bytes(token_list))
	if !list_ok {
		return 0
	}
	defer destroy_buffer(ctx, &list_buffer)
	attention_buffer, ok14 := qwen4_upload_f32(t, ctx, attention)
	if !ok14 {
		return 0
	}
	defer destroy_buffer(ctx, &attention_buffer)
	gate_buffer, ok15 := qwen4_upload_f32(t, ctx, gate)
	if !ok15 {
		return 0
	}
	defer destroy_buffer(ctx, &gate_buffer)

	buffers := []^Buffer{
		&query_buffer,
		&key_buffer,
		&value_buffer,
		&q_norm_buffer,
		&k_norm_buffer,
		&k_cache_buffer,
		&v_cache_buffer,
		&iq_buffer,
		&ik_buffer,
		&iq_norm_buffer,
		&ik_norm_buffer,
		&pool_keys_buffer,
		&scores_buffer,
		&list_buffer,
		&attention_buffer,
		&gate_buffer,
	}
	queries, query_err := create_timestamp_queries(ctx, u32(2*QWEN4_QSA_BATCH_BENCH_PASSES))
	if query_err != .None {
		testing.expectf(t, false, "QSA batch timestamp pool: %s", vk_error_string(query_err))
		return 0
	}
	defer destroy_timestamp_queries(ctx, &queries)

	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "QSA batch bench cmd_begin: %s", vk_error_string(command_err))
		return 0
	}
	cmd_reset_timestamps(&command, &queries)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "QSA batch bench bind: %s", vk_error_string(bind_err))
		return 0
	}
	params := qwen4_qsa_batch_params(0, seq_len, pos_offset, token_count)
	groups := [5][2]u32{
		{u32(QWEN4_QSA_N_HEAD + QWEN4_QSA_N_HEAD_KV), u32(token_count)},
		{u32(QWEN4_QSA_IDX_HEADS + new_pools), u32(token_count)},
		{u32(pool_total), u32(token_count)},
		{1, u32(token_count)},
		{QWEN4_QSA_N_HEAD, u32(token_count)},
	}
	run_layers := proc(command: ^Command, pipeline: ^Qwen4_Test_Pipeline, params: ^Qwen4_QSA_Batch_Params, groups: [5][2]u32) {
		for _ in 0..<QWEN4_QSA_BATCH_LAYERS {
			for op in 0..<5 {
				params.operation = u32(op)
				cmd_push_constants(command, &pipeline.pipeline, params, u32(size_of(params^)))
				cmd_dispatch(command, groups[op][0], groups[op][1])
				cmd_barrier_compute(command)
			}
		}
	}
	// One warmup repetition of all 10 layers, then timed passes.
	run_layers(&command, pipeline, &params, groups)
	for pass in 0..<QWEN4_QSA_BATCH_BENCH_PASSES {
		cmd_write_timestamp(&command, &queries, u32(2*pass))
		run_layers(&command, pipeline, &params, groups)
		cmd_write_timestamp(&command, &queries, u32(2*pass+1))
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "QSA batch bench submit: %s", vk_error_string(submit_err))
		return 0
	}
	best_ns: u64
	for pass in 0..<QWEN4_QSA_BATCH_BENCH_PASSES {
		elapsed, elapsed_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		if elapsed_err != .None {
			testing.expectf(t, false, "QSA batch timestamp read: %s", vk_error_string(elapsed_err))
			return 0
		}
		if elapsed > 0 && (best_ns == 0 || elapsed < best_ns) {
			best_ns = elapsed
		}
	}
	testing.expect(t, best_ns > 0, "QSA batch benchmark needs a positive GPU duration")
	ms := f64(best_ns) / 1.0e6
	fmt.printfln(
		"QSA batch %d layers T=%d pos_offset=%d seq_len=%d: %v ms (best of %d passes)",
		QWEN4_QSA_BATCH_LAYERS,
		token_count,
		pos_offset,
		seq_len,
		ms,
		QWEN4_QSA_BATCH_BENCH_PASSES,
	)
	return ms
}

@(test)
qwen4_qsa_batch_matches_sequential_m1_on_rx580 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA batch GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("Qwen4 QSA batch device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 12, 4, 0xa101)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 0, 16, 0xa201)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, QWEN4_QSA_TOP_K-2, 4, 0xa401)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 2556, 4, 0xa301)
}

@(test)
qwen4_qsa_batch_packed_index_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA packed index test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 2556, 4, 0xa301, true)
}

@(test)
qwen4_qsa_batch_op2_tiled_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA tiled op2 test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 0, 13, 0xc101, true, true)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 2557, 7, 0xc201, false, true)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 2557, 7, 0xc201, true, true)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 4093, 17, 0xc301, true, true)
}

// Slicing ops 2-4 along tokens (token_base/slice_rows) must give the same
// result as one dispatch over the whole batch.
@(test)
qwen4_qsa_batch_token_slices_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA token slice test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 12, 9, 0xd101, false, false, 3)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 2557, 7, 0xd201, true, true, 3)
	qwen4_qsa_batch_run_case(t, &ctx, &pipeline, 4093, 17, 0xd301, true, true, 4)
}

@(test)
qwen4_qsa_batch_10_layers_benchmark_on_rx580 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA batch benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa.spv", 16, u32(size_of(Qwen4_QSA_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	ms4 := qwen4_qsa_batch_benchmark(t, &ctx, &pipeline, 12, 4, 0xb101)
	ms128 := qwen4_qsa_batch_benchmark(t, &ctx, &pipeline, 0, 128, 0xb201)
	fmt.printfln("QSA batch 10-layer RX580: T=4 %v ms, T=128 %v ms", ms4, ms128)
	testing.expect(t, ms4 > 0 && ms128 > 0, "QSA batch benchmarks need positive durations")
}
