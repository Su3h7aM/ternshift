package vk

// RX 580 parity tests for the final Qwen4 Wave64 attention and MoE kernels.
// CPU helpers are imported here, keeping the Vulkan runtime package acyclic.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../cpu"

Qwen4_QSA_Params :: struct #packed {
	operation:  u32,
	seq_len:    u32,
	pos_offset: u32,
	token_count: u32,
	max_seq:    u32,
	n_head:     u32,
	n_head_kv:  u32,
	head_dim:   u32,
	idx_heads:  u32,
	idx_dim:    u32,
	kpool:      u32,
	top_k:      u32,
	pool_top_k: u32,
	n_rot:      u32,
	freq_base:  f32,
	eps:        f32,
	scale:      f32,
	token_base: u32,
	slice_rows: u32,
	rope_delta: u32,
	rope_base:  u32,
	rope_h:     u32,
	rope_w:     u32,
	rope_t:     u32,
	rope_sections: u32,
}

Qwen4_GEMV_F32_Params :: struct #packed {
	n:             u32,
	k:             u32,
	output_offset: u32,
	silu_rows:     u32,
	single_row:    u32,
	reserved:      u32,
}

Qwen4_Moe_Combine_Params :: struct #packed {
	width:           u32,
	gpu_experts:     u32,
	has_cpu_partial: u32,
}

#assert(size_of(Qwen4_QSA_Params) == 100)
#assert(size_of(Qwen4_GEMV_F32_Params) == 24)
#assert(size_of(Qwen4_Moe_Combine_Params) == 12)

QWEN4_QSA_N_HEAD :: 16
QWEN4_QSA_N_HEAD_KV :: 2
QWEN4_QSA_HEAD_DIM :: 256
QWEN4_QSA_IDX_HEADS :: 4
QWEN4_QSA_IDX_DIM :: 128
QWEN4_QSA_KPOOL :: 4
QWEN4_QSA_TOP_K :: 2048
QWEN4_QSA_POOL_TOP_K :: 512
QWEN4_QSA_N_ROT :: 64
QWEN4_QSA_FREQ_BASE :: f32(1.0e7)
QWEN4_QSA_EPS :: f32(1.0e-6)
QWEN4_QSA_SCALE :: f32(1.0 / 16.0)

QWEN4_F32_GEMV_WARMUP_DISPATCHES :: 400
QWEN4_F32_GEMV_BENCH_DISPATCHES :: 50
QWEN4_F32_GEMV_BENCH_PASSES :: 3

qwen4_qsa_expect_max_abs :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	max_error: f32
	worst := 0
	for i in 0..<len(want) {
		error := math.abs(got[i] - want[i])
		if error > max_error {
			max_error = error
			worst = i
		}
	}
	fmt.printfln("%s: max_abs_err=%v at %d", label, max_error, worst)
	testing.expectf(
		t,
		max_error < 1e-4,
		"%s: max_abs_err=%v at %d (got %v, want %v)",
		label,
		max_error,
		worst,
		got[worst],
		want[worst],
	)
}

qwen4_qsa_reference_attention :: proc(
	out, query, gate: []f32,
	cache: ^cpu.KV_Cache,
	mask: []bool,
	seq_len: int,
) {
	kv_dim := QWEN4_QSA_N_HEAD_KV * QWEN4_QSA_HEAD_DIM
	k_cache := slice.reinterpret([]f32, cache.k_data)
	v_cache := slice.reinterpret([]f32, cache.v_data)
	weights := make([]f32, seq_len)
	defer delete(weights)

	for head in 0..<QWEN4_QSA_N_HEAD {
		query_base := head * QWEN4_QSA_HEAD_DIM
		kv_head_base := (head / (QWEN4_QSA_N_HEAD / QWEN4_QSA_N_HEAD_KV)) * QWEN4_QSA_HEAD_DIM
		max_score := -math.INF_F32
		for key in 0..<seq_len {
			if !mask[key] {
				continue
			}
			dot := f32(0)
			key_base := key * kv_dim + kv_head_base
			for d in 0..<QWEN4_QSA_HEAD_DIM {
				dot += query[query_base+d] * k_cache[key_base+d]
			}
			max_score = max(max_score, dot*QWEN4_QSA_SCALE)
		}

		weight_sum := f32(0)
		for key in 0..<seq_len {
			weights[key] = 0
			if !mask[key] {
				continue
			}
			dot := f32(0)
			key_base := key * kv_dim + kv_head_base
			for d in 0..<QWEN4_QSA_HEAD_DIM {
				dot += query[query_base+d] * k_cache[key_base+d]
			}
			weights[key] = math.exp_f32(dot*QWEN4_QSA_SCALE - max_score)
			weight_sum += weights[key]
		}
		inv_sum := 1.0 / weight_sum
		for d in 0..<QWEN4_QSA_HEAD_DIM {
			value := f32(0)
			for key in 0..<seq_len {
				if mask[key] {
					value += weights[key] * v_cache[key*kv_dim+kv_head_base+d]
				}
			}
			index := query_base + d
			gate_scale := 1.0 / (1.0 + math.exp_f32(-gate[index]))
			out[index] = value * inv_sum * gate_scale
		}
	}
}

qwen4_qsa_run_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	seq_len: int,
	seed: u32,
) {
	assert(seq_len > 0, "QSA sequence length must be positive")
	position := seq_len - 1
	kv_dim := QWEN4_QSA_N_HEAD_KV * QWEN4_QSA_HEAD_DIM
	q_count := QWEN4_QSA_N_HEAD * QWEN4_QSA_HEAD_DIM
	idx_query_count := QWEN4_QSA_IDX_HEADS * QWEN4_QSA_IDX_DIM
	pool_count := seq_len / QWEN4_QSA_KPOOL

	query_raw := make([]f32, q_count)
	defer delete(query_raw)
	qwen4_fill_random(query_raw, seed, 0.2)
	query_expected := make([]f32, q_count)
	defer delete(query_expected)
	copy(query_expected, query_raw)
	gate := make([]f32, q_count)
	defer delete(gate)
	qwen4_fill_random(gate, seed+1, 0.5)

	key_raw := make([]f32, seq_len*kv_dim)
	defer delete(key_raw)
	value_raw := make([]f32, seq_len*kv_dim)
	defer delete(value_raw)
	qwen4_fill_random(key_raw, seed+2, 0.15)
	qwen4_fill_random(value_raw, seed+3, 0.2)
	q_norm := make([]f32, QWEN4_QSA_HEAD_DIM)
	defer delete(q_norm)
	k_norm := make([]f32, QWEN4_QSA_HEAD_DIM)
	defer delete(k_norm)
	for i in 0..<QWEN4_QSA_HEAD_DIM {
		q_norm[i] = 0.85 + f32(i%13)*0.0125
		k_norm[i] = 0.9 + f32(i%11)*0.01
	}

	index_query_raw := make([]f32, idx_query_count)
	defer delete(index_query_raw)
	qwen4_fill_random(index_query_raw, seed+4, 0.25)
	index_query_expected := make([]f32, idx_query_count)
	defer delete(index_query_expected)
	copy(index_query_expected, index_query_raw)
	index_keys_raw := make([]f32, seq_len*QWEN4_QSA_IDX_DIM)
	defer delete(index_keys_raw)
	qwen4_fill_random(index_keys_raw, seed+5, 0.25)
	index_q_norm := make([]f32, QWEN4_QSA_IDX_DIM)
	defer delete(index_q_norm)
	index_k_norm := make([]f32, QWEN4_QSA_IDX_DIM)
	defer delete(index_k_norm)
	for i in 0..<QWEN4_QSA_IDX_DIM {
		index_q_norm[i] = 0.9 + f32(i%7)*0.015
		index_k_norm[i] = 0.88 + f32(i%9)*0.0125
	}
	pool_keys_expected := make([]f32, pool_count*QWEN4_QSA_IDX_DIM)
	defer delete(pool_keys_expected)
	positions := make([]int, seq_len)
	defer delete(positions)
	for &pos, i in positions {
		pos = i
	}

	cpu.rms_norm_heads(
		index_query_expected,
		index_q_norm,
		QWEN4_QSA_IDX_HEADS,
		QWEN4_QSA_IDX_DIM,
		QWEN4_QSA_EPS,
	)
	cpu.qwen4_rope_imrope(
		index_query_expected,
		{position, position, position, 0},
		QWEN4_QSA_IDX_HEADS,
		QWEN4_QSA_IDX_DIM,
		QWEN4_QSA_N_ROT,
		{11, 11, 10, 0},
		QWEN4_QSA_FREQ_BASE,
	)
	cpu.qwen4_qsa_pool_keys(
		pool_keys_expected,
		index_keys_raw,
		index_k_norm,
		positions,
		pool_count,
		QWEN4_QSA_KPOOL,
		QWEN4_QSA_IDX_DIM,
		QWEN4_QSA_N_ROT,
		{11, 11, 10, 0},
		QWEN4_QSA_FREQ_BASE,
		QWEN4_QSA_EPS,
	)

	scores_expected := make([]f32, pool_count)
	defer delete(scores_expected)
	cpu.qwen4_qsa_scores(
		scores_expected,
		index_query_expected,
		pool_keys_expected,
		nil,
		pool_count,
		QWEN4_QSA_IDX_HEADS,
		QWEN4_QSA_IDX_DIM,
	)
	selected := make([]int, QWEN4_QSA_POOL_TOP_K)
	defer delete(selected)
	working_scores := make([]f32, pool_count)
	defer delete(working_scores)
	visible := make([]bool, pool_count)
	defer delete(visible)
	for &value in visible {
		value = true
	}
	selected_count := cpu.qwen4_qsa_select_pools(
		selected,
		scores_expected,
		working_scores,
		visible,
		pool_count,
		QWEN4_QSA_TOP_K,
		QWEN4_QSA_KPOOL,
	)
	selected_pool_mask := make([]bool, pool_count)
	defer delete(selected_pool_mask)
	for i in 0..<selected_count {
		selected_pool_mask[selected[i]] = true
	}
	pool_members := make([]int, pool_count*QWEN4_QSA_KPOOL)
	defer delete(pool_members)
	for &member, i in pool_members {
		member = i
	}
	tail := make([]int, seq_len-pool_count*QWEN4_QSA_KPOOL)
	defer delete(tail)
	for &cell, i in tail {
		cell = pool_count*QWEN4_QSA_KPOOL + i
	}
	mask_expected := make([]bool, seq_len)
	defer delete(mask_expected)
	cpu.qwen4_qsa_build_mask(
		mask_expected,
		selected[:selected_count],
		pool_members,
		tail,
		seq_len,
		QWEN4_QSA_KPOOL,
	)

	cache: cpu.KV_Cache
	if err := cpu.kv_cache_init(&cache, seq_len, QWEN4_QSA_N_HEAD_KV, QWEN4_QSA_HEAD_DIM, .F32); err != nil {
		testing.expectf(t, false, "QSA kv_cache_init: %v", err)
		return
	}
	defer cpu.kv_cache_destroy(&cache)
	k_row := make([]f32, kv_dim)
	defer delete(k_row)
	v_row := make([]f32, kv_dim)
	defer delete(v_row)
	for pos in 0..<position {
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
	key_current := key_raw[position*kv_dim:(position+1)*kv_dim]
	value_current := value_raw[position*kv_dim:(position+1)*kv_dim]
	k_current_expected := make([]f32, kv_dim)
	defer delete(k_current_expected)
	copy(k_current_expected, key_current)
	cpu.qwen4_full_attention_prepare_qk(
		query_expected,
		k_current_expected,
		q_norm,
		k_norm,
		position,
		QWEN4_QSA_N_HEAD,
		QWEN4_QSA_N_HEAD_KV,
		QWEN4_QSA_HEAD_DIM,
		QWEN4_QSA_N_ROT,
		QWEN4_QSA_FREQ_BASE,
		QWEN4_QSA_EPS,
	)
	cpu.kv_cache_store(&cache, position, k_current_expected, value_current)
	attention_expected := make([]f32, q_count)
	defer delete(attention_expected)
	qwen4_qsa_reference_attention(attention_expected, query_expected, gate, &cache, mask_expected, seq_len)

	query_buffer, query_ok := qwen4_upload_f32(t, ctx, query_raw)
	if !query_ok {
		return
	}
	defer destroy_buffer(ctx, &query_buffer)
	key_buffer, key_ok := qwen4_upload_f32(t, ctx, key_current)
	if !key_ok {
		return
	}
	defer destroy_buffer(ctx, &key_buffer)
	value_buffer, value_ok := qwen4_upload_f32(t, ctx, value_current)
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
	index_query_buffer, index_query_ok := qwen4_upload_f32(t, ctx, index_query_raw)
	if !index_query_ok {
		return
	}
	defer destroy_buffer(ctx, &index_query_buffer)
	index_keys_buffer, index_keys_ok := qwen4_upload_f32(t, ctx, index_keys_raw)
	if !index_keys_ok {
		return
	}
	defer destroy_buffer(ctx, &index_keys_buffer)
	index_q_norm_buffer, index_q_norm_ok := qwen4_upload_f32(t, ctx, index_q_norm)
	if !index_q_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &index_q_norm_buffer)
	index_k_norm_buffer, index_k_norm_ok := qwen4_upload_f32(t, ctx, index_k_norm)
	if !index_k_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &index_k_norm_buffer)
	pool_keys_zero := make([]f32, len(pool_keys_expected))
	defer delete(pool_keys_zero)
	pool_keys_buffer, pool_keys_ok := qwen4_upload_f32(t, ctx, pool_keys_zero)
	if !pool_keys_ok {
		return
	}
	defer destroy_buffer(ctx, &pool_keys_buffer)
	scores_zero := make([]f32, pool_count)
	defer delete(scores_zero)
	scores_buffer, scores_ok := qwen4_upload_f32(t, ctx, scores_zero)
	if !scores_ok {
		return
	}
	defer destroy_buffer(ctx, &scores_buffer)
	mask_zero := make([]u32, seq_len+pool_count)
	defer delete(mask_zero)
	mask_buffer, mask_ok := qwen4_upload_raw(t, ctx, slice.to_bytes(mask_zero))
	if !mask_ok {
		return
	}
	defer destroy_buffer(ctx, &mask_buffer)
	attention_zero := make([]f32, q_count)
	defer delete(attention_zero)
	attention_buffer, attention_ok := qwen4_upload_f32(t, ctx, attention_zero)
	if !attention_ok {
		return
	}
	defer destroy_buffer(ctx, &attention_buffer)
	gate_buffer, gate_ok := qwen4_upload_f32(t, ctx, gate)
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
		&index_q_norm_buffer,
		&index_k_norm_buffer,
		&pool_keys_buffer,
		&scores_buffer,
		&mask_buffer,
		&attention_buffer,
		&gate_buffer,
	}
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "QSA cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "QSA bind: %s", vk_error_string(bind_err))
		return
	}
	params := Qwen4_QSA_Params{
		seq_len    = u32(seq_len),
		pos_offset = u32(position),
		max_seq    = u32(seq_len),
		n_head     = QWEN4_QSA_N_HEAD,
		n_head_kv  = QWEN4_QSA_N_HEAD_KV,
		head_dim   = QWEN4_QSA_HEAD_DIM,
		idx_heads  = QWEN4_QSA_IDX_HEADS,
		idx_dim    = QWEN4_QSA_IDX_DIM,
		kpool      = QWEN4_QSA_KPOOL,
		top_k      = QWEN4_QSA_TOP_K,
		pool_top_k = QWEN4_QSA_POOL_TOP_K,
		n_rot      = QWEN4_QSA_N_ROT,
		freq_base  = QWEN4_QSA_FREQ_BASE,
		eps        = QWEN4_QSA_EPS,
		scale      = QWEN4_QSA_SCALE,
	}
	params.operation = 0
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, QWEN4_QSA_N_HEAD+QWEN4_QSA_N_HEAD_KV)
	cmd_barrier_compute(&command)
	params.operation = 1
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, u32(QWEN4_QSA_IDX_HEADS+pool_count))
	cmd_barrier_compute(&command)
	params.operation = 2
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, u32(pool_count))
	cmd_barrier_compute(&command)
	params.operation = 3
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, 1)
	cmd_barrier_compute(&command)
	params.operation = 4
	cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, QWEN4_QSA_N_HEAD)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "QSA submit: %s", vk_error_string(submit_err))
		return
	}

	query_got, query_got_ok := qwen4_download_f32(t, ctx, &query_buffer, q_count)
	if !query_got_ok {
		return
	}
	defer delete(query_got)
	qwen4_qsa_expect_max_abs(t, query_got, query_expected, "QSA full Q RMSNorm + partial IMRoPE")
	k_cache_got, k_cache_got_ok := qwen4_download_f32(t, ctx, &k_cache_buffer, seq_len*kv_dim)
	if !k_cache_got_ok {
		return
	}
	defer delete(k_cache_got)
	qwen4_qsa_expect_max_abs(t, k_cache_got, slice.reinterpret([]f32, cache.k_data), "QSA appended normalized K cache")
	v_cache_got, v_cache_got_ok := qwen4_download_f32(t, ctx, &v_cache_buffer, seq_len*kv_dim)
	if !v_cache_got_ok {
		return
	}
	defer delete(v_cache_got)
	qwen4_qsa_expect_max_abs(t, v_cache_got, slice.reinterpret([]f32, cache.v_data), "QSA appended V cache")
	index_query_got, index_query_got_ok := qwen4_download_f32(t, ctx, &index_query_buffer, idx_query_count)
	if !index_query_got_ok {
		return
	}
	defer delete(index_query_got)
	qwen4_qsa_expect_max_abs(t, index_query_got, index_query_expected, "QSA indexer Q normalization + IMRoPE")
	pool_keys_got, pool_keys_got_ok := qwen4_download_f32(t, ctx, &pool_keys_buffer, len(pool_keys_expected))
	if !pool_keys_got_ok {
		return
	}
	defer delete(pool_keys_got)
	qwen4_qsa_expect_max_abs(t, pool_keys_got, pool_keys_expected, "QSA mean-pooled normalized K cache")
	scores_got, scores_got_ok := qwen4_download_f32(t, ctx, &scores_buffer, pool_count)
	if !scores_got_ok {
		return
	}
	defer delete(scores_got)
	qwen4_qsa_expect_max_abs(t, scores_got, scores_expected, "QSA rectified index scores")
	mask_bytes := make([]u8, (seq_len+pool_count)*size_of(u32))
	defer delete(mask_bytes)
	if err := download_bytes(ctx, &mask_buffer, mask_bytes); err != .None {
		testing.expectf(t, false, "QSA mask download: %s", vk_error_string(err))
		return
	}
	mask_got := slice.reinterpret([]u32, mask_bytes)
	mask_mismatches := 0
	first_mask_mismatch := -1
	actual_visible := 0
	for i in 0..<seq_len {
		want := mask_expected[i] ? u32(1) : u32(0)
		if mask_got[i] != 0 {
			actual_visible += 1
		}
		if mask_got[i] != want {
			mask_mismatches += 1
			if first_mask_mismatch < 0 {
				first_mask_mismatch = i
			}
		}
	}
	selected_id_mismatches := 0
	if seq_len > QWEN4_QSA_TOP_K {
		for pool in 0..<pool_count {
			want_selected := selected_pool_mask[pool] ? u32(1) : u32(0)
			if mask_got[seq_len+pool] != want_selected {
				selected_id_mismatches += 1
			}
		}
		fmt.printfln(
			"QSA sparse: actual_visible=%d, selected_pool_mismatches=%d",
			actual_visible,
			selected_id_mismatches,
		)
	}
	testing.expectf(t, selected_id_mismatches == 0, "QSA selected pool ID mismatches: %d", selected_id_mismatches)
	testing.expectf(
		t,
		mask_mismatches == 0,
		"QSA token mask has %d mismatches; first at %d",
		mask_mismatches,
		first_mask_mismatch,
	)
	fmt.printfln("QSA seq_len=%d: exact selected-token mask (%d/%d visible)", seq_len, actual_visible, seq_len)
	attention_got, attention_got_ok := qwen4_download_f32(t, ctx, &attention_buffer, q_count)
	if !attention_got_ok {
		return
	}
	defer delete(attention_got)
	qwen4_qsa_expect_max_abs(t, attention_got, attention_expected, "QSA sparse masked GQA attention + sigmoid gate")
}

@(test)
qwen4_qsa_dense_and_sparse_attention_match_cpu_on_rx580 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 QSA GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("Qwen4 QSA device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "attn_qsa_mask.spv", 16, u32(size_of(Qwen4_QSA_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_qsa_run_case(t, &ctx, &pipeline, 2048, 0x9101)
	qwen4_qsa_run_case(t, &ctx, &pipeline, 2560, 0x9201)
}

qwen4_gemv_f32_run_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights, activations: []f32,
	n, k: int,
	label: string,
	options: Qwen4_GEMV_F32_Params = {},
) {
	params := options
	params.n = u32(n)
	params.k = u32(k)
	offset := int(params.output_offset)
	expected := make([]f32, n+2*offset)
	defer delete(expected)
	rows := expected[offset:][:n]
	scratch: cpu.Scratch
	if err := cpu.scratch_init(&scratch, k); err != nil {
		testing.expectf(t, false, "%s scratch_init: %v", label, err)
		return
	}
	defer cpu.scratch_destroy(&scratch)
	cpu.mat_vec(
		rows,
		cpu.Mat_Weight{data = slice.to_bytes(weights), dtype = .F32, rows = n, cols = k},
		activations,
		&scratch,
	)
	for &value in rows[:params.silu_rows] {
		value = cpu.silu(value)
	}
	weights_buffer, weights_ok := qwen4_upload_f32(t, ctx, weights)
	if !weights_ok {
		return
	}
	defer destroy_buffer(ctx, &weights_buffer)
	activations_buffer, activations_ok := qwen4_upload_f32(t, ctx, activations)
	if !activations_ok {
		return
	}
	defer destroy_buffer(ctx, &activations_buffer)
	initial := make([]f32, len(expected))
	defer delete(initial)
	for &value in initial {
		value = -7.25
	}
	copy(expected[:offset], initial[:offset])
	copy(expected[offset+n:], initial[offset+n:])
	output_buffer, output_ok := qwen4_upload_f32(t, ctx, initial)
	if !output_ok {
		return
	}
	defer destroy_buffer(ctx, &output_buffer)
	if !qwen4_dispatch_single(
		t,
		ctx,
		pipeline,
		[]^Buffer{&weights_buffer, &activations_buffer, &output_buffer},
		&params,
		u32(size_of(params)),
		params.n if params.single_row != 0 else u32((n+3)/4),
	) {
		return
	}
	actual, actual_ok := qwen4_download_f32(t, ctx, &output_buffer, len(expected))
	if !actual_ok {
		return
	}
	defer delete(actual)
	qwen4_qsa_expect_max_abs(t, actual, expected, label)
}

@(test)
qwen4_f32_router_single_row_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 F32 router GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	n :: 17
	k :: 1028
	weights := make([]f32, n*k)
	defer delete(weights)
	activations := make([]f32, k)
	defer delete(activations)
	qwen4_fill_random(weights, 0x9305, 0.015)
	qwen4_fill_random(activations, 0x9306, 0.25)
	activations[k-1] = 1
	for row in 0..<n {
		weights[(row+1)*k-1] = 0.25
	}
	params := Qwen4_GEMV_F32_Params{output_offset = 5, silu_rows = 7, single_row = 1}
	shaders := [?]string{"qwen4_gemv_f32.spv", "qwen4_gemv_f32_portable.spv"}
	for shader in shaders {
		pipeline, ok := qwen4_pipeline_create(t, &ctx, shader, 3, u32(size_of(params)))
		if !ok {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		qwen4_gemv_f32_run_case(t, &ctx, &pipeline, weights, activations, n, k, shader, params)
	}
}

qwen4_gemv_f32_benchmark :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights, activations: []f32,
	n, k: int,
) -> f64 {
	weights_buffer, weights_ok := qwen4_upload_f32(t, ctx, weights)
	if !weights_ok {
		return 0
	}
	defer destroy_buffer(ctx, &weights_buffer)
	activations_buffer, activations_ok := qwen4_upload_f32(t, ctx, activations)
	if !activations_ok {
		return 0
	}
	defer destroy_buffer(ctx, &activations_buffer)
	weight_bytes := u64(len(weights) * size_of(f32))
	warmup_dispatches := gemv_bench_dispatch_count(weight_bytes, GEMV_BENCH_WARMUP_BYTES, QWEN4_F32_GEMV_WARMUP_DISPATCHES)
	bench_dispatches := gemv_bench_dispatch_count(weight_bytes, GEMV_BENCH_PASS_BYTES, QWEN4_F32_GEMV_BENCH_DISPATCHES)
	output_count := n * (warmup_dispatches + bench_dispatches)
	output_buffer, output_ok := qwen4_buffer_create(t, ctx, u64(output_count*size_of(f32)), .Device_Local)
	if !output_ok {
		return 0
	}
	defer destroy_buffer(ctx, &output_buffer)
	queries, query_err := create_timestamp_queries(ctx, u32(2*QWEN4_F32_GEMV_BENCH_PASSES))
	if query_err != .None {
		testing.expectf(t, false, "F32 GEMV timestamp pool: %s", vk_error_string(query_err))
		return 0
	}
	defer destroy_timestamp_queries(ctx, &queries)
	params := Qwen4_GEMV_F32_Params{n = u32(n), k = u32(k)}
	for warmup_pass in 0 ..< 2 {
		command, command_err := cmd_begin(ctx)
		if command_err != .None {
			testing.expectf(t, false, "F32 GEMV cmd_begin: %s", vk_error_string(command_err))
			return 0
		}
		if warmup_pass == 0 {
			cmd_reset_timestamps(&command, &queries)
		}
		cmd_bind_pipeline(&command, &pipeline.pipeline)
		if bind_err := cmd_bind_buffers(
			&command,
			pipeline.set,
			[]^Buffer{&weights_buffer, &activations_buffer, &output_buffer},
		); bind_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "F32 GEMV bind: %s", vk_error_string(bind_err))
			return 0
		}
		for dispatch in 0..<warmup_dispatches {
			params.output_offset = u32(dispatch*n)
			cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&command, u32((n+3)/4))
		}
		if submit_err := cmd_end_and_submit(&command); submit_err != .None {
			testing.expectf(t, false, "F32 GEMV warmup submit: %s", vk_error_string(submit_err))
			return 0
		}
	}
	for pass in 0..<QWEN4_F32_GEMV_BENCH_PASSES {
		pass_cmd, pass_err := cmd_begin(ctx)
		if pass_err != .None {
			testing.expectf(t, false, "F32 GEMV command: %s", vk_error_string(pass_err))
			return 0
		}
		cmd_bind_pipeline(&pass_cmd, &pipeline.pipeline)
		if bind_err := cmd_bind_buffers(
			&pass_cmd,
			pipeline.set,
			[]^Buffer{&weights_buffer, &activations_buffer, &output_buffer},
		); bind_err != .None {
			cmd_cancel(&pass_cmd)
			testing.expectf(t, false, "F32 GEMV bind: %s", vk_error_string(bind_err))
			return 0
		}
		cmd_write_timestamp(&pass_cmd, &queries, u32(2*pass))
		for dispatch in 0..<bench_dispatches {
			output_index := warmup_dispatches + dispatch
			params.output_offset = u32(output_index*n)
			cmd_push_constants(&pass_cmd, &pipeline.pipeline, &params, u32(size_of(params)))
			cmd_dispatch(&pass_cmd, u32((n+3)/4))
		}
		cmd_write_timestamp(&pass_cmd, &queries, u32(2*pass+1))
		if submit_err := cmd_end_and_submit(&pass_cmd); submit_err != .None {
			testing.expectf(t, false, "F32 GEMV benchmark submit: %s", vk_error_string(submit_err))
			return 0
		}
	}
	best_ns: u64
	for pass in 0..<QWEN4_F32_GEMV_BENCH_PASSES {
		elapsed, elapsed_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		if elapsed_err != .None {
			testing.expectf(t, false, "F32 GEMV timestamp read: %s", vk_error_string(elapsed_err))
			return 0
		}
		if elapsed > 0 && (best_ns == 0 || elapsed < best_ns) {
			best_ns = elapsed
		}
	}
	testing.expect(t, best_ns > 0, "F32 GEMV benchmark needs a positive GPU duration")
	if best_ns == 0 {
		return 0
	}
	bandwidth := f64(len(weights)*size_of(f32)*bench_dispatches) / f64(best_ns)
	fmt.printfln(
		"F32 GEMV %dx%d: %v GB/s after %d warmup dispatches",
		n,
		k,
		bandwidth,
		warmup_dispatches,
	)
	return bandwidth
}

@(test)
qwen4_f32_gemv_matches_cpu_and_reaches_rx580_bandwidth :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 F32 GEMV GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(
		t,
		&ctx,
		"qwen4_gemv_f32.spv",
		3,
		u32(size_of(Qwen4_GEMV_F32_Params)),
	)
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	n :: 2048
	k :: 2048
	weights := make([]f32, n*k)
	defer delete(weights)
	activations := make([]f32, k)
	defer delete(activations)
	qwen4_fill_random(weights, 0x9301, 0.015)
	qwen4_fill_random(activations, 0x9302, 0.25)
	qwen4_gemv_f32_run_case(t, &ctx, &pipeline, weights, activations, n, k, "F32 router GEMV")

	shexp := make([]f32, 2048)
	defer delete(shexp)
	shexp_input := make([]f32, 2048)
	defer delete(shexp_input)
	qwen4_fill_random(shexp, 0x9303, 0.02)
	qwen4_fill_random(shexp_input, 0x9304, 0.25)
	qwen4_gemv_f32_run_case(t, &ctx, &pipeline, shexp, shexp_input, 1, 2048, "F32 shared-expert gate dot")

	if device_name(&ctx) != "AMD Radeon RX 580 Series (RADV POLARIS10)" {
		return
	}
	bandwidth := qwen4_gemv_f32_benchmark(t, &ctx, &pipeline, weights, activations, n, k)
	testing.expectf(t, bandwidth >= 180.0, "F32 router GEMV reached %v GB/s; RX 580 target is 180 GB/s", bandwidth)
}

@(test)
qwen4_moe_combine_matches_cpu_with_gpu_and_cpu_partials :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 MoE combine GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	width :: 2048
	gpu_experts :: 3
	cpu_experts :: 2
	routed := make([]f32, gpu_experts*width)
	defer delete(routed)
	routed_weights := []f32{0.2, 0.35, 0.45}
	cpu_routed := make([]f32, cpu_experts*width)
	defer delete(cpu_routed)
	cpu_weights := []f32{0.3, 0.7}
	shared := make([]f32, width)
	defer delete(shared)
	qwen4_fill_random(routed, 0x9401, 0.4)
	qwen4_fill_random(cpu_routed, 0x9402, 0.35)
	qwen4_fill_random(shared, 0x9403, 0.3)
	cpu_partial := make([]f32, width)
	defer delete(cpu_partial)
	cpu.qwen4_moe_accumulate(cpu_partial, cpu_routed, cpu_weights, cpu_experts, width)
	gate_logit := f32(-0.37)
	expected := make([]f32, width)
	defer delete(expected)
	cpu.qwen4_moe_accumulate(expected, routed, routed_weights, gpu_experts, width)
	cpu.qwen4_moe_add_shared(expected, shared, []f32{1}, []f32{gate_logit})
	for i in 0..<width {
		expected[i] += cpu_partial[i]
	}

	pipeline, pipeline_ok := qwen4_pipeline_create(
		t,
		&ctx,
		"moe_combine.spv",
		6,
		u32(size_of(Qwen4_Moe_Combine_Params)),
	)
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	routed_buffer, routed_ok := qwen4_upload_f32(t, &ctx, routed)
	if !routed_ok {
		return
	}
	defer destroy_buffer(&ctx, &routed_buffer)
	weights_buffer, weights_ok := qwen4_upload_f32(t, &ctx, routed_weights)
	if !weights_ok {
		return
	}
	defer destroy_buffer(&ctx, &weights_buffer)
	shared_buffer, shared_ok := qwen4_upload_f32(t, &ctx, shared)
	if !shared_ok {
		return
	}
	defer destroy_buffer(&ctx, &shared_buffer)
	gate_buffer, gate_ok := qwen4_upload_f32(t, &ctx, []f32{gate_logit})
	if !gate_ok {
		return
	}
	defer destroy_buffer(&ctx, &gate_buffer)
	cpu_partial_buffer, cpu_partial_ok := qwen4_upload_f32(t, &ctx, cpu_partial)
	if !cpu_partial_ok {
		return
	}
	defer destroy_buffer(&ctx, &cpu_partial_buffer)
	output_zero := make([]f32, width)
	defer delete(output_zero)
	output_buffer, output_ok := qwen4_upload_f32(t, &ctx, output_zero)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output_buffer)
	params := Qwen4_Moe_Combine_Params{width = width, gpu_experts = gpu_experts, has_cpu_partial = 1}
	if !qwen4_dispatch_single(
		t,
		&ctx,
		&pipeline,
		[]^Buffer{
			&routed_buffer,
			&weights_buffer,
			&shared_buffer,
			&gate_buffer,
			&cpu_partial_buffer,
			&output_buffer,
		},
		&params,
		u32(size_of(params)),
		u32((width+63)/64),
	) {
		return
	}
	actual, actual_ok := qwen4_download_f32(t, &ctx, &output_buffer, width)
	if !actual_ok {
		return
	}
	defer delete(actual)
	qwen4_qsa_expect_max_abs(t, actual, expected, "MoE routed + shared gate + CPU partial combine")
}
