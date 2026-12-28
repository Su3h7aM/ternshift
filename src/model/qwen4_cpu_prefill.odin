package model

import "core:mem"
import "core:slice"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

@(private)
QWEN4_CPU_PREFILL_ROWS :: 512

@(private)
Qwen4_Cpu_Prefill :: struct {
	pool:        ^tensor.Thread_Pool,
	capacity:    int,
	rows:        int,
	arena:       []f32,
	residual:    []f32,
	mixed:       []f32,
	inject:      []f32,
	layer_out:   []f32,
	temporary:   []f32,
	mats:        cpu.Scratch,
	moe:         Qwen4_Moe_Cpu_Scratch,
	routes:      Qwen4_Batch_Routes,
	expert_ids:  []i32,
	expert_prob: []f32,
}

@(private)
qwen4_cpu_prefill_init :: proc(
	batch: ^Qwen4_Cpu_Prefill,
	state: ^Qwen4_State,
	pool: ^tensor.Thread_Pool,
	capacity: int,
) -> bool {
	cfg := &state.cfg
	s := &state.scratch
	allocator := state.allocator
	threads := 1
	if pool != nil {
		threads = max(pool.num_threads, 1)
	}
	batch.pool = pool
	batch.capacity = capacity

	hc := 2*state.hidden + len(s.hc_projection) + cfg.hc_low_rank
	gdn := 2*(len(s.gdn_projected) + len(s.gdn_beta_alpha))
	attention := len(s.attn_q_packed) + len(s.attn_k) + len(s.attn_v) + len(s.idx_q) + len(s.idx_k_raw) + len(s.attn_out)
	ple := len(s.ple_emb) + len(s.ple_key) + len(s.ple_value)
	if capacity <= 0 || state.width <= 0 || cfg.expert_used_count > max(int)/size_of(f32)/capacity/state.width {
		return false
	}
	moe := max(cfg.expert_count, cfg.expert_used_count*state.width, 2*cfg.shared_ff_len + state.width)
	row_floats := state.hidden + 2*state.width + state.streams + max(hc, gdn, attention, ple, moe)
	if row_floats > max(int)/size_of(f32)/capacity {
		return false
	}
	arena, arena_err := make([]f32, row_floats*capacity, allocator)
	if arena_err != nil {
		return false
	}
	batch.arena = arena
	work := Qwen4_Bump{data = arena}
	batch.residual = qwen4_bump_take(&work, capacity*state.hidden)
	batch.mixed = qwen4_bump_take(&work, capacity*state.width)
	batch.inject = qwen4_bump_take(&work, capacity*state.streams)
	batch.layer_out = qwen4_bump_take(&work, capacity*state.width)
	batch.temporary = arena[work.used:]

	mat_cols := max(state.hidden, len(s.ple_emb), len(s.gdn_gated), len(s.attn_out), cfg.shared_ff_len, cfg.hc_low_rank)
	if cpu.scratch_init(&batch.mats, mat_cols, capacity, allocator) != nil {
		return false
	}
	if !qwen4_batch_routes_init(&batch.routes, capacity, cfg.expert_count, cfg.expert_used_count, allocator) {
		return false
	}
	if !qwen4_moe_cpu_scratch_init(
		&batch.moe, state.width, cfg.expert_ff_len, cfg.expert_used_count, capacity, threads,
		warm_experts = cfg.expert_count, warm_layers = cfg.trunk_block_count, allocator = allocator,
		allocate_bucket_partials = false, enable_hadamard = cfg.hadamard.enabled,
	) {
		return false
	}
	ids, ids_err := make([]i32, capacity*cfg.expert_used_count, allocator)
	if ids_err != nil {
		return false
	}
	batch.expert_ids = ids
	prob, prob_err := make([]f32, capacity*cfg.expert_used_count, allocator)
	if prob_err != nil {
		return false
	}
	batch.expert_prob = prob
	return true
}

@(private)
qwen4_cpu_prefill_destroy :: proc(batch: ^Qwen4_Cpu_Prefill, allocator: mem.Allocator) {
	qwen4_moe_cpu_scratch_destroy(&batch.moe)
	qwen4_batch_routes_destroy(&batch.routes)
	cpu.scratch_destroy(&batch.mats)
	delete(batch.expert_prob, allocator)
	delete(batch.expert_ids, allocator)
	delete(batch.arena, allocator)
}

@(private)
qwen4_cpu_prefill_row :: proc(data: []f32, row, width: int) -> []f32 {
	return data[row*width:][:width]
}

@(private)
qwen4_cpu_prefill_project :: proc(
	batch: ^Qwen4_Cpu_Prefill,
	lora: ^LoRA_Adapter,
	dst: []f32,
	weight: Tensor_View,
	input: []f32,
) -> bool {
	if cpu.mat_mul(dst, qwen4_mat_weight(weight), input, batch.rows, &batch.mats, batch.pool) != .None {
		return false
	}
	lora_apply_view(lora, dst, input, weight, batch.rows)
	return true
}

@(private)
qwen4_cpu_prefill_run :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	tokens: []i32,
	start_pos: int,
) -> bool {
	tracy.zone("qwen4.prefill")
	if start_pos == 0 {
		state.ple.history = {-1, -1}
	}
	for offset := 0; offset < len(tokens); offset += batch.capacity {
		count := min(batch.capacity, len(tokens)-offset)
		chunk := tokens[offset:][:count]
		batch.rows = count
		for token, index in chunk {
			residual := qwen4_cpu_prefill_row(batch.residual, index, state.hidden)
			qwen4_embed_token(weights, state, token, start_pos+offset+index, residual[:state.width])
			for stream in 1 ..< state.streams {
				copy(qwen4_cpu_prefill_row(residual, stream, state.width), residual[:state.width])
			}
		}
		for &block, layer in weights.blocks {
			tracy.zone("qwen4.prefill_layer", u64(layer))
			if block.has_ple {
				qwen4_cpu_prefill_ple(state, batch, &block, chunk, weights.lora) or_return
			}
			qwen4_cpu_prefill_mix(
				state, batch, block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up,
				weights.lora, layer, .Attn,
			) or_return
			switch block.kind {
			case .Recurrent:
				qwen4_cpu_prefill_gdn(state, batch, &block, layer, weights.lora) or_return
			case .Full_Attention, .Mtp:
				qwen4_cpu_prefill_attention(state, batch, &block, layer, start_pos+offset, weights.lora) or_return
			}
			qwen4_cpu_prefill_mix(
				state, batch, block.hc_ffn_norm, block.hc_ffn_down_inject, block.hc_ffn_up,
				weights.lora, layer, .Ffn, apply_inject = true,
			) or_return
			qwen4_cpu_prefill_moe(weights, state, batch, &block, layer, start_pos+offset) or_return
			qwen4_cpu_prefill_inject(state, batch)
		}

		copy(state.res_hc, qwen4_cpu_prefill_row(batch.residual, count-1, state.hidden))
		if state.ple.has_table {
			for token in chunk {
				state.ple.history = {state.ple.history[1], token}
			}
		}
		state.pos = start_pos+offset+count
	}
	return true
}

@(private = "file")
QWEN4_CPU_HC_TILE_ROWS :: 8

@(private = "file")
Qwen4_Cpu_Prefill_Mix_Job :: struct {
	state:      ^Qwen4_State,
	norm:       []f32,
	down, up:   cpu.Mat_Weight,
	lora:       ^LoRA_Adapter,
	layer:      int,
	mixer:      Qwen4_HC_Mixer,
	residual:   []f32,
	layer_out:  []f32,
	inject:     []f32,
	mixed:      []f32,
	normed:     []f32,
	projection: []f32,
	low_rank:   []f32,
	gate:       []f32,
}

@(private)
qwen4_cpu_prefill_mix :: proc(
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	norm_weight, down, up: Tensor_View,
	lora: ^LoRA_Adapter,
	layer: int,
	mixer: Qwen4_HC_Mixer,
	apply_inject := false,
) -> bool {
	if !cpu.weight_dtype_supported(down.dtype) || !cpu.weight_dtype_supported(up.dtype) {
		return false
	}
	count := batch.rows
	job := Qwen4_Cpu_Prefill_Mix_Job{
		state     = state,
		norm      = qwen4_f32_tensor(norm_weight),
		down      = qwen4_mat_weight(down),
		up        = qwen4_mat_weight(up),
		lora      = lora,
		layer     = layer,
		mixer     = mixer,
		residual  = batch.residual,
		layer_out = batch.layer_out if apply_inject else nil,
		inject    = batch.inject,
		mixed     = batch.mixed,
	}
	tiles := (count + QWEN4_CPU_HC_TILE_ROWS - 1)/QWEN4_CPU_HC_TILE_ROWS
	if batch.pool != nil && batch.pool.num_threads > 1 && tiles >= batch.pool.num_threads {
		tile_job := Qwen4_Cpu_Prefill_Mix_Tiles{job, batch, count}
		tensor.parallel_for(batch.pool, tiles, rawptr(&tile_job), qwen4_cpu_prefill_mix_tiles_body)
	} else {
		qwen4_cpu_prefill_mix_scratch(&job, batch.temporary, count)
		qwen4_cpu_prefill_mix_rows(&job, count, &batch.mats, batch.pool)
	}
	return true
}

@(private = "file")
Qwen4_Cpu_Prefill_Mix_Tiles :: struct {
	mix:   Qwen4_Cpu_Prefill_Mix_Job,
	batch: ^Qwen4_Cpu_Prefill,
	count: int,
}

@(private = "file")
qwen4_cpu_prefill_mix_scratch :: proc(job: ^Qwen4_Cpu_Prefill_Mix_Job, data: []f32, count: int) {
	state := job.state
	rank := state.cfg.hc_low_rank
	work := Qwen4_Bump{data = data}
	job.normed = qwen4_bump_take(&work, count*state.hidden)
	job.projection = qwen4_bump_take(&work, count*(rank+state.streams))
	job.low_rank = qwen4_bump_take(&work, count*rank)
	job.gate = qwen4_bump_take(&work, count*state.hidden)
}

@(private = "file")
qwen4_cpu_prefill_mix_tiles_body :: proc(start, end, worker: int, user_data: rawptr) {
	tiles := cast(^Qwen4_Cpu_Prefill_Mix_Tiles)user_data
	batch := tiles.batch
	state := tiles.mix.state
	tile_rows := QWEN4_CPU_HC_TILE_ROWS
	scratch_row := worker*tile_rows
	scratch_rows := min(tile_rows, tiles.count-scratch_row)
	row_floats := 2*state.hidden + 2*state.cfg.hc_low_rank + state.streams
	block_stride_k := len(batch.mats.q8_k)/batch.mats.max_rows
	block_stride_0 := len(batch.mats.q8_0)/batch.mats.max_rows
	scratch := cpu.Scratch{
		q8_k     = batch.mats.q8_k[scratch_row*block_stride_k:][:scratch_rows*block_stride_k],
		q8_0     = batch.mats.q8_0[scratch_row*block_stride_0:][:scratch_rows*block_stride_0],
		max_cols = batch.mats.max_cols,
		max_rows = scratch_rows,
	}
	job := tiles.mix
	qwen4_cpu_prefill_mix_scratch(&job, batch.temporary[scratch_row*row_floats:], scratch_rows)
	for tile in start ..< end {
		first := tile*tile_rows
		last := min(first+tile_rows, tiles.count)
		job.residual = tiles.mix.residual[first*state.hidden:last*state.hidden]
		job.inject = tiles.mix.inject[first*state.streams:last*state.streams]
		job.mixed = tiles.mix.mixed[first*state.width:last*state.width]
		if tiles.mix.layer_out != nil {
			job.layer_out = tiles.mix.layer_out[first*state.width:last*state.width]
		}
		qwen4_cpu_prefill_mix_rows(&job, last-first, &scratch, nil)
	}
}

@(private = "file")
qwen4_cpu_prefill_mix_rows :: proc(job: ^Qwen4_Cpu_Prefill_Mix_Job, count: int, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool) {
	tensor.parallel_for(pool, count, rawptr(job), qwen4_cpu_prefill_mix_norm_body)
	_ = cpu.mat_mul(job.projection, job.down, job.normed, count, scratch, pool)
	qwen4_hc_lora_down_inject(
		job.lora, job.layer, job.mixer, job.projection, job.normed, count,
		job.state.cfg.hc_low_rank, job.state.streams,
	)
	tensor.parallel_for(pool, count, rawptr(job), qwen4_cpu_prefill_mix_activate_body)
	_ = cpu.mat_mul(job.gate, job.up, job.low_rank, count, scratch, pool)
	qwen4_hc_lora_up(
		job.lora, job.layer, job.mixer, job.gate, job.low_rank, count, job.state.hidden,
	)
	tensor.parallel_for(pool, count, rawptr(job), qwen4_cpu_prefill_mix_reduce_body)
}

@(private = "file")
qwen4_cpu_prefill_mix_norm_body :: proc(start, end, _: int, user_data: rawptr) {
	job := cast(^Qwen4_Cpu_Prefill_Mix_Job)user_data
	state := job.state
	for index in start ..< end {
		residual := qwen4_cpu_prefill_row(job.residual, index, state.hidden)
		if job.layer_out != nil {
			cpu.qwen4_hc_inject(
				residual,
				qwen4_cpu_prefill_row(job.layer_out, index, state.width),
				qwen4_cpu_prefill_row(job.inject, index, state.streams),
				state.streams, state.width,
			)
		}
		cpu.qwen4_rms_norm_streams(
			qwen4_cpu_prefill_row(job.normed, index, state.hidden),
			residual,
			job.norm, state.streams, state.width, state.cfg.rms_epsilon,
		)
	}
}

@(private = "file")
qwen4_cpu_prefill_mix_activate_body :: proc(start, end, _: int, user_data: rawptr) {
	job := cast(^Qwen4_Cpu_Prefill_Mix_Job)user_data
	streams := job.state.streams
	rank := job.state.cfg.hc_low_rank
	for index in start ..< end {
		row := qwen4_cpu_prefill_row(job.projection, index, rank+streams)
		for &value, channel in qwen4_cpu_prefill_row(job.low_rank, index, rank) {
			value = cpu.silu(row[channel]/f32(streams))
		}
		for &value, stream in qwen4_cpu_prefill_row(job.inject, index, streams) {
			value = row[rank+stream]/f32(streams)
		}
	}
}

@(private = "file")
qwen4_cpu_prefill_mix_reduce_body :: proc(start, end, _: int, user_data: rawptr) {
	job := cast(^Qwen4_Cpu_Prefill_Mix_Job)user_data
	width := job.state.width
	hidden := job.state.hidden
	streams := job.state.streams
	for index in start ..< end {
		norm_row := qwen4_cpu_prefill_row(job.normed, index, hidden)
		gate_row := qwen4_cpu_prefill_row(job.gate, index, hidden)
		for &value, channel in qwen4_cpu_prefill_row(job.mixed, index, width) {
			sum := f32(0)
			for stream in 0 ..< streams {
				offset := stream*width+channel
				sum += norm_row[offset]*cpu.sigmoid(gate_row[offset])
			}
			value = sum/f32(streams)
		}
	}
}

@(private = "file")
Qwen4_Cpu_Prefill_Inject_Job :: struct {
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
}

@(private)
qwen4_cpu_prefill_inject :: proc(state: ^Qwen4_State, batch: ^Qwen4_Cpu_Prefill) {
	job := Qwen4_Cpu_Prefill_Inject_Job{state, batch}
	tensor.parallel_for(batch.pool, batch.rows, rawptr(&job), qwen4_cpu_prefill_inject_body)
}

@(private = "file")
qwen4_cpu_prefill_inject_body :: proc(start, end, _: int, user_data: rawptr) {
	job := cast(^Qwen4_Cpu_Prefill_Inject_Job)user_data
	state := job.state
	batch := job.batch
	for index in start ..< end {
		cpu.qwen4_hc_inject(
			qwen4_cpu_prefill_row(batch.residual, index, state.hidden),
			qwen4_cpu_prefill_row(batch.layer_out, index, state.width),
			qwen4_cpu_prefill_row(batch.inject, index, state.streams),
			state.streams, state.width,
		)
	}
}

@(private)
qwen4_cpu_prefill_ple :: proc(
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	block: ^Qwen4_Block_Weights,
	tokens: []i32,
	lora: ^LoRA_Adapter = nil,
) -> bool {
	embedding_width := len(state.scratch.ple_emb)
	work := Qwen4_Bump{data = batch.temporary}
	embedding := qwen4_bump_take(&work, batch.rows*embedding_width)
	key := qwen4_bump_take(&work, batch.rows*state.hidden)
	value := qwen4_bump_take(&work, batch.rows*state.width)
	history := state.ple.history
	for token, index in tokens {
		qwen4_ple_embed(state, qwen4_cpu_prefill_row(embedding, index, embedding_width), token, history)
		history = {history[1], token}
	}
	qwen4_cpu_prefill_project(batch, lora, key, block.ple_key, embedding) or_return
	qwen4_cpu_prefill_project(batch, lora, value, block.ple_value, embedding) or_return
	for index in 0 ..< batch.rows {
		qwen4_ple_apply_projected(
			state, block,
			qwen4_cpu_prefill_row(batch.residual, index, state.hidden),
			qwen4_cpu_prefill_row(key, index, state.hidden),
			qwen4_cpu_prefill_row(value, index, state.width),
		)
	}
	return true
}

@(private)
qwen4_cpu_prefill_gdn :: proc(
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	block: ^Qwen4_Block_Weights,
	layer: int,
	lora: ^LoRA_Adapter = nil,
) -> bool {
	tracy.zone("qwen4.prefill_recurrent", u64(layer))
	cfg := &state.cfg
	s := &state.scratch
	recurrent := &state.recurrent[layer]
	count := batch.rows
	qk_width := len(s.gdn_q)
	value_width := len(s.gdn_v)
	gate_width := len(s.gdn_beta)
	projected_width := len(s.gdn_projected)
	beta_alpha_width := len(s.gdn_beta_alpha)
	work := Qwen4_Bump{data = batch.temporary}
	projected := qwen4_bump_take(&work, count*projected_width)
	beta_alpha := qwen4_bump_take(&work, count*beta_alpha_width)
	output := qwen4_bump_take(&work, count*value_width)
	input := Qwen4_Gdn_Input{
		q     = qwen4_bump_take(&work, count*qk_width),
		k     = qwen4_bump_take(&work, count*qk_width),
		v     = qwen4_bump_take(&work, count*value_width),
		beta  = qwen4_bump_take(&work, count*gate_width),
		decay = qwen4_bump_take(&work, count*gate_width),
	}
	qkv_weight := qwen4_mat_weight(block.attn_qkv_gate)
	gate_weight := qwen4_mat_weight(block.ssm_beta_alpha)
	assert(qkv_weight.cols == state.width && gate_weight.cols == state.width)
	assert(qkv_weight.rows == projected_width && gate_weight.rows == beta_alpha_width)
	if cpu.mat_mul_prepare_rows(batch.mixed, count, state.width, qkv_weight.dtype, gate_weight.dtype, &batch.mats, batch.pool) != .None {
		return false
	}
	cpu.mat_mul_prepared(projected, qkv_weight, batch.mixed, count, &batch.mats, batch.pool)
	cpu.mat_mul_prepared(beta_alpha, gate_weight, batch.mixed, count, &batch.mats, batch.pool)
	lora_apply_view(lora, projected, batch.mixed, block.attn_qkv_gate, count)
	lora_apply_view(lora, beta_alpha, batch.mixed, block.ssm_beta_alpha, count)

	ensure(recurrent.conv != nil && recurrent.state != nil, "Qwen4 recurrent layer has no cache")
	channels := 2*qk_width+value_width
	history := cfg.ssm_conv_kernel-1
	job := Qwen4_Cpu_Prefill_Gdn_Job{
		cfg = cfg, block = block, input = input, output = output,
		projected = projected, beta_alpha = beta_alpha, history = recurrent.conv,
		conv_weight = qwen4_f32_tensor(block.ssm_conv1d),
		ssm_a = qwen4_f32_tensor(block.ssm_a), dt_bias = qwen4_f32_tensor(block.ssm_dt_bias),
		qk_width = qk_width, value_width = value_width, projected_width = projected_width,
	}
	tensor.parallel_for(batch.pool, count, rawptr(&job), qwen4_cpu_prefill_gdn_prepare_rows)
	retained := max(history-count, 0)
	for tap in 0 ..< retained {
		copy(qwen4_cpu_prefill_row(recurrent.conv, tap, channels), qwen4_cpu_prefill_row(recurrent.conv, tap+count, channels))
	}
	for tap in retained ..< history {
		source := qwen4_cpu_prefill_row(projected, count-history+tap, projected_width)
		copy(qwen4_cpu_prefill_row(recurrent.conv, tap, channels), source[:channels])
	}
	cpu.qwen4_gdn_recurrent_batch(
		output, recurrent.state, input.q, input.k, input.v, input.decay, input.beta,
		cfg.head_count, cfg.ssm_time_step_rank, cfg.ssm_state_size, count, batch.pool, .Interleaved,
	)
	tensor.parallel_for(batch.pool, count, rawptr(&job), qwen4_cpu_prefill_gdn_finish_rows)
	return qwen4_cpu_prefill_project(batch, lora, batch.layer_out, block.ssm_out, output)
}

@(private)
Qwen4_Cpu_Prefill_Gdn_Job :: struct {
	cfg: ^Qwen4_Config,
	block: ^Qwen4_Block_Weights,
	input: Qwen4_Gdn_Input,
	output, projected, beta_alpha, history, conv_weight, ssm_a, dt_bias: []f32,
	qk_width, value_width, projected_width: int,
}

@(private)
qwen4_cpu_prefill_gdn_prepare_rows :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Cpu_Prefill_Gdn_Job)(user_data)
	cfg := job.cfg
	qk_width := job.qk_width
	value_width := job.value_width
	gate_width := cfg.ssm_time_step_rank
	channels := 2*qk_width+value_width
	history := cfg.ssm_conv_kernel-1
	for index in start ..< end {
		cached_taps := max(history-index, 0)
		cached := job.history[(history-cached_taps)*channels:]
		window := job.projected[max(index-history, 0)*job.projected_width:]
		query := qwen4_cpu_prefill_row(job.input.q, index, qk_width)
		key := qwen4_cpu_prefill_row(job.input.k, index, qk_width)
		value := qwen4_cpu_prefill_row(job.input.v, index, value_width)
		spans := [3][]f32{query, key, value}
		channel := 0
		for span in spans {
			for &element in span {
				weights := qwen4_cpu_prefill_row(job.conv_weight, channel, cfg.ssm_conv_kernel)
				acc := f32(0)
				for tap in 0 ..< cached_taps {
					acc += cached[tap*channels+channel]*weights[tap]
				}
				for tap in cached_taps ..< cfg.ssm_conv_kernel {
					acc += window[(tap-cached_taps)*job.projected_width+channel]*weights[tap]
				}
				element = cpu.silu(acc)
				channel += 1
			}
		}
		cpu.qwen4_gdn_compute_gates(
			qwen4_cpu_prefill_row(job.input.beta, index, gate_width),
			qwen4_cpu_prefill_row(job.input.decay, index, gate_width),
			qwen4_cpu_prefill_row(job.beta_alpha, index, 2*gate_width),
			job.ssm_a, job.dt_bias,
		)
		cpu.qwen4_gdn_l2_norm_heads(query, cfg.head_count, cfg.ssm_state_size, cfg.rms_epsilon)
		cpu.qwen4_gdn_l2_norm_heads(key, cfg.head_count, cfg.ssm_state_size, cfg.rms_epsilon)
	}
}

@(private)
qwen4_cpu_prefill_gdn_finish_rows :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Cpu_Prefill_Gdn_Job)(user_data)
	for index in start ..< end {
		row := qwen4_cpu_prefill_row(job.output, index, job.value_width)
		projected := qwen4_cpu_prefill_row(job.projected, index, job.projected_width)
		qwen4_gdn_finish(job.cfg, job.block, row, row, projected[job.projected_width-job.value_width:])
	}
}

@(private)
qwen4_cpu_prefill_attention :: proc(
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	block: ^Qwen4_Block_Weights,
	layer, start_pos: int,
	lora: ^LoRA_Adapter = nil,
) -> bool {
	tracy.zone("qwen4.prefill_attention", u64(layer))
	s := &state.scratch
	q_width := len(s.attn_q_packed)
	kv_width := len(s.attn_k)
	idx_q_width := len(s.idx_q)
	idx_k_width := len(s.idx_k_raw)
	out_width := len(s.attn_out)
	work := Qwen4_Bump{data = batch.temporary}
	q := qwen4_bump_take(&work, batch.rows*q_width)
	k := qwen4_bump_take(&work, batch.rows*kv_width)
	v := qwen4_bump_take(&work, batch.rows*kv_width)
	idx_q := qwen4_bump_take(&work, batch.rows*idx_q_width)
	idx_k := qwen4_bump_take(&work, batch.rows*idx_k_width)
	out := qwen4_bump_take(&work, batch.rows*out_width)
	qwen4_cpu_prefill_project(batch, lora, q, block.attn_q, batch.mixed) or_return
	qwen4_cpu_prefill_project(batch, lora, k, block.attn_k, batch.mixed) or_return
	qwen4_cpu_prefill_project(batch, lora, v, block.attn_v, batch.mixed) or_return
	qwen4_cpu_prefill_project(batch, lora, idx_q, block.indexer_q_proj, batch.mixed) or_return
	qwen4_cpu_prefill_project(batch, lora, idx_k, block.indexer_k_proj, batch.mixed) or_return

	prefix := (start_pos/qwen4_state_compress_ratio(&state.cfg))*idx_k_width
	qwen4_load_f16(s.idx_pooled_f32[:prefix], state.attention[layer].idx_pooled[:prefix])
	if qwen4_cpu_prefill_attention_dense_eligible(&state.cfg, start_pos+batch.rows) &&
	   qwen4_cpu_prefill_attention_dense(state, batch, block, layer, start_pos, {q, k, v, idx_q, idx_k}, out) {
		return qwen4_cpu_prefill_project(batch, lora, batch.layer_out, block.attn_output, out)
	}
	for index in 0 ..< batch.rows {
		projected := Qwen4_Attention_Projected{
			qwen4_cpu_prefill_row(q, index, q_width),
			qwen4_cpu_prefill_row(k, index, kv_width),
			qwen4_cpu_prefill_row(v, index, kv_width),
			qwen4_cpu_prefill_row(idx_q, index, idx_q_width),
			qwen4_cpu_prefill_row(idx_k, index, idx_k_width),
		}
		qwen4_attention_step(state, block, layer, start_pos+index, projected, qwen4_cpu_prefill_row(out, index, out_width), pooled_prefix_ready = true)
	}
	return qwen4_cpu_prefill_project(batch, lora, batch.layer_out, block.attn_output, out)
}

@(private)
qwen4_cpu_prefill_moe :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	block: ^Qwen4_Block_Weights,
	layer, start_pos: int,
) -> bool {
	tracy.zone("qwen4.prefill_moe", u64(layer))
	cfg := &state.cfg
	s := &state.scratch
	count := batch.rows
	width := state.width
	top := cfg.expert_used_count
	logits := batch.temporary[:count*cfg.expert_count]
	qwen4_router_logits(weights, logits, block, batch.mixed, count, &batch.mats, batch.pool, &batch.mats) or_return
	for index in 0 ..< count {
		row := qwen4_cpu_prefill_row(logits, index, cfg.expert_count)
		if !qwen4_router_finite(row) {
			copy(s.router_logits, row)
			return false
		}
		cpu.qwen4_moe_route(s.experts, qwen4_cpu_prefill_row(batch.expert_prob, index, top), row, s.router_probs)
		for &id, slot in batch.expert_ids[index*top:][:top] {
			id = i32(s.experts[slot])
		}
	}
	qwen4_batch_routes_build(&batch.routes, count, batch.expert_ids[:count*top], batch.expert_prob[:count*top]) or_return
	qwen4_batch_routes_split_by_slabs(&batch.routes, nil) or_return

	out := batch.layer_out[:count*width]
	slice.zero(out)
	route_partials := batch.temporary[:count*top*width]
	if !qwen4_moe_cpu_run_buckets(
		&batch.moe, block, layer, &batch.routes, batch.mixed, out, batch.pool, route_partials, all_routes_on_cpu = true,
		lora = weights.lora, hadamard = &weights.cfg.hadamard,
	) {
		for index in 0 ..< count {
			copy(s.mixed, qwen4_cpu_prefill_row(batch.mixed, index, width))
			qwen4_moe_layer(weights, state, &batch.mats, batch.pool, block, layer, start_pos+index, nil) or_return
			copy(qwen4_cpu_prefill_row(out, index, width), s.layer_out)
		}
		return true
	}

	work := Qwen4_Bump{data = batch.temporary}
	shared_width := cfg.shared_ff_len
	gate := qwen4_bump_take(&work, count*shared_width)
	up := qwen4_bump_take(&work, count*shared_width)
	shared_out := qwen4_bump_take(&work, count*width)
	gate_weight := qwen4_mat_weight(block.ffn_gate_shexp)
	up_weight := qwen4_mat_weight(block.ffn_up_shexp)
	if cpu.mat_mul_prepare_rows(batch.mixed, count, width, gate_weight.dtype, up_weight.dtype, &batch.mats, batch.pool) != .None {
		return false
	}
	cpu.mat_mul_pair_prepared(gate, up, gate_weight, up_weight, batch.mixed, count, &batch.mats, batch.pool)
	lora_apply_view(weights.lora, gate, batch.mixed, block.ffn_gate_shexp, count)
	lora_apply_view(weights.lora, up, batch.mixed, block.ffn_up_shexp, count)
	for index in 0 ..< count {
		gate_row := qwen4_cpu_prefill_row(gate, index, shared_width)
		cpu.swiglu(gate_row, gate_row, qwen4_cpu_prefill_row(up, index, shared_width))
	}
	qwen4_cpu_prefill_project(batch, weights.lora, shared_out, block.ffn_down_shexp, gate) or_return
	shared_bias := qwen4_f32_tensor(block.ffn_gate_inp_shexp)
	for index in 0 ..< count {
		cpu.qwen4_moe_add_shared(
			qwen4_cpu_prefill_row(out, index, width),
			qwen4_cpu_prefill_row(shared_out, index, width),
			shared_bias,
			qwen4_cpu_prefill_row(batch.mixed, index, width),
		)
	}
	return true
}
