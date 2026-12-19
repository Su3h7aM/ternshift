package model

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// These tests pin the observable behavior of qwen4_forward_tokens on the tiny
// synthetic model: a prompt fed as a batch, in split chunks or one token at a
// time must leave identical recurrent, attention and PLE state and produce
// identical logits. Any layer-major batching of CPU prefill must keep them green.

@(private = "file")
Prefill_Fixture :: struct {
	model:   Tiny_Qwen4,
	state:   Qwen4_State,
	scratch: cpu.Scratch,
}

@(test)
qwen4_multimodal_prefill :: proc(t: ^testing.T) {
	batch, single: Prefill_Fixture
	batch.state = prefill_fixture_init(&batch.model, &batch.scratch) or_else {}
	defer prefill_fixture_destroy(&batch.model, &batch.state, &batch.scratch)
	single.state = prefill_fixture_init(&single.model, &single.scratch) or_else {}
	defer prefill_fixture_destroy(&single.model, &single.state, &single.scratch)
	tokens := []u32{1, 2, 2, 2, 2, 2, 2, 3, 4}
	rows: [6*TINY_W]f32
	for &value, index in rows {
		value = f32(index%13-6)*0.05
	}
	coords: [9][4]int
	next, valid := build_mrope_positions(coords[:], tokens, {{1, 2, 3}}, 0)
	testing.expect(t, valid)
	input := Multimodal_Input{tokens, {{1, 6, rows[:], nil, 0}}, coords[:], next}
	logits, ok := qwen4_forward_multimodal(&batch.model.weights, &batch.state, &batch.scratch, nil, input)
	testing.expect(t, ok)
	for index in 0 ..< 7 {
		chunk, sliced := slice_multimodal_input(input, index, 1)
		defer delete(chunk.embed_spans)
		testing.expect(t, sliced)
		_, step_ok := qwen4_forward_multimodal(&single.model.weights, &single.state, &single.scratch, nil, chunk, false)
		testing.expect(t, step_ok)
		if index == 4 {
			expect_slice_equal(t, "injected row", single.state.scratch.embd, rows[3*TINY_W:][:TINY_W])
		}
	}
	testing.expect_value(t, single.state.rope_pos_delta, -3)
	testing.expect_value(t, single.state.rope_pool.coords, coords[4])
	testing.expect_value(t, single.state.pos, 7)
	executor := Qwen4_Vk_Hybrid_Executor{weights = &single.model.weights}
	snapshot: Qwen4_Vk_Hybrid_Snapshot
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snapshot, &executor, &single.state), .None)
	defer qwen4_vk_hybrid_snapshot_destroy(&snapshot)
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_save(&executor, &single.state, &snapshot), .None)
	single.state.rope_pos_delta = 0
	single.state.rope_pool = {}
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_restore(&executor, &single.state, &snapshot), .None)
	testing.expect_value(t, single.state.rope_pos_delta, -3)
	testing.expect_value(t, qwen4_rope_coords(&single.state, 4), coords[4])
	for index in 7 ..< len(tokens) {
		result, decoded := qwen4_forward_token(&single.model.weights, &single.state, &single.scratch, nil, i32(tokens[index]), index)
		testing.expect(t, decoded)
		if index+1 == len(tokens) {
			expect_slice_equal(t, "multimodal logits", result, logits)
		}
	}
	expect_state_equal(t, &batch.state, &single.state)
	qwen4_state_reset(&single.state)
	testing.expect_value(t, single.state.rope_pos_delta, 0)
	testing.expect(t, !single.state.rope_pool.valid)
}

@(private = "file")
prefill_fixture_init :: proc(model: ^Tiny_Qwen4, scratch: ^cpu.Scratch) -> (state: Qwen4_State, ok: bool) {
	if !tiny_init(model) {
		return {}, false
	}
	err: Qwen4_Error
	state, err = qwen4_state_init(&model.weights, TINY_SEQ)
	if err != .None {
		tiny_destroy(model)
		return {}, false
	}
	if cpu.scratch_init(scratch, TINY_HIDDEN) != nil {
		qwen4_state_destroy(&state)
		tiny_destroy(model)
		return {}, false
	}
	return state, true
}

@(private = "file")
prefill_fixture_destroy :: proc(model: ^Tiny_Qwen4, state: ^Qwen4_State, scratch: ^cpu.Scratch) {
	cpu.scratch_destroy(scratch)
	qwen4_state_destroy(state)
	tiny_destroy(model)
}

@(private = "file")
expect_slice_equal :: proc(t: ^testing.T, what: string, a, b: []$T, loc := #caller_location) {
	if !testing.expectf(t, len(a) == len(b), "%s: length %d vs %d", what, len(a), len(b), loc = loc) {
		return
	}
	for value, index in a {
		if value != b[index] {
			testing.expectf(t, false, "%s differs at %d: %v vs %v", what, index, value, b[index], loc = loc)
			return
		}
	}
}

// expect_state_equal compares every piece of per-sequence state the forward
// owns: position, residual, recurrent matrices and conv columns, attention and
// indexer caches, PLE history and convolution history.
@(private = "file")
expect_state_equal :: proc(t: ^testing.T, a, b: ^Qwen4_State, loc := #caller_location) {
	testing.expect_value(t, a.pos, b.pos, loc = loc)
	testing.expect_value(t, a.ple.history, b.ple.history, loc = loc)
	expect_slice_equal(t, "res_hc", a.res_hc, b.res_hc, loc)
	expect_slice_equal(t, "ple conv_hist", a.ple.conv_hist, b.ple.conv_hist, loc)
	for layer in 0 ..< len(a.recurrent) {
		expect_slice_equal(t, "recurrent conv", a.recurrent[layer].conv, b.recurrent[layer].conv, loc)
		expect_slice_equal(t, "recurrent state", a.recurrent[layer].state, b.recurrent[layer].state, loc)
		expect_slice_equal(t, "attention k", a.attention[layer].k, b.attention[layer].k, loc)
		expect_slice_equal(t, "attention v", a.attention[layer].v, b.attention[layer].v, loc)
		expect_slice_equal(t, "indexer raw", a.attention[layer].idx_raw, b.attention[layer].idx_raw, loc)
		expect_slice_equal(t, "indexer pooled", a.attention[layer].idx_pooled, b.attention[layer].idx_pooled, loc)
	}
}

@(private = "file")
expect_finite :: proc(t: ^testing.T, logits: []f32, loc := #caller_location) {
	testing.expect_value(t, len(logits), TINY_VOCAB, loc = loc)
	for value in logits {
		if !testing.expectf(t, !math.is_nan(value) && !math.is_inf(value), "non-finite logit %v", value, loc = loc) {
			return
		}
	}
}

@(private = "file")
PREFILL_TOKENS := [?]i32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}

@(private = "file")
PREFILL_NEXT := [?]i32{7, 11, 2}

// single_token_run feeds `tokens` one forward call at a time, computing logits
// only for the last, and returns a copy of those logits.
@(private = "file")
single_token_run :: proc(
	f: ^Prefill_Fixture,
	pool: ^tensor.Thread_Pool,
	tokens: []i32,
	start: int,
) -> (logits: []f32, ok: bool) {
	last: []f32
	for token, index in tokens {
		is_last := index+1 == len(tokens)
		out := qwen4_forward_token(&f.model.weights, &f.state, &f.scratch, pool, token, start+index, is_last) or_return
		if is_last {
			last = out
		}
	}
	return slice.clone(last), true
}

@(private = "file")
run_prefill_parity :: proc(t: ^testing.T, pool: ^tensor.Thread_Pool, cut := 4, prompt: []i32 = nil) {
	batch, single, split: Prefill_Fixture
	batch.state = prefill_fixture_init(&batch.model, &batch.scratch) or_else {}
	single.state = prefill_fixture_init(&single.model, &single.scratch) or_else {}
	split.state = prefill_fixture_init(&split.model, &split.scratch) or_else {}
	if !testing.expect(t, batch.state.max_seq == TINY_SEQ && single.state.max_seq == TINY_SEQ && split.state.max_seq == TINY_SEQ) {
		return
	}
	defer prefill_fixture_destroy(&batch.model, &batch.state, &batch.scratch)
	defer prefill_fixture_destroy(&single.model, &single.state, &single.scratch)
	defer prefill_fixture_destroy(&split.model, &split.state, &split.scratch)

	tokens := PREFILL_TOKENS[:] if prompt == nil else prompt

	// A: one batched call. B: one forward per token. C: two chunks, the second
	// at a nonzero start position, the first without logits.
	a_logits, a_ok := qwen4_forward_tokens(&batch.model.weights, &batch.state, &batch.scratch, pool, tokens, 0)
	testing.expect(t, a_ok)
	expect_finite(t, a_logits)
	a_copy := slice.clone(a_logits)
	defer delete(a_copy)

	b_logits, b_ok := single_token_run(&single, pool, tokens, 0)
	testing.expect(t, b_ok)
	defer delete(b_logits)

	none, c1_ok := qwen4_forward_tokens(&split.model.weights, &split.state, &split.scratch, pool, tokens[:cut], 0, false)
	testing.expect(t, c1_ok)
	testing.expect(t, none == nil)
	testing.expect_value(t, split.state.pos, cut)
	c_logits, c2_ok := qwen4_forward_tokens(&split.model.weights, &split.state, &split.scratch, pool, tokens[cut:], cut)
	testing.expect(t, c2_ok)
	c_copy := slice.clone(c_logits)
	defer delete(c_copy)

	expect_slice_equal(t, "batch vs single logits", a_copy, b_logits)
	expect_slice_equal(t, "batch vs split logits", a_copy, c_copy)
	expect_state_equal(t, &batch.state, &single.state)
	expect_state_equal(t, &batch.state, &split.state)
	testing.expect_value(t, batch.state.pos, len(tokens))

	// Continued decode from all three states must stay identical.
	for token, step in PREFILL_NEXT {
		pos := len(tokens)+step
		x, x_ok := qwen4_forward_token(&batch.model.weights, &batch.state, &batch.scratch, pool, token, pos)
		x_copy := slice.clone(x)
		defer delete(x_copy)
		y, y_ok := qwen4_forward_token(&single.model.weights, &single.state, &single.scratch, pool, token, pos)
		y_copy := slice.clone(y)
		defer delete(y_copy)
		z, z_ok := qwen4_forward_tokens(&split.model.weights, &split.state, &split.scratch, pool, []i32{token}, pos)
		testing.expect(t, x_ok && y_ok && z_ok)
		expect_slice_equal(t, "decode batch vs single", x_copy, y_copy)
		expect_slice_equal(t, "decode batch vs split", x_copy, z)
	}
	expect_state_equal(t, &batch.state, &single.state)
	expect_state_equal(t, &batch.state, &split.state)
}

@(test)
test_qwen4_cpu_prefill_matches_single_token_forwards :: proc(t: ^testing.T) {
	run_prefill_parity(t, nil)
}

@(test)
test_qwen4_cpu_prefill_hc_tiles_match_serial :: proc(t: ^testing.T) {
	run_hc_tile_parity(t, 9)
	run_hc_tile_parity(t, 25)
}

@(private = "file")
run_hc_tile_parity :: proc(t: ^testing.T, $count: int) {
	streams :: 4
	width :: 128
	hidden :: streams*width
	rank :: 256
	state := Qwen4_State{
		cfg = {hc_low_rank = rank, rms_epsilon = 1e-5},
		width = width, streams = streams, hidden = hidden,
	}
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	norm: [hidden]f32
	for &value, index in norm {
		value = 0.5 + f32(index%73)/128
	}
	norm_weight := Tensor_View{dtype = .F32, data = slice.reinterpret([]u8, norm[:]), rows = 1, cols = hidden}
	down := Tensor_View{dtype = .Q5_K, rows = rank+streams, cols = hidden}
	up := Tensor_View{dtype = .Q5_K, rows = hidden, cols = rank}
	down_data, down_err := make([]u8, down.rows*tensor.dtype_byte_size(down.dtype, down.cols))
	if !testing.expect_value(t, down_err, nil) {
		return
	}
	defer delete(down_data)
	down.data = down_data
	up_data, up_err := make([]u8, up.rows*tensor.dtype_byte_size(up.dtype, up.cols))
	if !testing.expect_value(t, up_err, nil) {
		return
	}
	defer delete(up_data)
	up.data = up_data
	fill_test_weight(down.data, down.dtype, 5)
	fill_test_weight(up.data, up.dtype, 9)
	weights := cpu.Qwen4_HC_Weights{
		norm = norm[:], down_inject = qwen4_mat_weight(down), up = qwen4_mat_weight(up),
		width = width, streams = streams, low_rank = rank, eps = state.cfg.rms_epsilon,
	}

	residual: [count*hidden]f32
	layer_out, mixed: [count*width]f32
	inject: [count*streams]f32
	temporary: [count*(2*hidden + 2*rank + streams)]f32
	for &value, index in residual {
		value = f32((index*17)%257-128)/128
	}
	for &value, index in layer_out {
		value = f32((index*11)%67-33)/128
	}
	for &value, index in inject {
		value = f32(index%23-11)/16
	}
	serial_residual := residual
	serial_inject := inject
	batch := Qwen4_Cpu_Prefill{
		pool = &pool, rows = count, residual = residual[:], layer_out = layer_out[:],
		inject = inject[:], mixed = mixed[:], temporary = temporary[:],
	}
	if !testing.expect_value(t, cpu.scratch_init(&batch.mats, hidden, count), nil) {
		return
	}
	defer cpu.scratch_destroy(&batch.mats)
	if !testing.expect(t, qwen4_cpu_prefill_mix(&state, &batch, norm_weight, down, up, nil, 0, .Attn, apply_inject = true)) {
		return
	}

	normed, gate: [hidden]f32
	projection: [rank+streams]f32
	want: [width]f32
	work := cpu.Qwen4_HC_Scratch{normed[:], projection[:], gate[:]}
	for index in 0 ..< count {
		row := qwen4_cpu_prefill_row(serial_residual[:], index, hidden)
		logits := qwen4_cpu_prefill_row(serial_inject[:], index, streams)
		cpu.qwen4_hc_inject(row, qwen4_cpu_prefill_row(layer_out[:], index, width), logits, streams, width)
		cpu.qwen4_hc_mix(want[:], logits, row, weights, work, &batch.mats)
		expect_slice_equal(t, "HC mixed", qwen4_cpu_prefill_row(mixed[:], index, width), want[:])
	}
	expect_slice_equal(t, "HC residual", residual[:], serial_residual[:])
	expect_slice_equal(t, "HC injection logits", inject[:], serial_inject[:])
}

@(test)
test_qwen4_cpu_prefill_completes_partial_pool_after_pooled_prefix :: proc(t: ^testing.T) {
	run_prefill_parity(t, nil, cut = 6)
}

@(test)
test_qwen4_cpu_prefill_dense_to_sparse :: proc(t: ^testing.T) {
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	prompt: [len(PREFILL_TOKENS)+len(PREFILL_NEXT)]i32
	copy(prompt[:], PREFILL_TOKENS[:])
	copy(prompt[len(PREFILL_TOKENS):], PREFILL_NEXT[:])
	run_prefill_parity(t, &pool, cut = len(PREFILL_TOKENS), prompt = prompt[:])
}

@(test)
test_qwen4_cpu_prefill_dense_pool_budget :: proc(t: ^testing.T) {
	ratios := [?]i32{0, 5}
	cfg := Qwen4_Config{compress_ratios = ratios[:], indexer_top_k = 8}
	testing.expect(t, qwen4_cpu_prefill_attention_dense_eligible(&cfg, 9))
	testing.expect(t, !qwen4_cpu_prefill_attention_dense_eligible(&cfg, 10))
	cfg.indexer_top_k = 4
	testing.expect(t, qwen4_cpu_prefill_attention_dense_eligible(&cfg, 4))
	testing.expect(t, !qwen4_cpu_prefill_attention_dense_eligible(&cfg, 5))
	cfg.indexer_top_k = QWEN4_CPU_PREFILL_ROWS+5
	testing.expect(t, qwen4_cpu_prefill_attention_dense_eligible(&cfg, QWEN4_CPU_PREFILL_ROWS))
	testing.expect(t, !qwen4_cpu_prefill_attention_dense_eligible(&cfg, QWEN4_CPU_PREFILL_ROWS+1))
}

@(test)
test_qwen4_cpu_prefill_attention_excludes_invalid_scores :: proc(t: ^testing.T) {
	cells :: QWEN4_ATTENTION_SIMD_MIN_ROWS+3
	kpool :: 2
	heads :: 4
	kv_heads :: 2
	head_dim :: 3
	kv_width :: kv_heads*head_dim
	invalid_scores := [?]f32{math.nan_f32(), -math.INF_F32}
	for invalid, trial in invalid_scores {
		pool_scores: [cells/kpool]f32
		pool_scores[1] = invalid
		pool_scores[len(pool_scores)-1] = invalid_scores[1-trial]
		mask_storage: [cells]bool
		mask := qwen4_cpu_prefill_attention_mask(mask_storage[:], pool_scores[:], kpool)
		if !testing.expect_value(t, len(mask), cells) {
			return
		}

		keys, values: [cells*kv_width]f32
		for visible, cell in mask {
			excluded := cell/kpool == 1 || cell/kpool == len(pool_scores)-1
			testing.expect_value(t, visible, !excluded)
			for offset in 0 ..< kv_width {
				index := cell*kv_width+offset
				keys[index] = math.nan_f32() if excluded else f32(index%19-9)/7
				values[index] = math.nan_f32() if excluded else f32(index%23-11)/5
			}
		}
		query: [heads*head_dim]f32
		for &value, index in query {
			value = f32(index-5)/3
		}
		packed: [cells/4*kv_width]Qwen4_Attention_Key_Lanes
		qwen4_attention_pack_keys(packed[:], keys[:], kv_heads, head_dim)
		scores, reference_scores: [cells]f32
		got, reference: [heads*head_dim]f32
		qwen4_attention_cells(
			got[:], query[:], scores[:], keys[:], values[:], mask, cells, heads, kv_heads, head_dim, packed[:],
		)
		qwen4_attention_cells(
			reference[:], query[:], reference_scores[:], keys[:], values[:], mask, cells, heads, kv_heads, head_dim,
		)
		expect_slice_equal(t, "attention output", got[:], reference[:])
		expect_slice_equal(t, "attention score scratch", scores[:], reference_scores[:])
	}
}

@(test)
test_qwen4_cpu_prefill_dense_causal_rows :: proc(t: ^testing.T) {
	fixture: Prefill_Fixture
	fixture.state = prefill_fixture_init(&fixture.model, &fixture.scratch) or_else {}
	if !testing.expect_value(t, fixture.state.max_seq, TINY_SEQ) {
		return
	}
	defer prefill_fixture_destroy(&fixture.model, &fixture.state, &fixture.scratch)
	weights := &fixture.model.weights
	serial, err := qwen4_state_init(weights, TINY_SEQ)
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&serial)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	start :: 6
	rows :: 5
	layer :: 1
	for token, pos in PREFILL_TOKENS[:start] {
		_, batch_ok := qwen4_forward_token(weights, &fixture.state, &fixture.scratch, nil, token, pos, false)
		_, serial_ok := qwen4_forward_token(weights, &serial, &fixture.scratch, nil, token, pos, false)
		if !testing.expect(t, batch_ok && serial_ok) {
			return
		}
	}
	batch: Qwen4_Cpu_Prefill
	defer qwen4_cpu_prefill_destroy(&batch, fixture.state.allocator)
	if !testing.expect(t, qwen4_cpu_prefill_init(&batch, &fixture.state, &pool, rows)) {
		return
	}
	batch.rows = rows
	for &value, index in batch.mixed {
		value = f32(index%17-8)*0.1
	}
	block := &weights.blocks[layer]
	if !testing.expect(t, qwen4_cpu_prefill_attention(&fixture.state, &batch, block, layer, start)) {
		return
	}
	for row in 0 ..< rows {
		copy(serial.scratch.mixed, qwen4_cpu_prefill_row(batch.mixed, row, serial.width))
		qwen4_attention_layer(weights, &serial, &fixture.scratch, nil, block, layer, start+row)
		expect_slice_equal(t, "attention row", qwen4_cpu_prefill_row(batch.layer_out, row, serial.width), serial.scratch.layer_out)
	}
	batch_cache := fixture.state.attention[layer]
	serial_cache := serial.attention[layer]
	expect_slice_equal(t, "attention key cache", batch_cache.k, serial_cache.k)
	expect_slice_equal(t, "attention value cache", batch_cache.v, serial_cache.v)
	expect_slice_equal(t, "attention raw indexer cache", batch_cache.idx_raw, serial_cache.idx_raw)
	expect_slice_equal(t, "attention pooled indexer cache", batch_cache.idx_pooled, serial_cache.idx_pooled)
}

@(test)
test_qwen4_cpu_prefill_matches_single_token_forwards_pooled :: proc(t: ^testing.T) {
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	run_prefill_parity(t, &pool)
}

@(test)
test_qwen4_cpu_prefill_gdn_quantized_chunks_and_decode :: proc(t: ^testing.T) {
	run_gdn_chunk_parity(t, .Q8_0)
	run_gdn_chunk_parity(t, .BF16)
}

@(private = "file")
run_gdn_chunk_parity :: proc(t: ^testing.T, gate_dtype: tensor.DType) {
	fixture: Qwen4_Vk_Hybrid_Fixture
	defer qwen4_vk_hybrid_fixture_destroy(&fixture)
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fixture)) {
		return
	}
	weights := &fixture.weights
	serial, err := qwen4_state_init(weights, fixture.state.max_seq)
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&serial)

	capacity :: 5
	layer :: 0
	batch: Qwen4_Cpu_Prefill
	defer qwen4_cpu_prefill_destroy(&batch, fixture.state.allocator)
	if !testing.expect(t, qwen4_cpu_prefill_init(&batch, &fixture.state, &fixture.pool, capacity)) {
		return
	}
	block := weights.blocks[layer]
	qkv := block.attn_qkv_gate
	qkv_data, qkv_err := make([]u8, qkv.rows*tensor.dtype_byte_size(.Q5_K, qkv.cols))
	if !testing.expect_value(t, qkv_err, nil) {
		return
	}
	defer delete(qkv_data)
	fill_test_weight(qkv_data, .Q5_K, 13)
	block.attn_qkv_gate = {data = qkv_data, dtype = .Q5_K, rows = qkv.rows, cols = qkv.cols}

	gate_bf16: []u16
	if gate_dtype == .BF16 {
		gate := block.ssm_beta_alpha
		gate_err: mem.Allocator_Error
		gate_bf16, gate_err = make([]u16, gate.rows*gate.cols)
		if !testing.expect_value(t, gate_err, nil) {
			return
		}
		for &value, index in gate_bf16 {
			value = quant.f32_to_bf16(f32(index%101-50)/512)
		}
		block.ssm_beta_alpha = {
			data = slice.reinterpret([]u8, gate_bf16), dtype = .BF16, rows = gate.rows, cols = gate.cols,
		}
	}
	defer delete(gate_bf16)
	width := fixture.state.width
	position := 0
	chunks := [2]int{2, capacity}
	for count in chunks {
		batch.rows = count
		for &value, index in batch.mixed[:count*width] {
			value = f32(((position*width+index)*17)%103-51)*0.01
		}
		if !testing.expect(t, qwen4_cpu_prefill_gdn(&fixture.state, &batch, &block, layer)) {
			return
		}
		for row in 0 ..< count {
			copy(serial.scratch.mixed, qwen4_cpu_prefill_row(batch.mixed, row, width))
			qwen4_gdn_layer(weights, &serial, &fixture.scratch, nil, &block, layer)
			expect_slice_equal(t, "GDN prefill row", qwen4_cpu_prefill_row(batch.layer_out, row, width), serial.scratch.layer_out)
		}
		expect_slice_equal(t, "GDN prefill convolution history", fixture.state.recurrent[layer].conv, serial.recurrent[layer].conv)
		expect_slice_equal(t, "GDN prefill recurrent state", fixture.state.recurrent[layer].state, serial.recurrent[layer].state)
		position += count
	}

	for &value, index in fixture.state.scratch.mixed {
		value = f32(index%13-6)*0.07
	}
	copy(serial.scratch.mixed, fixture.state.scratch.mixed)
	qwen4_gdn_layer(weights, &fixture.state, &fixture.scratch, &fixture.pool, &block, layer)
	qwen4_gdn_layer(weights, &serial, &fixture.scratch, nil, &block, layer)
	expect_slice_equal(t, "GDN continuation output", fixture.state.scratch.layer_out, serial.scratch.layer_out)
	expect_slice_equal(t, "GDN continuation convolution history", fixture.state.recurrent[layer].conv, serial.recurrent[layer].conv)
	expect_slice_equal(t, "GDN continuation recurrent state", fixture.state.recurrent[layer].state, serial.recurrent[layer].state)
}

// A no-logits prefill returns nil, advances position and state exactly like the
// logits variant, and a one-token chunk and an empty chunk behave.
@(test)
test_qwen4_cpu_prefill_no_logits_and_edges :: proc(t: ^testing.T) {
	with_logits, without: Prefill_Fixture
	with_logits.state = prefill_fixture_init(&with_logits.model, &with_logits.scratch) or_else {}
	without.state = prefill_fixture_init(&without.model, &without.scratch) or_else {}
	if !testing.expect(t, with_logits.state.max_seq == TINY_SEQ && without.state.max_seq == TINY_SEQ) {
		return
	}
	defer prefill_fixture_destroy(&with_logits.model, &with_logits.state, &with_logits.scratch)
	defer prefill_fixture_destroy(&without.model, &without.state, &without.scratch)

	tokens := PREFILL_TOKENS[:6]
	empty, empty_ok := qwen4_forward_tokens(&without.model.weights, &without.state, &without.scratch, nil, nil, 0)
	testing.expect(t, empty_ok && empty == nil)
	testing.expect_value(t, without.state.pos, 0)

	_, a_ok := qwen4_forward_tokens(&with_logits.model.weights, &with_logits.state, &with_logits.scratch, nil, tokens, 0)
	b, b_ok := qwen4_forward_tokens(&without.model.weights, &without.state, &without.scratch, nil, tokens, 0, false)
	testing.expect(t, a_ok && b_ok)
	testing.expect(t, b == nil)
	expect_state_equal(t, &with_logits.state, &without.state)
}

// Reset after a prefill must rewind the position, PLE history and recurrent
// state so the same prompt reproduces the same logits.
@(test)
test_qwen4_cpu_prefill_repeatable_after_reset :: proc(t: ^testing.T) {
	f: Prefill_Fixture
	f.state = prefill_fixture_init(&f.model, &f.scratch) or_else {}
	if !testing.expect(t, f.state.max_seq == TINY_SEQ) {
		return
	}
	defer prefill_fixture_destroy(&f.model, &f.state, &f.scratch)

	tokens := PREFILL_TOKENS[:]
	first, ok1 := qwen4_forward_tokens(&f.model.weights, &f.state, &f.scratch, nil, tokens, 0)
	testing.expect(t, ok1)
	saved := slice.clone(first)
	defer delete(saved)
	qwen4_state_reset(&f.state)
	testing.expect_value(t, f.state.pos, 0)
	again, ok2 := qwen4_forward_tokens(&f.model.weights, &f.state, &f.scratch, nil, tokens, 0)
	testing.expect(t, ok2)
	expect_slice_equal(t, "logits after reset", saved, again)
}

@(private = "file")
QWEN4_PREFILL_LORA_NAMES :: [?]string{
	"blk.0.attn_qkv_gate.weight",
	"blk.0.ssm_beta_alpha.weight",
	"blk.0.ssm_out.weight",
	"blk.0.ffn_gate_shexp.weight",
	"blk.0.ffn_up_shexp.weight",
	"blk.0.ffn_down_shexp.weight",
	"blk.1.attn_q.weight",
	"blk.1.attn_k.weight",
	"blk.1.attn_v.weight",
	"blk.1.attn_output.weight",
	"blk.1.indexer.q_proj.weight",
	"blk.1.indexer.k_proj.weight",
	"blk.1.ffn_gate_shexp.weight",
	"blk.1.ffn_up_shexp.weight",
	"blk.1.ffn_down_shexp.weight",
	"output.weight",
}

@(private = "file")
qwen4_prefill_lora_name_views :: proc(model: ^Tiny_Qwen4, infos: ^[len(QWEN4_PREFILL_LORA_NAMES)]gguf.Tensor) {
	recurrent := &model.weights.blocks[0]
	full := &model.weights.blocks[1]
	views := [?]^Tensor_View{
		&recurrent.attn_qkv_gate,
		&recurrent.ssm_beta_alpha,
		&recurrent.ssm_out,
		&recurrent.ffn_gate_shexp,
		&recurrent.ffn_up_shexp,
		&recurrent.ffn_down_shexp,
		&full.attn_q,
		&full.attn_k,
		&full.attn_v,
		&full.attn_output,
		&full.indexer_q_proj,
		&full.indexer_k_proj,
		&full.ffn_gate_shexp,
		&full.ffn_up_shexp,
		&full.ffn_down_shexp,
		&model.weights.output,
	}
	names := QWEN4_PREFILL_LORA_NAMES
	for view, index in views {
		infos[index].name = names[index]
		view.info = &infos[index]
	}
}

@(private = "file")
run_qwen4_cpu_prefill_lora_parity :: proc(t: ^testing.T, scale: f32) {
	sequential, batched: Prefill_Fixture
	sequential.state = prefill_fixture_init(&sequential.model, &sequential.scratch) or_else {}
	batched.state = prefill_fixture_init(&batched.model, &batched.scratch) or_else {}
	if !testing.expectf(
		t,
		sequential.state.max_seq == TINY_SEQ && batched.state.max_seq == TINY_SEQ,
		"tiny Qwen4 fixtures must initialize",
	) {
		return
	}
	defer prefill_fixture_destroy(&sequential.model, &sequential.state, &sequential.scratch)
	defer prefill_fixture_destroy(&batched.model, &batched.state, &batched.scratch)

	sequential_infos: [len(QWEN4_PREFILL_LORA_NAMES)]gguf.Tensor
	batched_infos: [len(QWEN4_PREFILL_LORA_NAMES)]gguf.Tensor
	qwen4_prefill_lora_name_views(&sequential.model, &sequential_infos)
	qwen4_prefill_lora_name_views(&batched.model, &batched_infos)

	adapter: LoRA_Adapter
	defer qwen4_lora_test_adapter_destroy(&adapter)
	adapter.user_scale = scale
	if !testing.expectf(
		t,
		qwen4_lora_test_add_fixture_targets(&adapter, &sequential.model.weights),
		"LoRA fixture adapter must cover the tiny Qwen4 projections",
	) {
		return
	}
	sequential.model.weights.lora = &adapter
	batched.model.weights.lora = &adapter

	tokens := PREFILL_TOKENS[:]
	sequential_logits, sequential_ok := single_token_run(&sequential, nil, tokens, 0)
	if !testing.expect(t, sequential_ok) {
		return
	}
	defer delete(sequential_logits)

	prefill: Qwen4_Cpu_Prefill
	defer qwen4_cpu_prefill_destroy(&prefill, batched.state.allocator)
	if !testing.expect(t, qwen4_cpu_prefill_init(&prefill, &batched.state, nil, len(tokens))) {
		return
	}
	if !testing.expect(t, qwen4_cpu_prefill_run(&batched.model.weights, &batched.state, &prefill, tokens, 0)) {
		return
	}
	qwen4_hc_head(&batched.model.weights, &batched.state, &batched.scratch, nil, lora = batched.model.weights.lora)
	qwen4_project_vec(
		&batched.model.weights,
		batched.state.scratch.logits,
		batched.model.weights.output,
		batched.state.scratch.head,
		&batched.scratch,
		nil,
	)
	batched_logits := slice.clone(batched.state.scratch.logits)
	defer delete(batched_logits)
	expect_slice_equal(t, "batched CPU prefill LoRA logits", sequential_logits, batched_logits)
	expect_state_equal(t, &sequential.state, &batched.state)

	qwen4_state_reset(&batched.state)
	forward_logits, forward_ok := qwen4_forward_tokens(
		&batched.model.weights, &batched.state, &batched.scratch, nil, tokens, 0, true,
	)
	if !testing.expect(t, forward_ok) {
		return
	}
	expect_slice_equal(t, "qwen4_forward_tokens LoRA prefill logits", batched_logits, forward_logits)
	expect_state_equal(t, &sequential.state, &batched.state)

	next_token := PREFILL_NEXT[0]
	sequential_next_raw, sequential_next_ok := qwen4_forward_token(
		&sequential.model.weights, &sequential.state, &sequential.scratch, nil, next_token, len(tokens), true,
	)
	batched_next_raw, batched_next_ok := qwen4_forward_token(
		&batched.model.weights, &batched.state, &batched.scratch, nil, next_token, len(tokens), true,
	)
	if !testing.expect(t, sequential_next_ok && batched_next_ok) {
		return
	}
	sequential_next := slice.clone(sequential_next_raw)
	defer delete(sequential_next)
	batched_next := slice.clone(batched_next_raw)
	defer delete(batched_next)
	expect_slice_equal(t, "CPU prefill LoRA decode logits", sequential_next, batched_next)
	expect_state_equal(t, &sequential.state, &batched.state)
}

@(test)
test_qwen4_cpu_prefill_matches_single_token_lora :: proc(t: ^testing.T) {
	for scale in ([?]f32{1, 100}) {
		run_qwen4_cpu_prefill_lora_parity(t, scale)
	}
}
