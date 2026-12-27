package model

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import cpu "../cpu"

// Deterministic Qwen4 Hyper-Connection CPU LoRA tests.

@(private = "file")
hc_lora_test_set_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	a, b: []f32,
) {
	if adapter.pairs == nil {
		adapter.pairs = make(map[string]LoRA_Pair)
	}
	key, _ := strings.clone(name)
	adapter.pairs[key] = LoRA_Pair{
		name  = key,
		rank  = rank,
		rows  = rows,
		cols  = cols,
		scale = scale,
		a     = slice.clone(a),
		b     = slice.clone(b),
	}
	adapter.hc_active = true
}

@(private = "file")
hc_lora_test_add_seeded_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	seed: f32,
) {
	a := make([]f32, rank*cols)
	b := make([]f32, rows*rank)
	for &value, index in a {
		value = f32((index%9)-4)*0.013 + seed*0.007
	}
	for &value, index in b {
		value = f32((index%11)-5)*0.011 - seed*0.005
	}
	hc_lora_test_set_pair(adapter, name, rank, rows, cols, scale, a, b)
	delete(a)
	delete(b)
}

@(private = "file")
hc_lora_test_add_block_pairs :: proc(
	adapter: ^LoRA_Adapter,
	layer: int,
	scale: f32,
	seed: f32,
) {
	hc_lora_test_add_seeded_pair(
		adapter, fmt.tprintf("blk.%d.hc_attn_down_inject.weight", layer),
		2, TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, scale, seed+1,
	)
	hc_lora_test_add_seeded_pair(
		adapter, fmt.tprintf("blk.%d.hc_attn_up.weight", layer),
		2, TINY_HIDDEN, TINY_LOW_RANK, scale, seed+2,
	)
	hc_lora_test_add_seeded_pair(
		adapter, fmt.tprintf("blk.%d.hc_ffn_down_inject.weight", layer),
		2, TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, scale, seed+3,
	)
	hc_lora_test_add_seeded_pair(
		adapter, fmt.tprintf("blk.%d.hc_ffn_up.weight", layer),
		2, TINY_HIDDEN, TINY_LOW_RANK, scale, seed+4,
	)
}

@(private = "file")
hc_lora_test_add_head_pairs :: proc(adapter: ^LoRA_Adapter, scale: f32, seed: f32) {
	hc_lora_test_add_seeded_pair(
		adapter, "output_hc_down.weight", 2, TINY_LOW_RANK, TINY_HIDDEN, scale, seed+5,
	)
	hc_lora_test_add_seeded_pair(
		adapter, "output_hc_up.weight", 2, TINY_HIDDEN, TINY_LOW_RANK, scale, seed+6,
	)
}

@(private = "file")
hc_lora_test_add_all_pairs :: proc(adapter: ^LoRA_Adapter, scale: f32) {
	for layer in 0 ..< 2 {
		hc_lora_test_add_block_pairs(adapter, layer, scale, f32(layer*8))
	}
	hc_lora_test_add_head_pairs(adapter, scale, 16)
}

@(private = "file")
Qwen4_HC_LoRA_Fixture :: struct {
	model:   Tiny_Qwen4,
	state:   Qwen4_State,
	scratch: cpu.Scratch,
}

@(private = "file")
hc_lora_test_fixture_init :: proc(f: ^Qwen4_HC_LoRA_Fixture) -> bool {
	if !tiny_init(&f.model) {
		return false
	}
	state, state_err := qwen4_state_init(&f.model.weights, TINY_SEQ)
	if state_err != .None {
		tiny_destroy(&f.model)
		return false
	}
	f.state = state
	if cpu.scratch_init(&f.scratch, TINY_HIDDEN) != nil {
		qwen4_state_destroy(&f.state)
		tiny_destroy(&f.model)
		return false
	}
	return true
}

@(private = "file")
hc_lora_test_fixture_destroy :: proc(f: ^Qwen4_HC_LoRA_Fixture) {
	cpu.scratch_destroy(&f.scratch)
	qwen4_state_destroy(&f.state)
	tiny_destroy(&f.model)
	f^ = {}
}

@(private = "file")
hc_lora_test_tokenwise :: proc(
	f: ^Qwen4_HC_LoRA_Fixture,
	tokens: []i32,
) -> ([]f32, bool) {
	last: []f32
	for token, index in tokens {
		want_logits := index+1 == len(tokens)
		out, ok := qwen4_forward_token(
			&f.model.weights, &f.state, &f.scratch, nil, token, index, want_logits,
		)
		if !ok {
			return nil, false
		}
		if want_logits {
			last = out
		}
	}
	return slice.clone(last), true
}

@(private = "file")
hc_lora_test_expect_finite :: proc(t: ^testing.T, logits: []f32, label: string) {
	testing.expect_value(t, len(logits), TINY_VOCAB)
	for value in logits {
		if !testing.expectf(t, !math.is_nan(value) && !math.is_inf(value), "%s: non-finite logit %v", label, value) {
			return
		}
	}
}

@(private = "file")
hc_lora_test_expect_slice_equal :: proc(t: ^testing.T, what: string, a, b: []$T) {
	testing.expectf(t, slice.equal(a, b), "%s: slices differ", what)
}

@(private = "file")
hc_lora_test_expect_state_equal :: proc(t: ^testing.T, a, b: ^Qwen4_State) {
	testing.expect_value(t, a.pos, b.pos)
	testing.expectf(t, slice.equal(a.res_hc, b.res_hc), "residual state differs")
	for layer in 0 ..< len(a.recurrent) {
		testing.expectf(t, slice.equal(a.recurrent[layer].conv, b.recurrent[layer].conv), "recurrent conv differs")
		testing.expectf(t, slice.equal(a.recurrent[layer].state, b.recurrent[layer].state), "recurrent state differs")
		testing.expectf(t, slice.equal(a.attention[layer].k, b.attention[layer].k), "attention k differs")
		testing.expectf(t, slice.equal(a.attention[layer].v, b.attention[layer].v), "attention v differs")
		testing.expectf(t, slice.equal(a.attention[layer].idx_raw, b.attention[layer].idx_raw), "indexer raw differs")
		testing.expectf(t, slice.equal(a.attention[layer].idx_pooled, b.attention[layer].idx_pooled), "indexer pooled differs")
	}
}

@(test)
test_qwen4_hc_lora_cpu_token_prefill_batch_verify_parity :: proc(t: ^testing.T) {
	sequential, prefill, batch, window: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&sequential)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&sequential)
	if !testing.expect(t, hc_lora_test_fixture_init(&prefill)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&prefill)
	if !testing.expect(t, hc_lora_test_fixture_init(&batch)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&batch)
	if !testing.expect(t, hc_lora_test_fixture_init(&window)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&window)

	adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter)
	hc_lora_test_add_all_pairs(&adapter, 0.75)
	for fixture in ([4]^Qwen4_HC_LoRA_Fixture{&sequential, &prefill, &batch, &window}) {
		fixture.model.weights.lora = &adapter
	}

	tokens := [8]i32{3, 1, 4, 1, 5, 9, 2, 6}
	prefix := 4
	sequential_logits, sequential_ok := hc_lora_test_tokenwise(&sequential, tokens[:])
	if !testing.expect(t, sequential_ok) {
		return
	}
	defer delete(sequential_logits)
	hc_lora_test_expect_finite(t, sequential_logits, "token HC LoRA")

	prefill_logits, prefill_ok := qwen4_forward_tokens(
		&prefill.model.weights, &prefill.state, &prefill.scratch, nil, tokens[:], 0, true,
	)
	if !testing.expect(t, prefill_ok) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "token vs prefill HC LoRA logits", sequential_logits, prefill_logits)
	hc_lora_test_expect_state_equal(t, &sequential.state, &prefill.state)

	// A residency manager forces the token-by-token batch fallback.
	residency: Residency_Manager
	batch_logits, batch_ok := qwen4_forward_tokens(
		&batch.model.weights, &batch.state, &batch.scratch, nil, tokens[:], 0, true, &residency,
	)
	if !testing.expect(t, batch_ok) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "token vs batch HC LoRA logits", sequential_logits, batch_logits)
	hc_lora_test_expect_state_equal(t, &sequential.state, &batch.state)

	// A speculative verify window feeds a prefix then the remaining tokens and
	// must match the full prefill.
	_, prefix_ok := qwen4_forward_tokens(
		&window.model.weights, &window.state, &window.scratch, nil, tokens[:prefix], 0, false,
	)
	if !testing.expect(t, prefix_ok) {
		return
	}
	window_logits, window_ok := qwen4_forward_tokens(
		&window.model.weights, &window.state, &window.scratch, nil, tokens[prefix:], prefix, true,
	)
	if !testing.expect(t, window_ok) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "verify-window HC LoRA logits", sequential_logits, window_logits)
	hc_lora_test_expect_state_equal(t, &sequential.state, &window.state)

	{
	fused_fixture, split_fixture: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&fused_fixture)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&fused_fixture)
	if !testing.expect(t, hc_lora_test_fixture_init(&split_fixture)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&split_fixture)

	fused_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&fused_adapter)
	split_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&split_adapter)

	rank := 2
	scale: f32 = 1.25
	a := make([]f32, rank*TINY_HIDDEN)
	down_b := make([]f32, TINY_LOW_RANK*rank)
	inject_b := make([]f32, TINY_STREAMS*rank)
	fused_b := make([]f32, (TINY_LOW_RANK+TINY_STREAMS)*rank)
	defer delete(a)
	defer delete(down_b)
	defer delete(inject_b)
	defer delete(fused_b)
	for &value, index in a {
		value = f32((index%7)-3)*0.019 + 0.01
	}
	for &value, index in down_b {
		value = f32((index%5)-2)*0.023
	}
	for &value, index in inject_b {
		value = f32((index%5)-2)*0.031 - 0.01
	}
	copy(fused_b, down_b)
	copy(fused_b[TINY_LOW_RANK*rank:], inject_b)

	hc_lora_test_set_pair(&fused_adapter, "blk.0.hc_attn_down_inject.weight", rank, TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, scale, a, fused_b)
	up_a := make([]f32, rank*TINY_LOW_RANK)
	up_b := make([]f32, TINY_HIDDEN*rank)
	defer delete(up_a)
	defer delete(up_b)
	copy(up_a, a[:rank*TINY_LOW_RANK])
	hc_lora_test_set_pair(&fused_adapter, "blk.0.hc_attn_up.weight", rank, TINY_HIDDEN, TINY_LOW_RANK, scale, up_a, up_b)
	hc_lora_test_set_pair(&split_adapter, "blk.0.hc_attn_down.weight", rank, TINY_LOW_RANK, TINY_HIDDEN, scale, a, down_b)
	hc_lora_test_set_pair(&split_adapter, "blk.0.hc_attn_inject.weight", rank, TINY_STREAMS, TINY_HIDDEN, scale, a, inject_b)

	// Only the attn blocks differ in layout; give both the same (zero) up delta.
	fused_fixture.model.weights.lora = &fused_adapter
	split_fixture.model.weights.lora = &split_adapter
	tokens := [4]i32{1, 2, 3, 4}
	fused_logits, fused_ok := hc_lora_test_tokenwise(&fused_fixture, tokens[:])
	split_logits, split_ok := hc_lora_test_tokenwise(&split_fixture, tokens[:])
	if !testing.expect(t, fused_ok && split_ok) {
		return
	}
	defer delete(fused_logits)
	defer delete(split_logits)
	hc_lora_test_expect_slice_equal(t, "fused vs split HC slices logits", fused_logits, split_logits)
	hc_lora_test_expect_state_equal(t, &fused_fixture.state, &split_fixture.state)
	}
	{
	f: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&f)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&f)

	preact_adapter := LoRA_Adapter{user_scale = 1.5}
	defer lora_test_adapter_destroy(&preact_adapter)
	hc_lora_test_add_seeded_pair(
		&preact_adapter, "blk.0.hc_attn_down_inject.weight", 2,
		TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, 2, 0.3,
	)
	hc_lora_test_add_seeded_pair(
		&preact_adapter, "blk.0.hc_attn_up.weight", 2,
		TINY_HIDDEN, TINY_LOW_RANK, 2, 0.7,
	)

	for index in 0 ..< len(f.state.res_hc) {
		f.state.res_hc[index] = f32((index%13)-6)*0.07
	}
	block := &f.model.weights.blocks[0]
	qwen4_hc_mix_layer(&f.state, &f.scratch, block, attn = true, lora = &preact_adapter, layer = 0)

	got_mixed := slice.clone(f.state.scratch.mixed[:f.state.width])
	got_inject := slice.clone(f.state.scratch.inject[:f.state.streams])
	defer delete(got_mixed)
	defer delete(got_inject)

	want_mixed, want_inject := hc_lora_test_reference_mix(
		f.state.res_hc, block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up,
		f.state.width, f.state.streams, f.state.cfg.hc_low_rank, f.state.cfg.rms_epsilon,
		&preact_adapter, "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
	)
	defer delete(want_mixed)
	defer delete(want_inject)
	expect_slices_close(t, "HC pre-activation mix", got_mixed, want_mixed, 2e-4)
	expect_slices_close(t, "HC pre-activation inject", got_inject, want_inject, 2e-4)

	}
	{
	f: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&f)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&f)
	tokens := [4]i32{2, 4, 6, 1}
	base_logits, base_ok := hc_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, base_ok) {
		return
	}
	defer delete(base_logits)
	base_res := slice.clone(f.state.res_hc)
	defer delete(base_res)

	scale_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&scale_adapter)
	hc_lora_test_add_all_pairs(&scale_adapter, 1)
	f.model.weights.lora = &scale_adapter

	// user_scale zero and pair scale zero both reproduce the base exactly.
	scale_adapter.user_scale = 0
	qwen4_state_reset(&f.state)
	zero_logits, zero_ok := hc_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, zero_ok) {
		return
	}
	defer delete(zero_logits)
	hc_lora_test_expect_slice_equal(t, "user_scale zero logits", base_logits, zero_logits)
	hc_lora_test_expect_slice_equal(t, "user_scale zero residual", base_res, f.state.res_hc)

	zero_pair_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&zero_pair_adapter)
	hc_lora_test_add_all_pairs(&zero_pair_adapter, 0)
	f.model.weights.lora = &zero_pair_adapter
	qwen4_state_reset(&f.state)
	pair_zero_logits, pair_zero_ok := hc_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, pair_zero_ok) {
		return
	}
	defer delete(pair_zero_logits)
	hc_lora_test_expect_slice_equal(t, "pair scale zero logits", base_logits, pair_zero_logits)

	// High scale stays finite and keeps token/prefill parity.
	high_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&high_adapter)
	hc_lora_test_add_all_pairs(&high_adapter, 100)
	f.model.weights.lora = &high_adapter
	qwen4_state_reset(&f.state)
	high_logits, high_ok := hc_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, high_ok) {
		return
	}
	defer delete(high_logits)
	hc_lora_test_expect_finite(t, high_logits, "high scale HC LoRA")
	testing.expect(t, !slice.equal(base_logits, high_logits), "high scale must change logits")

	prefill_f: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&prefill_f)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&prefill_f)
	prefill_f.model.weights.lora = &high_adapter
	high_prefill_logits, high_prefill_ok := qwen4_forward_tokens(
		&prefill_f.model.weights, &prefill_f.state, &prefill_f.scratch, nil, tokens[:], 0, true,
	)
	if !testing.expect(t, high_prefill_ok) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "high scale token vs prefill logits", high_logits, high_prefill_logits)
	}
}

@(private = "file")
hc_lora_test_reference_mix :: proc(
	residual: []f32,
	norm_view, down_inject_view, up_view: Tensor_View,
	width, streams, low_rank: int,
	eps: f32,
	adapter: ^LoRA_Adapter,
	down_name, up_name: string,
) -> (
	mixed: []f32,
	inject: []f32,
) {
	hidden := streams*width
	norm := qwen4_f32_tensor(norm_view)
	down_values := slice.reinterpret([]f32, down_inject_view.data)
	up_values := slice.reinterpret([]f32, up_view.data)
	normed := make([]f32, hidden)
	defer delete(normed)
	cpu.qwen4_rms_norm_streams(normed, residual, norm, streams, width, eps)

	projection := make([]f64, low_rank+streams)
	defer delete(projection)
	down_pair, down_found := adapter.pairs[down_name]
	ensure(down_found, "HC reference needs the down adapter pair")
	tmp := make([]f64, down_pair.rank)
	defer delete(tmp)
	for r in 0 ..< down_pair.rank {
		acc: f64 = 0
		for col in 0 ..< hidden {
			acc += f64(down_pair.a[r*hidden+col])*f64(normed[col])
		}
		tmp[r] = acc
	}
	for row in 0 ..< down_pair.rows {
		acc: f64 = 0
		for col in 0 ..< hidden {
			acc += f64(down_values[row*hidden+col])*f64(normed[col])
		}
		delta: f64 = 0
		for r in 0 ..< down_pair.rank {
			delta += f64(down_pair.b[row*down_pair.rank+r])*tmp[r]
		}
		acc += f64(down_pair.scale*adapter.user_scale)*delta
		projection[row] = acc
	}
	for i in 0 ..< low_rank+streams {
		projection[i] /= f64(streams)
	}
	low := make([]f64, low_rank)
	defer delete(low)
	for i in 0 ..< low_rank {
		x := projection[i]
		low[i] = x/(1.0+math.exp(-x))
	}
	gate := make([]f64, hidden)
	defer delete(gate)
	up_pair, up_found := adapter.pairs[up_name]
	ensure(up_found, "HC reference needs the up adapter pair")
	up_tmp := make([]f64, up_pair.rank)
	defer delete(up_tmp)
	for row in 0 ..< hidden {
		acc: f64 = 0
		for col in 0 ..< low_rank {
			acc += f64(up_values[row*low_rank+col])*low[col]
		}
		for r in 0 ..< up_pair.rank {
			t: f64 = 0
			for col in 0 ..< low_rank {
				t += f64(up_pair.a[r*low_rank+col])*low[col]
			}
			up_tmp[r] = t
		}
		delta: f64 = 0
		for r in 0 ..< up_pair.rank {
			delta += f64(up_pair.b[row*up_pair.rank+r])*up_tmp[r]
		}
		acc += f64(up_pair.scale*adapter.user_scale)*delta
		gate[row] = acc
	}
	mixed = make([]f32, width)
	inject = make([]f32, streams)
	for channel in 0 ..< width {
		acc: f64 = 0
		for stream in 0 ..< streams {
			idx := stream*width+channel
			acc += f64(normed[idx])*(1.0/(1.0+math.exp(-gate[idx])))
		}
		mixed[channel] = f32(acc/f64(streams))
	}
	for stream in 0 ..< streams {
		inject[stream] = f32(projection[low_rank+stream])
	}
	return mixed, inject
}
