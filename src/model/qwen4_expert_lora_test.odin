package model

import "core:mem"
import "core:slice"
import "core:strings"
import "core:testing"
import cpu "../cpu"

// Routed-expert LoRA integration tests for the Qwen4 CPU path. They pin the
// llama.cpp `build_lora_mm_id` / vLLM `FusedMoE` contract: only the experts
// selected by the router receive A/B, gate/up deltas precede SwiGLU, the down
// delta precedes the final router-weighted combination, and top-k/gates stay
// untouched.

@(private = "file")
QWEN4_EXPERT_LORA_TEST_NAMES :: [6]string{
	"blk.0.ffn_gate_exps.weight",
	"blk.0.ffn_up_exps.weight",
	"blk.0.ffn_down_exps.weight",
	"blk.1.ffn_gate_exps.weight",
	"blk.1.ffn_up_exps.weight",
	"blk.1.ffn_down_exps.weight",
}

@(private = "file")
qwen4_expert_lora_test_set_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	cols, rows, experts, rank: int,
	active_mask: u64,
	seed: f32,
	scale := f32(1),
) {
	if adapter.expert_pairs == nil {
		adapter.expert_pairs = make(map[string]LoRA_Expert_Pair)
	}
	a_values := make([]f32, experts*rank*cols)
	b_values := make([]f32, experts*rows*rank)
	slices := make([]LoRA_Expert_Slice, experts)
	for expert in 0 ..< experts {
		active := (active_mask & (u64(1) << uint(expert))) != 0
		a_base := expert*rank*cols
		b_base := expert*rows*rank
		for r in 0 ..< rank {
			for c in 0 ..< cols {
				value := f32(((r*13+c*7)%11)-5)*0.125+seed*0.25+f32(expert+1)*0.5
				a_values[a_base+r*cols+c] = value if active else 0
			}
		}
		for row in 0 ..< rows {
			for k in 0 ..< rank {
				value := f32(((row*11+k*5)%9)-4)*0.125-seed*0.125+f32(expert+1)*0.25
				b_values[b_base+row*rank+k] = value if active else 0
			}
		}
		slices[expert] = LoRA_Expert_Slice {
			expert  = expert,
			rank    = rank,
			cols    = cols,
			rows    = rows,
			scale   = scale,
			a_dtype = .F32,
			b_dtype = .F32,
			a       = a_values[a_base:][:rank*cols],
			b       = b_values[b_base:][:rows*rank],
		}
	}
	map_key, _ := strings.clone(name)
	pair_name, _ := strings.clone(name)
	adapter.expert_pairs[map_key] = LoRA_Expert_Pair {
		name           = pair_name,
		experts        = experts,
		rank           = rank,
		cols           = cols,
		rows           = rows,
		scale          = scale,
		a_dtype        = .F32,
		b_dtype        = .F32,
		a_expert_bytes = 0,
		b_expert_bytes = 0,
		a_values       = a_values,
		b_values       = b_values,
		expert_slices  = slices,
	}
}

@(private = "file")
qwen4_expert_lora_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	for key, pair in adapter.expert_pairs {
		delete(key)
		pair_copy := pair
		lora_expert_pair_destroy(&pair_copy, context.allocator)
	}
	delete(adapter.expert_pairs)
	adapter^ = {}
}

@(private = "file")
qwen4_expert_lora_test_set_all_scales :: proc(adapter: ^LoRA_Adapter, scale: f32) {
	for _, &pair in adapter.expert_pairs {
		pair.scale = scale
		for &expert_slice in pair.expert_slices {
			expert_slice.scale = scale
		}
	}
}

// --- Tiny full-model paths -------------------------------------------------

@(private = "file")
Qwen4_Expert_LoRA_Fixture :: struct {
	model:   Tiny_Qwen4,
	state:   Qwen4_State,
	scratch: cpu.Scratch,
}

@(private = "file")
qwen4_expert_lora_test_fixture_init :: proc(
	f: ^Qwen4_Expert_LoRA_Fixture,
	top_k := TINY_TOP_K,
	fixed_routes := false,
) -> bool {
	if !tiny_init(&f.model) {
		return false
	}
	if top_k != TINY_TOP_K {
		f.model.cfg.expert_used_count = top_k
		f.model.weights.cfg.expert_used_count = top_k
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
	for layer in 0 ..< 2 {
		block := &f.model.weights.blocks[layer]
		names := QWEN4_EXPERT_LORA_TEST_NAMES
		block.ffn_gate_exps.info.name = names[layer*3+0]
		block.ffn_up_exps.info.name = names[layer*3+1]
		block.ffn_down_exps.info.name = names[layer*3+2]
		if fixed_routes {
			values, ok := tensor_view_f32(block.ffn_gate_inp)
			if !ok {
				qwen4_expert_lora_test_fixture_destroy(f)
				return false
			}
			mem.zero_slice(values)
		}
	}
	return true
}

@(private = "file")
qwen4_expert_lora_test_fixture_destroy :: proc(f: ^Qwen4_Expert_LoRA_Fixture) {
	cpu.scratch_destroy(&f.scratch)
	qwen4_state_destroy(&f.state)
	tiny_destroy(&f.model)
	f^ = {}
}

@(private = "file")
qwen4_expert_lora_test_add_tiny_adapter :: proc(
	adapter: ^LoRA_Adapter,
	active_mask: u64,
	seed: f32,
) {
	names := QWEN4_EXPERT_LORA_TEST_NAMES
	for layer in 0 ..< 2 {
		qwen4_expert_lora_test_set_pair(
			adapter,
			names[layer*3+0],
			TINY_W, TINY_FF, TINY_EXPERTS, 2, active_mask, seed+0.25,
		)
		qwen4_expert_lora_test_set_pair(
			adapter,
			names[layer*3+1],
			TINY_W, TINY_FF, TINY_EXPERTS, 2, active_mask, seed+0.5,
		)
		qwen4_expert_lora_test_set_pair(
			adapter,
			names[layer*3+2],
			TINY_FF, TINY_W, TINY_EXPERTS, 2, active_mask, seed+0.75,
		)
	}
}

@(private = "file")
qwen4_expert_lora_test_tokenwise :: proc(
	f: ^Qwen4_Expert_LoRA_Fixture,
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
qwen4_expert_lora_test_expect_slice_equal :: proc(t: ^testing.T, what: string, a, b: []$T) {
	if !testing.expectf(t, len(a) == len(b), "%s: length %d vs %d", what, len(a), len(b)) {
		return
	}
	for value, index in a {
		if value != b[index] {
			testing.expectf(t, false, "%s differs at %d: %v vs %v", what, index, value, b[index])
			return
		}
	}
}

@(test)
test_qwen4_expert_lora_cpu_paths_match :: proc(t: ^testing.T) {
	sequential, prefill, batch, window: Qwen4_Expert_LoRA_Fixture
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&sequential)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&sequential)
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&prefill)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&prefill)
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&batch)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&batch)
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&window)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&window)

	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter, 0xf, 1)

	tokens := [8]i32{3, 1, 4, 1, 5, 9, 2, 6}
	prefix := 4

	base_logits, base_ok := qwen4_expert_lora_test_tokenwise(&sequential, tokens[:])
	if !testing.expect(t, base_ok) {
		return
	}
	defer delete(base_logits)
	qwen4_state_reset(&sequential.state)

	sequential.model.weights.lora = &adapter
	prefill.model.weights.lora = &adapter
	batch.model.weights.lora = &adapter
	window.model.weights.lora = &adapter

	sequential_logits, sequential_ok := qwen4_expert_lora_test_tokenwise(&sequential, tokens[:])
	if !testing.expect(t, sequential_ok) {
		return
	}
	defer delete(sequential_logits)
	testing.expect(
		t,
		!slice.equal(base_logits, sequential_logits),
		"routed-expert LoRA must change logits on the token path",
	)

	prefill_logits, prefill_ok := qwen4_forward_tokens(
		&prefill.model.weights, &prefill.state, &prefill.scratch, nil, tokens[:], 0, true,
	)
	if !testing.expect(t, prefill_ok) {
		return
	}
	qwen4_expert_lora_test_expect_slice_equal(
		t, "token vs prefill expert LoRA logits", sequential_logits, prefill_logits,
	)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "token vs prefill expert LoRA state", sequential.state.res_hc, prefill.state.res_hc,
	)

	residency: Residency_Manager
	batch_logits, batch_ok := qwen4_forward_tokens(
		&batch.model.weights, &batch.state, &batch.scratch, nil, tokens[:], 0, true, &residency,
	)
	if !testing.expect(t, batch_ok) {
		return
	}
	qwen4_expert_lora_test_expect_slice_equal(
		t, "batch fallback expert LoRA logits", sequential_logits, batch_logits,
	)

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
	qwen4_expert_lora_test_expect_slice_equal(
		t, "verify-window expert LoRA logits", sequential_logits, window_logits,
	)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "verify-window expert LoRA state", sequential.state.res_hc, window.state.res_hc,
	)
}

@(test)
test_qwen4_expert_lora_selection_scale_zero_and_no_leakage :: proc(t: ^testing.T) {
	tokens := [5]i32{3, 1, 4, 1, 5}

	// top-k = 2 with a zero router picks experts 0 and 1 deterministically for
	// every token, leaving experts 2 and 3 unselected.
	two: Qwen4_Expert_LoRA_Fixture
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&two, 2, true)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&two)

	base_logits, base_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, base_ok) {
		return
	}
	defer delete(base_logits)
	base_routes := slice.clone(two.state.scratch.experts)
	defer delete(base_routes)
	base_weights := slice.clone(two.state.scratch.expert_weights)
	defer delete(base_weights)
	qwen4_state_reset(&two.state)

	adapter_unselected := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter_unselected)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter_unselected, 0xc, 9)
	two.model.weights.lora = &adapter_unselected
	unselected_logits, unselected_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, unselected_ok) {
		return
	}
	defer delete(unselected_logits)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "unselected routed experts must not leak", base_logits, unselected_logits,
	)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "router top-k ids stay unchanged", base_routes, two.state.scratch.experts,
	)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "router weights stay unchanged", base_weights, two.state.scratch.expert_weights,
	)
	qwen4_state_reset(&two.state)

	adapter_zero := LoRA_Adapter{user_scale = 0}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter_zero)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter_zero, 0x3, 3)
	two.model.weights.lora = &adapter_zero
	zero_scale_logits, zero_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, zero_ok) {
		return
	}
	defer delete(zero_scale_logits)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "user scale zero must equal base", base_logits, zero_scale_logits,
	)
	qwen4_state_reset(&two.state)

	qwen4_expert_lora_test_set_all_scales(&adapter_zero, 0)
	adapter_zero.user_scale = 1
	zero_pair_logits, zero_pair_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, zero_pair_ok) {
		return
	}
	defer delete(zero_pair_logits)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "pair scale zero must equal base", base_logits, zero_pair_logits,
	)
	qwen4_state_reset(&two.state)

	adapter_expert0 := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter_expert0)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter_expert0, 0x1, 5)
	two.model.weights.lora = &adapter_expert0
	expert0_logits, expert0_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, expert0_ok) {
		return
	}
	defer delete(expert0_logits)
	testing.expect(t, !slice.equal(base_logits, expert0_logits), "selected expert 0 LoRA must apply")
	qwen4_state_reset(&two.state)

	adapter_expert1 := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter_expert1)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter_expert1, 0x2, 7)
	two.model.weights.lora = &adapter_expert1
	expert1_logits, expert1_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, expert1_ok) {
		return
	}
	defer delete(expert1_logits)
	testing.expect(t, !slice.equal(base_logits, expert1_logits), "selected expert 1 LoRA must apply")
	testing.expect(t, !slice.equal(expert0_logits, expert1_logits), "distinct experts must produce distinct deltas")
	qwen4_state_reset(&two.state)

	adapter_both := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter_both)
	qwen4_expert_lora_test_add_tiny_adapter(&adapter_both, 0x3, 11)
	two.model.weights.lora = &adapter_both
	both_logits, both_ok := qwen4_expert_lora_test_tokenwise(&two, tokens[:])
	if !testing.expect(t, both_ok) {
		return
	}
	defer delete(both_logits)
	testing.expect(t, !slice.equal(both_logits, expert0_logits), "multiple selected experts must combine both deltas")
	testing.expect(t, !slice.equal(both_logits, expert1_logits), "multiple selected experts must combine both deltas")
	testing.expect(t, slice.equal(base_routes, two.state.scratch.experts), "multi-expert LoRA must not change top-k")
	testing.expect(t, slice.equal(base_weights, two.state.scratch.expert_weights), "multi-expert LoRA must not change router gates")
	two.model.weights.lora = nil

	// top-k = 1 with the zero router selects only expert 0.
	one: Qwen4_Expert_LoRA_Fixture
	if !testing.expect(t, qwen4_expert_lora_test_fixture_init(&one, 1, true)) {
		return
	}
	defer qwen4_expert_lora_test_fixture_destroy(&one)
	one_base, one_base_ok := qwen4_expert_lora_test_tokenwise(&one, tokens[:])
	if !testing.expect(t, one_base_ok) {
		return
	}
	defer delete(one_base)
	qwen4_state_reset(&one.state)

	one.model.weights.lora = &adapter_expert1
	one_unselected, one_unselected_ok := qwen4_expert_lora_test_tokenwise(&one, tokens[:])
	if !testing.expect(t, one_unselected_ok) {
		return
	}
	defer delete(one_unselected)
	qwen4_expert_lora_test_expect_slice_equal(
		t, "top-1 unselected expert must not leak", one_base, one_unselected,
	)
	qwen4_state_reset(&one.state)

	one.model.weights.lora = &adapter_expert0
	one_selected, one_selected_ok := qwen4_expert_lora_test_tokenwise(&one, tokens[:])
	if !testing.expect(t, one_selected_ok) {
		return
	}
	defer delete(one_selected)
	testing.expect(t, !slice.equal(one_base, one_selected), "top-1 selected expert 0 LoRA must apply")
}

// --- Quantized base and direct MoE block checks ---------------------------

@(private = "file")
Qwen4_Expert_LoRA_Moe_Block :: struct {
	moe:                       Moe_Cpu_Fixture,
	block:                     Qwen4_Block_Weights,
	router_values:             []f32,
	shared_gate_bias_values:   []f32,
	shared_gate_weight_values: []f32,
	shared_up_weight_values:   []f32,
	shared_down_weight_values: []f32,
}

@(private = "file")
qwen4_expert_lora_test_moe_block_init :: proc(
	fx: ^Qwen4_Expert_LoRA_Moe_Block,
	dim, ff, experts: int,
) -> bool {
	if !moe_cpu_fixture_init(&fx.moe, 1, experts, dim, ff, .Q4_K) {
		return false
	}
	fx.block = fx.moe.blocks[0]
	fx.block.ffn_gate_exps.info.name = "blk.0.ffn_gate_exps.weight"
	fx.block.ffn_up_exps.info.name = "blk.0.ffn_up_exps.weight"
	fx.block.ffn_down_exps.info.name = "blk.0.ffn_down_exps.weight"

	fx.router_values = make([]f32, experts*dim)
	for expert in 0 ..< experts {
		fx.router_values[expert*dim] = f32(experts-expert)*3
	}
	fx.shared_gate_bias_values = make([]f32, dim)
	fx.shared_gate_weight_values = make([]f32, ff*dim)
	fx.shared_up_weight_values = make([]f32, ff*dim)
	fx.shared_down_weight_values = make([]f32, dim*ff)

	fx.block.ffn_gate_inp = Tensor_View {
		data  = mem.slice_to_bytes(fx.router_values),
		dtype = .F32,
		rows  = experts,
		cols  = dim,
	}
	fx.block.ffn_gate_inp_shexp = Tensor_View {
		data  = mem.slice_to_bytes(fx.shared_gate_bias_values),
		dtype = .F32,
		rows  = 1,
		cols  = dim,
	}
	fx.block.ffn_gate_shexp = Tensor_View {
		data  = mem.slice_to_bytes(fx.shared_gate_weight_values),
		dtype = .F32,
		rows  = ff,
		cols  = dim,
	}
	fx.block.ffn_up_shexp = Tensor_View {
		data  = mem.slice_to_bytes(fx.shared_up_weight_values),
		dtype = .F32,
		rows  = ff,
		cols  = dim,
	}
	fx.block.ffn_down_shexp = Tensor_View {
		data  = mem.slice_to_bytes(fx.shared_down_weight_values),
		dtype = .F32,
		rows  = dim,
		cols  = ff,
	}
	return true
}

@(private = "file")
qwen4_expert_lora_test_moe_block_destroy :: proc(fx: ^Qwen4_Expert_LoRA_Moe_Block) {
	delete(fx.router_values)
	delete(fx.shared_gate_bias_values)
	delete(fx.shared_gate_weight_values)
	delete(fx.shared_up_weight_values)
	delete(fx.shared_down_weight_values)
	moe_cpu_fixture_destroy(&fx.moe)
	fx^ = {}
}

@(private = "file")
Qwen4_Expert_LoRA_Moe_State :: struct {
	state:   Qwen4_State,
	scratch: cpu.Scratch,
}

@(private = "file")
qwen4_expert_lora_test_moe_state_init :: proc(
	fx: ^Qwen4_Expert_LoRA_Moe_State,
	dim, ff, experts, top_k: int,
) -> bool {
	fx.state.cfg.expert_count = experts
	fx.state.cfg.expert_used_count = top_k
	fx.state.cfg.expert_ff_len = ff
	fx.state.cfg.shared_ff_len = ff
	fx.state.cfg.trunk_block_count = 1
	fx.state.width = dim
	fx.state.streams = 1
	fx.state.hidden = dim
	fx.state.max_seq = 1
	fx.state.scratch.mixed = make([]f32, dim)
	fx.state.scratch.router_logits = make([]f32, experts)
	fx.state.scratch.router_probs = make([]f32, experts)
	fx.state.scratch.experts = make([]int, top_k)
	fx.state.scratch.expert_weights = make([]f32, top_k)
	fx.state.scratch.expert_outputs = make([]f32, top_k*dim)
	fx.state.scratch.expert_gate = make([]f32, ff)
	fx.state.scratch.expert_up = make([]f32, ff)
	fx.state.scratch.expert_buf = make([]f32, ff)
	fx.state.scratch.expert_down = make([]f32, dim)
	fx.state.scratch.routed = make([]f32, dim)
	fx.state.scratch.shared_gate = make([]f32, ff)
	fx.state.scratch.shared_up = make([]f32, ff)
	fx.state.scratch.shared_buf = make([]f32, ff)
	fx.state.scratch.shared_out = make([]f32, dim)
	fx.state.scratch.layer_out = make([]f32, dim)
	return cpu.scratch_init(&fx.scratch, max(dim, ff), 1) == nil
}

@(private = "file")
qwen4_expert_lora_test_moe_state_destroy :: proc(fx: ^Qwen4_Expert_LoRA_Moe_State) {
	cpu.scratch_destroy(&fx.scratch)
	delete(fx.state.scratch.mixed)
	delete(fx.state.scratch.router_logits)
	delete(fx.state.scratch.router_probs)
	delete(fx.state.scratch.experts)
	delete(fx.state.scratch.expert_weights)
	delete(fx.state.scratch.expert_outputs)
	delete(fx.state.scratch.expert_gate)
	delete(fx.state.scratch.expert_up)
	delete(fx.state.scratch.expert_buf)
	delete(fx.state.scratch.expert_down)
	delete(fx.state.scratch.routed)
	delete(fx.state.scratch.shared_gate)
	delete(fx.state.scratch.shared_up)
	delete(fx.state.scratch.shared_buf)
	delete(fx.state.scratch.shared_out)
	delete(fx.state.scratch.layer_out)
	fx^ = {}
}

@(private = "file")
qwen4_expert_lora_test_dense_delta :: proc(
	dst, src: []f32,
	slice: ^LoRA_Expert_Slice,
	scale: f32,
) {
	for row in 0 ..< slice.rows {
		acc := f32(0)
		for r in 0 ..< slice.rank {
			dot := f32(0)
			for c in 0 ..< slice.cols {
				dot += slice.a[r*slice.cols+c]*src[c]
			}
			acc += slice.b[row*slice.rank+r]*dot
		}
		dst[row] += scale*acc
	}
}

@(private = "file")
qwen4_expert_lora_test_expert_output :: proc(
	block: ^Qwen4_Block_Weights,
	expert: int,
	x: []f32,
	dim, ff: int,
	reference: ^Moe_Cpu_Reference,
	out: []f32,
	adapter: ^LoRA_Adapter,
	router_weight: f32,
) {
	gate_weight := qwen4_expert_weight(block.ffn_gate_exps, expert, ff)
	up_weight := qwen4_expert_weight(block.ffn_up_exps, expert, ff)
	down_weight := qwen4_expert_weight(block.ffn_down_exps, expert, dim)
	cpu.mat_vec(reference.gate, gate_weight, x[:dim], &reference.scratch)
	cpu.mat_vec(reference.up, up_weight, x[:dim], &reference.scratch)
	if adapter != nil {
		if pair, found := adapter.expert_pairs[block.ffn_gate_exps.info.name]; found {
			expert_slice, _ := lora_expert_pair_slice(&pair, expert)
			qwen4_expert_lora_test_dense_delta(
				reference.gate, x, expert_slice, expert_slice.scale*adapter.user_scale,
			)
		}
		if pair, found := adapter.expert_pairs[block.ffn_up_exps.info.name]; found {
			expert_slice, _ := lora_expert_pair_slice(&pair, expert)
			qwen4_expert_lora_test_dense_delta(
				reference.up, x, expert_slice, expert_slice.scale*adapter.user_scale,
			)
		}
	}
	cpu.swiglu(reference.swiglu, reference.gate, reference.up)
	cpu.mat_vec(reference.down, down_weight, reference.swiglu, &reference.scratch)
	if adapter != nil {
		if pair, found := adapter.expert_pairs[block.ffn_down_exps.info.name]; found {
			expert_slice, _ := lora_expert_pair_slice(&pair, expert)
			qwen4_expert_lora_test_dense_delta(
				reference.down, reference.swiglu, expert_slice, expert_slice.scale*adapter.user_scale,
			)
		}
	}
	for value, channel in reference.down {
		out[channel] += router_weight*value
	}
}

@(private = "file")
qwen4_expert_lora_test_moe_error :: proc(got, want: []f32) -> f32 {
	rel_err := f32(0)
	for index in 0 ..< min(len(got), len(want)) {
		difference := abs(got[index]-want[index])
		rel_err = max(rel_err, difference/max(1.0, abs(want[index])))
	}
	return rel_err
}

@(test)
test_qwen4_expert_lora_quantized_base_token_and_buckets :: proc(t: ^testing.T) {
	dim, ff, experts, top_k := 256, 256, 4, 2
	fx: Qwen4_Expert_LoRA_Moe_Block
	if !testing.expect(t, qwen4_expert_lora_test_moe_block_init(&fx, dim, ff, experts)) {
		return
	}
	defer qwen4_expert_lora_test_moe_block_destroy(&fx)

	base_snapshots := make([][]u8, 3)
	defer {
		for snapshot in base_snapshots {
			delete(snapshot)
		}
		delete(base_snapshots)
	}
	base_views := [3]Tensor_View{fx.block.ffn_gate_exps, fx.block.ffn_up_exps, fx.block.ffn_down_exps}
	for view, index in base_views {
		base_snapshots[index] = slice.clone(view.data)
	}

	x := make([]f32, dim)
	defer delete(x)
	x[0] = 1

	moe_state: Qwen4_Expert_LoRA_Moe_State
	if !testing.expect(t, qwen4_expert_lora_test_moe_state_init(&moe_state, dim, ff, experts, top_k)) {
		return
	}
	defer qwen4_expert_lora_test_moe_state_destroy(&moe_state)
	copy(moe_state.state.scratch.mixed, x)

	weights := Qwen4_Weights{}
	if !testing.expect(
		t,
		qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
	) {
		return
	}
	base_out := slice.clone(moe_state.state.scratch.layer_out)
	defer delete(base_out)
	base_experts := slice.clone(moe_state.state.scratch.experts)
	defer delete(base_experts)
	base_weights := slice.clone(moe_state.state.scratch.expert_weights)
	defer delete(base_weights)
	qwen4_expert_lora_test_expect_slice_equal(t, "routed experts select 0 and 1", base_experts, []int{0, 1})

	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&adapter)
	qwen4_expert_lora_test_set_pair(&adapter, "blk.0.ffn_gate_exps.weight", dim, ff, experts, 3, 0x7, 1)
	qwen4_expert_lora_test_set_pair(&adapter, "blk.0.ffn_up_exps.weight", dim, ff, experts, 3, 0x7, 2)
	qwen4_expert_lora_test_set_pair(&adapter, "blk.0.ffn_down_exps.weight", ff, dim, experts, 3, 0x7, 3)
	weights.lora = &adapter

	copy(moe_state.state.scratch.mixed, x)
	if !testing.expect(
		t,
		qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
	) {
		return
	}
	adapted_out := slice.clone(moe_state.state.scratch.layer_out)
	defer delete(adapted_out)
	qwen4_expert_lora_test_expect_slice_equal(t, "routed top-k ids preserved", base_experts, moe_state.state.scratch.experts)
	qwen4_expert_lora_test_expect_slice_equal(t, "routed gates preserved", base_weights, moe_state.state.scratch.expert_weights)

	reference: Moe_Cpu_Reference
	if !testing.expect(t, moe_cpu_reference_init(&reference, dim, ff)) {
		return
	}
	defer moe_cpu_reference_destroy(&reference)
	want := make([]f32, dim)
	defer delete(want)
	for expert, slot in base_experts {
		qwen4_expert_lora_test_expert_output(
			&fx.block, expert, x, dim, ff, &reference, want, &adapter, base_weights[slot],
		)
	}
	rel_err := qwen4_expert_lora_test_moe_error(adapted_out, want)
	testing.expectf(t, rel_err <= 2e-4, "quantized base adapted expert error %v", rel_err)

	// Unselected expert deltas must not leak into the output.
	unselected := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&unselected)
	qwen4_expert_lora_test_set_pair(&unselected, "blk.0.ffn_gate_exps.weight", dim, ff, experts, 3, 0x8, 11)
	qwen4_expert_lora_test_set_pair(&unselected, "blk.0.ffn_up_exps.weight", dim, ff, experts, 3, 0x8, 12)
	qwen4_expert_lora_test_set_pair(&unselected, "blk.0.ffn_down_exps.weight", ff, dim, experts, 3, 0x8, 13)
	weights.lora = &unselected
	copy(moe_state.state.scratch.mixed, x)
	if !testing.expect(
		t,
		qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
	) {
		return
	}
	qwen4_expert_lora_test_expect_slice_equal(
		t, "unselected quantized expert must not leak", base_out, moe_state.state.scratch.layer_out,
	)

	// Scale zero is a no-op for both user_scale and stored pair scale.
	adapter.user_scale = 0
	weights.lora = &adapter
	copy(moe_state.state.scratch.mixed, x)
	if !testing.expect(
		t,
		qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
	) {
		return
	}
	qwen4_expert_lora_test_expect_slice_equal(
		t, "user scale zero quantized base must equal base", base_out, moe_state.state.scratch.layer_out,
	)
	qwen4_expert_lora_test_set_all_scales(&adapter, 0)
	adapter.user_scale = 1
	copy(moe_state.state.scratch.mixed, x)
	if !testing.expect(
		t,
		qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
	) {
		return
	}
	qwen4_expert_lora_test_expect_slice_equal(
		t, "pair scale zero quantized base must equal base", base_out, moe_state.state.scratch.layer_out,
	)
	qwen4_expert_lora_test_set_all_scales(&adapter, 1)

	// Incompatible runtime pair geometry is rejected explicitly.
	bad := LoRA_Adapter{user_scale = 1}
	defer qwen4_expert_lora_test_adapter_destroy(&bad)
	qwen4_expert_lora_test_set_pair(&bad, "blk.0.ffn_gate_exps.weight", dim, ff+1, experts, 2, 0x3, 21)
	weights.lora = &bad
	copy(moe_state.state.scratch.mixed, x)
	testing.expect(
		t,
		!qwen4_moe_layer(&weights, &moe_state.state, &moe_state.scratch, nil, &fx.block, 0, 0, nil),
		"incompatible routed-expert LoRA layout must be rejected",
	)
	weights.lora = nil

	for view, index in base_views {
		testing.expect(
			t,
			slice.equal(view.data, base_snapshots[index]),
			"routed-expert LoRA must leave the quantized base bytes unchanged",
		)
	}

	// The CPU bucket path (prefill and batch/verify) follows the same order on
	// the same quantized base. Routes select experts 0/1/2; expert 3 is absent.
	token_count := 3
	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, token_count, experts, top_k)) {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)
	ids := []i32{0, 1, 1, 2, 2, 0}
	route_weights := []f32{0.7, 0.3, 0.6, 0.4, 0.8, 0.2}
	if !testing.expect(t, qwen4_batch_routes_build(&routes, token_count, ids, route_weights)) {
		return
	}
	if !testing.expect(t, qwen4_batch_routes_split_by_slabs(&routes, nil)) {
		return
	}
	batch_x := make([]f32, token_count*dim)
	defer delete(batch_x)
	moe_cpu_fill_input(batch_x, 0x51CE_0031)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !testing.expect(t, qwen4_moe_cpu_scratch_init(&workspace, dim, ff, top_k, token_count, 2, warm_experts = experts, warm_layers = 1)) {
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)
	base_batch := make([]f32, token_count*dim)
	defer delete(base_batch)
	if !testing.expect(
		t,
		qwen4_moe_cpu_run_buckets(&workspace, &fx.block, 0, &routes, batch_x, base_batch, nil, all_routes_on_cpu = true),
	) {
		return
	}

	adapted_batch := make([]f32, token_count*dim)
	defer delete(adapted_batch)
	if !testing.expect(
		t,
		qwen4_moe_cpu_run_buckets(&workspace, &fx.block, 0, &routes, batch_x, adapted_batch, nil, all_routes_on_cpu = true, lora = &adapter),
	) {
		return
	}
	want_batch := make([]f32, token_count*dim)
	defer delete(want_batch)
	for token in 0 ..< token_count {
		for slot in 0 ..< top_k {
			index := token*top_k+slot
			qwen4_expert_lora_test_expert_output(
				&fx.block, int(ids[index]), batch_x[token*dim:(token+1)*dim], dim, ff,
				&reference, want_batch[token*dim:(token+1)*dim], &adapter, route_weights[index],
			)
		}
	}
	batch_rel_err := qwen4_expert_lora_test_moe_error(adapted_batch, want_batch)
	testing.expectf(t, batch_rel_err <= 2e-4, "quantized base bucket adapted expert error %v", batch_rel_err)

	unselected_batch := make([]f32, token_count*dim)
	defer delete(unselected_batch)
	if !testing.expect(
		t,
		qwen4_moe_cpu_run_buckets(&workspace, &fx.block, 0, &routes, batch_x, unselected_batch, nil, all_routes_on_cpu = true, lora = &unselected),
	) {
		return
	}
	testing.expect(t, !slice.equal(base_batch, adapted_batch), "bucket LoRA must change the output")
	// Expert 3 (mask 0x8) is absent from every route, so the bucket output must
	// stay bit-identical.
	qwen4_expert_lora_test_expect_slice_equal(
		t, "bucket unselected expert must not leak", base_batch, unselected_batch,
	)

	testing.expect(
		t,
		!qwen4_moe_cpu_run_buckets(&workspace, &fx.block, 0, &routes, batch_x, adapted_batch, nil, all_routes_on_cpu = true, lora = &bad),
		"bucket runner must reject incompatible routed-expert LoRA layout",
	)
}
