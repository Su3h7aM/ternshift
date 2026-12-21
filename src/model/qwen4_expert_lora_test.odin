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
	defer lora_test_adapter_destroy(&adapter)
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
	defer lora_test_adapter_destroy(&unselected)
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

	testing.expect(t, !slice.equal(base_out, adapted_out), "selected experts must change the output")

	// Incompatible runtime pair geometry is rejected explicitly.
	bad := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&bad)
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
