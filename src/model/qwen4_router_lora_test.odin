package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"

@(private = "file")
Qwen4_Router_LoRA_Route :: struct {
	ids:     [2]i32,
	weights: [2]f32,
}

@(private = "file")
qwen4_router_lora_test_route_top2 :: proc(logits: []f32) -> Qwen4_Router_LoRA_Route {
	selected: [2]int
	weights: [2]f32
	probabilities := make([]f32, len(logits), context.temp_allocator)
	defer delete(probabilities, context.temp_allocator)
	cpu.qwen4_moe_route(selected[:], weights[:], logits, probabilities)
	return {ids = {i32(selected[0]), i32(selected[1])}, weights = weights}
}

@(private = "file")
qwen4_router_lora_test_set_pair :: proc(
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
}

@(private = "file")
qwen4_router_lora_test_add_seeded_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	seed: f32,
) {
	a := make([]f32, rank*cols)
	b := make([]f32, rows*rank)
	for &value, index in a {
		value = (f32((index%5)-2))*0.11 + seed*0.07
	}
	for &value, index in b {
		value = (f32((index%7)-3))*0.17 - seed*0.05
	}
	qwen4_router_lora_test_set_pair(adapter, name, rank, rows, cols, scale, a, b)
	delete(a)
	delete(b)
}

@(private = "file")
qwen4_router_lora_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	if adapter.pairs != nil {
		for key, pair in adapter.pairs {
			delete(key)
			delete(pair.a)
			delete(pair.b)
		}
		delete(adapter.pairs)
	}
	adapter^ = {}
}

@(test)
test_qwen4_router_lora_changes_logits_before_topk :: proc(t: ^testing.T) {
	gate := [16]f32{
		2, 0, 0, 0,
		1, 0, 0, 0,
		0.5, 0, 0, 0,
		0, 0, 0, 0,
	}
	input := [4]f32{1, 0, 0, 0}
	info: gguf.Tensor
	info.name = "blk.0.ffn_gate_inp.weight"
	block := Qwen4_Block_Weights {
		ffn_gate_inp = Tensor_View {
			info  = &info,
			data  = mem.slice_to_bytes(gate[:]),
			dtype = .F32,
			rows  = 4,
			cols  = 4,
		},
	}
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, 4), mem.Allocator_Error.None) {
		return
	}
	defer cpu.scratch_destroy(&scratch)

	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter)
	qwen4_router_lora_test_set_pair(
		&adapter, info.name, 1, 4, 4, 1,
		[]f32{1, 0, 0, 0},
		[]f32{0, 0, 5, 6},
	)
	weights := Qwen4_Weights{}
	logits: [4]f32
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, &scratch, nil)) {
		return
	}
	base_logits := logits
	base_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, base_logits, [4]f32{2, 1, 0.5, 0})
	testing.expect_value(t, base_route.ids, [2]i32{0, 1})

	weights.lora = &adapter
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, &scratch, nil)) {
		return
	}
	testing.expect_value(t, logits, [4]f32{2, 1, 5.5, 6})
	adapted_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, adapted_route.ids, [2]i32{3, 2})
	testing.expect(t, adapted_route.weights[0] != base_route.weights[0], "top-k weights must follow the adapted logits")
}

@(test)
test_qwen4_router_lora_quantized_stored_base :: proc(t: ^testing.T) {
	cols :: 32
	rows :: 3
	gate_values: [rows*cols]f32
	gate_values[0] = 1
	gate_values[cols] = 2
	gate_values[2*cols] = 0.5
	blocks: [rows]quant.Block_Q8_0
	quant.quantize_row_q8_0(gate_values[:], blocks[:])
	input: [cols]f32
	input[0] = 1
	info: gguf.Tensor
	info.name = "blk.1.ffn_gate_inp.weight"
	block := Qwen4_Block_Weights {
		ffn_gate_inp = Tensor_View {
			info  = &info,
			data  = mem.slice_to_bytes(blocks[:]),
			dtype = .Q8_0,
			rows  = rows,
			cols  = cols,
		},
	}
	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter)
	a := make([]f32, cols)
	a[0] = 1
	defer delete(a)
	qwen4_router_lora_test_set_pair(
		&adapter, info.name, 1, rows, cols, 1, a, []f32{0, 0, 10},
	)
	weights := Qwen4_Weights{}
	logits: [rows]f32
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, nil, nil)) {
		return
	}
	base_logits := logits
	base_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, base_route.ids[0], i32(1))

	weights.lora = &adapter
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, nil, nil)) {
		return
	}
	adapted_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, adapted_route.ids[0], i32(2))
	testing.expectf(
		t,
		math.abs(logits[2]-base_logits[2]-10) < 1e-4,
		"quantized router delta %g, want 10",
		logits[2]-base_logits[2],
	)
}

@(test)
test_qwen4_router_lora_scale_zero_equals_base :: proc(t: ^testing.T) {
	gate := [16]f32{
		2, 0, 0, 0,
		1, 0, 0, 0,
		0.5, 0, 0, 0,
		0, 0, 0, 0,
	}
	input := [4]f32{1, 0, 0, 0}
	info: gguf.Tensor
	info.name = "blk.0.ffn_gate_inp.weight"
	block := Qwen4_Block_Weights {
		ffn_gate_inp = Tensor_View {
			info  = &info,
			data  = mem.slice_to_bytes(gate[:]),
			dtype = .F32,
			rows  = 4,
			cols  = 4,
		},
	}
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, 4), mem.Allocator_Error.None) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter)
	qwen4_router_lora_test_set_pair(
		&adapter, info.name, 1, 4, 4, 1,
		[]f32{1, 0, 0, 0},
		[]f32{0, 0, 5, 6},
	)
	weights := Qwen4_Weights{}
	logits: [4]f32
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, &scratch, nil)) {
		return
	}
	base_logits := logits
	base_route := qwen4_router_lora_test_route_top2(logits[:])

	logits = {999, 999, 999, 999}
	adapter.user_scale = 0
	weights.lora = &adapter
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, &scratch, nil)) {
		return
	}
	testing.expect_value(t, logits, base_logits)
	zero_user_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, zero_user_route, base_route)

	pair := adapter.pairs[info.name]
	pair.scale = 0
	adapter.pairs[info.name] = pair
	adapter.user_scale = 1
	logits = {999, 999, 999, 999}
	if !testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, &scratch, nil)) {
		return
	}
	testing.expect_value(t, logits, base_logits)
	zero_pair_route := qwen4_router_lora_test_route_top2(logits[:])
	testing.expect_value(t, zero_pair_route, base_route)
}

@(private = "file")
Qwen4_Router_LoRA_Fixture :: struct {
	model:   Tiny_Qwen4,
	state:   Qwen4_State,
	scratch: cpu.Scratch,
	infos:   [2]gguf.Tensor,
}

@(private = "file")
qwen4_router_lora_test_fixture_init :: proc(f: ^Qwen4_Router_LoRA_Fixture) -> bool {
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
	for layer in 0 ..< 2 {
		f.infos[layer].name = fmt.tprintf("blk.%d.ffn_gate_inp.weight", layer)
		f.model.weights.blocks[layer].ffn_gate_inp.info = &f.infos[layer]
	}
	return true
}

@(private = "file")
qwen4_router_lora_test_fixture_destroy :: proc(f: ^Qwen4_Router_LoRA_Fixture) {
	cpu.scratch_destroy(&f.scratch)
	qwen4_state_destroy(&f.state)
	tiny_destroy(&f.model)
	f^ = {}
}

@(private = "file")
qwen4_router_lora_test_tokenwise :: proc(
	f: ^Qwen4_Router_LoRA_Fixture,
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

@(test)
test_qwen4_router_lora_cpu_paths_same_semantics :: proc(t: ^testing.T) {
	sequential, prefill, batch, window: Qwen4_Router_LoRA_Fixture
	if !testing.expect(t, qwen4_router_lora_test_fixture_init(&sequential)) {
		return
	}
	defer qwen4_router_lora_test_fixture_destroy(&sequential)
	if !testing.expect(t, qwen4_router_lora_test_fixture_init(&prefill)) {
		return
	}
	defer qwen4_router_lora_test_fixture_destroy(&prefill)
	if !testing.expect(t, qwen4_router_lora_test_fixture_init(&batch)) {
		return
	}
	defer qwen4_router_lora_test_fixture_destroy(&batch)
	if !testing.expect(t, qwen4_router_lora_test_fixture_init(&window)) {
		return
	}
	defer qwen4_router_lora_test_fixture_destroy(&window)

	adapter := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter)
	qwen4_router_lora_test_add_seeded_pair(&adapter, "blk.0.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 1)
	qwen4_router_lora_test_add_seeded_pair(&adapter, "blk.1.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 2)
	sequential.model.weights.lora = &adapter
	prefill.model.weights.lora = &adapter
	batch.model.weights.lora = &adapter
	window.model.weights.lora = &adapter

	tokens := [8]i32{3, 1, 4, 1, 5, 9, 2, 6}
	prefix := 4

	sequential_logits, sequential_ok := qwen4_router_lora_test_tokenwise(&sequential, tokens[:])
	if !testing.expect(t, sequential_ok) {
		return
	}
	defer delete(sequential_logits)

	prefill_logits, prefill_ok := qwen4_forward_tokens(
		&prefill.model.weights, &prefill.state, &prefill.scratch, nil, tokens[:], 0, true,
	)
	if !testing.expect(t, prefill_ok) {
		return
	}
	testing.expect(t, slice.equal(sequential_logits, prefill_logits), "token and prefill router LoRA logits must match")
	testing.expect(t, slice.equal(sequential.state.res_hc, prefill.state.res_hc), "token and prefill router LoRA state must match")

	// A non-nil residency manager forces the token-by-token batch fallback.
	residency: Residency_Manager
	batch_logits, batch_ok := qwen4_forward_tokens(
		&batch.model.weights, &batch.state, &batch.scratch, nil, tokens[:], 0, true, &residency,
	)
	if !testing.expect(t, batch_ok) {
		return
	}
	testing.expect(t, slice.equal(sequential_logits, batch_logits), "batch fallback router LoRA logits must match")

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
	testing.expect(t, slice.equal(sequential_logits, window_logits), "verify-window router LoRA logits must match")
	testing.expect(t, slice.equal(sequential.state.res_hc, window.state.res_hc), "verify-window router LoRA state must match")
}

@(test)
test_qwen4_router_lora_no_cross_request_leak :: proc(t: ^testing.T) {
	f: Qwen4_Router_LoRA_Fixture
	if !testing.expect(t, qwen4_router_lora_test_fixture_init(&f)) {
		return
	}
	defer qwen4_router_lora_test_fixture_destroy(&f)
	adapter_a := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter_a)
	adapter_b := LoRA_Adapter{user_scale = 1}
	defer qwen4_router_lora_test_adapter_destroy(&adapter_b)
	qwen4_router_lora_test_add_seeded_pair(&adapter_a, "blk.0.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 1)
	qwen4_router_lora_test_add_seeded_pair(&adapter_a, "blk.1.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 2)
	qwen4_router_lora_test_add_seeded_pair(&adapter_b, "blk.0.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 5)
	qwen4_router_lora_test_add_seeded_pair(&adapter_b, "blk.1.ffn_gate_inp.weight", 2, TINY_EXPERTS, TINY_W, 1, 6)

	router_size := len(f.model.weights.blocks[0].ffn_gate_inp.data)
	router_before := make([]u8, router_size)
	copy(router_before, f.model.weights.blocks[0].ffn_gate_inp.data)
	defer delete(router_before)

	tokens := [5]i32{3, 1, 4, 1, 5}
	base_logits, base_ok := qwen4_router_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, base_ok) {
		return
	}
	defer delete(base_logits)

	qwen4_state_reset(&f.state)
	f.model.weights.lora = &adapter_a
	a_logits, a_ok := qwen4_router_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, a_ok) {
		return
	}
	defer delete(a_logits)
	testing.expect(t, !slice.equal(base_logits, a_logits), "router LoRA A must change request logits")

	qwen4_state_reset(&f.state)
	f.model.weights.lora = &adapter_b
	b_logits, b_ok := qwen4_router_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, b_ok) {
		return
	}
	defer delete(b_logits)
	testing.expect(t, !slice.equal(base_logits, b_logits), "router LoRA B must change request logits")
	testing.expect(t, !slice.equal(a_logits, b_logits), "adapter A must not leak into adapter B")

	qwen4_state_reset(&f.state)
	f.model.weights.lora = &adapter_a
	a_again, a_again_ok := qwen4_router_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, a_again_ok) {
		return
	}
	defer delete(a_again)
	testing.expect(t, slice.equal(a_logits, a_again), "adapter A must be identical after adapter B")

	qwen4_state_reset(&f.state)
	f.model.weights.lora = nil
	base_again, base_again_ok := qwen4_router_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, base_again_ok) {
		return
	}
	defer delete(base_again)
	testing.expect(t, slice.equal(base_logits, base_again), "base request must be identical after adapter requests")
	testing.expect(t, slice.equal(router_before, f.model.weights.blocks[0].ffn_gate_inp.data), "router LoRA must not mutate base weights")
}

@(private = "file")
qwen4_router_lora_test_f32_payload :: proc(values: []f32) -> []u8 {
	out := make([]f32, len(values), context.temp_allocator)
	copy(out, values)
	return mem.slice_to_bytes(out)
}

@(private = "file")
qwen4_router_lora_test_expect_load_failure :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	alpha: f32,
	specs: []Lora_Test_Tensor,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", alpha, specs)
	if !ok {
		return
	}
	adapter, failure := lora_load(path, base, context.temp_allocator)
	testing.expectf(t, adapter == nil, "adapter must be rejected (failure %q)", failure)
	testing.expectf(t, strings.contains(failure, want), "failure %q must contain %q", failure, want)
	if adapter != nil {
		lora_destroy(adapter)
	}
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}

@(test)
test_lora_load_qwen4_router_validates_layout_and_metadata :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-qwen4-router-lora-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	base_path, base_ok := lora_test_write_qwen4_base(t, dir, "blk.0.ffn_gate_inp.weight")
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open Qwen4 base: %v", open_err) {
		return
	}
	defer gguf.close(base)

	target := "blk.0.ffn_gate_inp.weight"
	a_name := strings.concatenate({target, ".lora_a"}, context.temp_allocator)
	b_name := strings.concatenate({target, ".lora_b"}, context.temp_allocator)
	a_values := []f32{1, 0, 1, 0, 0, 1, 0, 1}
	b_values := []f32{1, 2, 3, 4, 5, 6}
	a := Lora_Test_Tensor{
		name    = a_name,
		dims    = []u64{4, 2},
		kind    = .F32,
		payload = qwen4_router_lora_test_f32_payload(a_values),
	}
	b := Lora_Test_Tensor{
		name    = b_name,
		dims    = []u64{2, 3},
		kind    = .F32,
		payload = qwen4_router_lora_test_f32_payload(b_values),
	}

	valid_path, valid_ok := lora_test_write_adapter_specs(t, dir, "qwen4", 4, []Lora_Test_Tensor{a, b})
	if !valid_ok {
		return
	}
	valid, valid_failure := lora_load(valid_path, base, context.temp_allocator)
	if !testing.expectf(t, valid != nil && valid_failure == "", "valid router adapter must load: %s", valid_failure) {
		if valid_failure != "" {
			delete(valid_failure, context.temp_allocator)
		}
		return
	}
	pair, found := valid.pairs[target]
	testing.expect(t, found, "router pair must be present")
	testing.expect_value(t, pair.rank, 2)
	testing.expect_value(t, pair.rows, 3)
	testing.expect_value(t, pair.cols, 4)
	testing.expect_value(t, pair.scale, f32(2))
	testing.expect(t, slice.equal(pair.a, a_values))
	testing.expect(t, slice.equal(pair.b, b_values))
	lora_destroy(valid)

	transposed_a := a
	transposed_a.dims = []u64{2, 4}
	transposed_b := b
	transposed_b.dims = []u64{3, 2}
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{transposed_a, transposed_b}, "transposed A/B layout",
	)

	swapped_a := a
	swapped_a.dims = []u64{2, 3}
	swapped_a.payload = qwen4_router_lora_test_f32_payload(b_values)
	swapped_b := b
	swapped_b.dims = []u64{4, 2}
	swapped_b.payload = qwen4_router_lora_test_f32_payload(a_values)
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{swapped_a, swapped_b}, "swaps the A/B operands",
	)

	rank_three_a := a
	rank_three_a.dims = []u64{4, 2, 1}
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{rank_three_a, b}, "rank-2",
	)

	rank_mismatch_b := b
	rank_mismatch_b.dims = []u64{3, 3}
	rank_mismatch_b.payload = qwen4_router_lora_test_f32_payload([]f32{1, 2, 3, 4, 5, 6, 7, 8, 9})
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{a, rank_mismatch_b}, "incompatible layout",
	)

	wrong_cols_a := a
	wrong_cols_a.dims = []u64{3, 2}
	wrong_cols_a.payload = qwen4_router_lora_test_f32_payload([]f32{1, 2, 3, 4, 5, 6})
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{wrong_cols_a, b}, "incompatible layout",
	)

	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{a}, "missing one component",
	)
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 0, []Lora_Test_Tensor{a, b}, "alpha",
	)
	i32_a := Lora_Test_Tensor{
		name    = a_name,
		dims    = []u64{4, 2},
		kind    = .I32,
		payload = make([]u8, 32, context.temp_allocator),
	}
	qwen4_router_lora_test_expect_load_failure(
		t, dir, base, 4, []Lora_Test_Tensor{i32_a, b}, "unsupported LoRA tensor dtype I32",
	)
}
