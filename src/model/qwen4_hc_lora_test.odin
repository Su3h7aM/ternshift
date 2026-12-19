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
hc_lora_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	if adapter.pairs != nil {
		for key, pair in adapter.pairs {
			delete(key)
			delete(pair.a)
			delete(pair.b)
		}
		delete(adapter.pairs)
	}
	if adapter.expert_pairs != nil {
		for key, pair in adapter.expert_pairs {
			delete(key)
			pair_copy := pair
			lora_expert_pair_destroy(&pair_copy, context.allocator)
		}
		delete(adapter.expert_pairs)
	}
	adapter^ = {}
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
test_qwen4_hc_lora_targets_and_shapes_validate :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-qwen4-hc-lora-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)

	base_path, base_ok := hc_lora_test_write_base(t, dir)
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)

	// Fused target: base is [cols=8, rows=4].
	fused_specs := hc_lora_test_pair_specs("blk.0.hc_attn_down_inject.weight", 8, 4, 2, .F32, .F32)
	fused_path, fused_ok := lora_test_write_adapter_specs(t, dir, "qwen4", 4, fused_specs[:])
	if !testing.expect(t, fused_ok) {
		return
	}
	fused, fused_failure := lora_load(fused_path, base, context.temp_allocator)
	if !testing.expectf(t, fused_failure == "", "fused HC target loads: %s", fused_failure) {
		if fused_failure != "" {
			delete(fused_failure, context.temp_allocator)
		}
		return
	}
	testing.expect(t, fused.hc_active)
	fused_pair, fused_found := fused.pairs["blk.0.hc_attn_down_inject.weight"]
	if testing.expect(t, fused_found) {
		testing.expect_value(t, fused_pair.rows, 4)
		testing.expect_value(t, fused_pair.cols, 8)
		testing.expect_value(t, fused_pair.rank, 2)
		testing.expect_value(t, fused_pair.scale, f32(2))
	}
	lora_destroy(fused)

	// Separate down and inject targets resolve to their row slices of the
	// fused base matrix: down rows [0,2), inject rows [2,4).
	split_down_specs := hc_lora_test_pair_specs("blk.0.hc_attn_down.weight", 8, 2, 2, .F32, .F16)
	split_inject_specs := hc_lora_test_pair_specs("blk.0.hc_attn_inject.weight", 8, 2, 2, .F16, .F32)
	split_specs := [4]Lora_Test_Tensor{
		split_down_specs[0], split_down_specs[1],
		split_inject_specs[0], split_inject_specs[1],
	}
	split_path, split_ok := lora_test_write_adapter_specs(t, dir, "qwen4", 4, split_specs[:])
	if !testing.expect(t, split_ok) {
		return
	}
	split, split_failure := lora_load(split_path, base, context.temp_allocator)
	if !testing.expectf(t, split_failure == "", "split HC slices load: %s", split_failure) {
		if split_failure != "" {
			delete(split_failure, context.temp_allocator)
		}
		return
	}
	down_pair, down_found := split.pairs["blk.0.hc_attn_down.weight"]
	inject_pair, inject_found := split.pairs["blk.0.hc_attn_inject.weight"]
	testing.expect(t, down_found && inject_found)
	if down_found {
		testing.expect_value(t, down_pair.rows, 2)
		testing.expect_value(t, down_pair.cols, 8)
	}
	if inject_found {
		testing.expect_value(t, inject_pair.rows, 2)
		testing.expect_value(t, inject_pair.cols, 8)
	}
	lora_destroy(split)

	// Output HC head and up targets resolve to their real base shapes.
	output_specs := hc_lora_test_pair_specs("output_hc_down.weight", 8, 2, 2, .F32, .F32)
	output_path, output_ok := lora_test_write_adapter_specs(t, dir, "qwen4", 4, output_specs[:])
	if !testing.expect(t, output_ok) {
		return
	}
	output_adapter, output_failure := lora_load(output_path, base, context.temp_allocator)
	if !testing.expectf(t, output_failure == "", "output HC target loads: %s", output_failure) {
		if output_failure != "" {
			delete(output_failure, context.temp_allocator)
		}
		return
	}
	output_pair, output_found := output_adapter.pairs["output_hc_down.weight"]
	testing.expect(t, output_found)
	if output_found {
		testing.expect_value(t, output_pair.rows, 2)
		testing.expect_value(t, output_pair.cols, 8)
	}
	lora_destroy(output_adapter)

	// Wrong shapes, split targets that do not match the fused slice, zero rank,
	// invalid alpha and conflicting fused/split layouts are rejected.
	wrong_shape := hc_lora_test_pair_specs("blk.0.hc_ffn_up.weight", 2, 9, 2, .F32, .F32)
	hc_lora_test_expect_failure(t, dir, base, wrong_shape[:], "have shapes")

	wrong_slice := hc_lora_test_pair_specs("blk.0.hc_attn_down.weight", 8, 3, 2, .F32, .F32)
	hc_lora_test_expect_failure(t, dir, base, wrong_slice[:], "have shapes")

	zero_rank_a: [1]Lora_Test_Tensor
	zero_rank_b: [1]Lora_Test_Tensor
	zero_rank_a[0] = Lora_Test_Tensor{
		name = "blk.0.hc_attn_up.weight.lora_a",
		dims = []u64{8, 0},
		kind = .F32,
		payload = make([]u8, 0, context.temp_allocator),
	}
	zero_rank_b[0] = Lora_Test_Tensor{
		name = "blk.0.hc_attn_up.weight.lora_b",
		dims = []u64{0, 8},
		kind = .F32,
		payload = make([]u8, 0, context.temp_allocator),
	}
	zero_rank_specs := [2]Lora_Test_Tensor{zero_rank_a[0], zero_rank_b[0]}
	hc_lora_test_expect_failure(t, dir, base, zero_rank_specs[:], "zero rank")

	bad_alpha_specs := hc_lora_test_pair_specs("blk.0.hc_attn_up.weight", 8, 2, 2, .F32, .F32)
	hc_lora_test_expect_failure_with_alpha(t, dir, base, bad_alpha_specs[:], 0, "alpha")

	bad_dtype: [2]Lora_Test_Tensor
	bad_dtype[0] = Lora_Test_Tensor{
		name = "blk.0.hc_attn_up.weight.lora_a",
		dims = []u64{2, 2},
		kind = .I32,
		payload = make([]u8, 16, context.temp_allocator),
	}
	bad_dtype[1] = Lora_Test_Tensor{
		name = "blk.0.hc_attn_up.weight.lora_b",
		dims = []u64{2, 8},
		kind = .F32,
		payload = make([]u8, 64, context.temp_allocator),
	}
	hc_lora_test_expect_failure(t, dir, base, bad_dtype[:], "unsupported LoRA tensor dtype I32")

	conflict_fused_specs := hc_lora_test_pair_specs("blk.0.hc_attn_down_inject.weight", 8, 4, 2, .F32, .F32)
	conflict_split_specs := hc_lora_test_pair_specs("blk.0.hc_attn_inject.weight", 8, 2, 2, .F32, .F32)
	conflict_specs := [4]Lora_Test_Tensor{
		conflict_fused_specs[0], conflict_fused_specs[1],
		conflict_split_specs[0], conflict_split_specs[1],
	}
	hc_lora_test_expect_failure(t, dir, base, conflict_specs[:], "both fused HC projection")

	// A non-canonical layer name is rejected instead of silently missing the base.
	noncanonical := hc_lora_test_pair_specs("blk.00.hc_attn_up.weight", 8, 2, 2, .F32, .F32)
	hc_lora_test_expect_failure(t, dir, base, noncanonical[:], "not canonical")

	// Meta-shape mismatch in a fused target is rejected with the expected shape.
	bad_fused_specs := hc_lora_test_pair_specs("blk.0.hc_attn_down_inject.weight", 8, 5, 2, .F32, .F32)
	fused_path2, fused_ok2 := lora_test_write_adapter_specs(t, dir, "qwen4", 4, bad_fused_specs[:])
	if fused_ok2 {
		adapter2, failure2 := lora_load(fused_path2, base, context.temp_allocator)
		testing.expect(t, adapter2 == nil)
		testing.expect(t, strings.contains(failure2, "expected base 4x8"), failure2)
		if failure2 != "" {
			delete(failure2, context.temp_allocator)
		}
	}
}

@(test)
test_qwen4_hc_lora_rejects_norms_states_and_convolutions :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-qwen4-hc-reject-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	base_path, base_ok := hc_lora_test_write_base(t, dir)
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)

	cases := []struct {
		name: string,
		want: string,
	}{
		{"blk.0.hc_attn_norm.weight", "norm parameter"},
		{"blk.0.hc_ffn_norm.weight", "norm parameter"},
		{"output_hc_norm.weight", "norm parameter"},
		{"blk.0.ssm_norm.weight", "recurrent state norm parameter"},
		{"blk.0.ssm_a", "recurrent state parameter"},
		{"blk.0.ssm_dt.bias", "recurrent state parameter"},
		{"blk.0.ssm_conv1d.weight", "recurrent depthwise convolution"},
		{"blk.0.ple_conv1d.weight", "PLE depthwise convolution"},
		{"blk.0.hc_attn_state.weight", "hyper-connection state parameter"},
		{"blk.0.hc_attn_conv1d.weight", "hyper-connection convolution"},
	}
	for test_case in cases {
		specs := hc_lora_test_pair_specs(test_case.name, 8, 2, 2, .F32, .F32)
		hc_lora_test_expect_failure(t, dir, base, specs[:], test_case.want)
	}

	// Noncanonical MTP layers are rejected; canonical blk.40 HC targets are
	// validated and applied only by the MTP CPU forward path.
	mtp_specs := hc_lora_test_pair_specs("blk.41.hc_attn_up.weight", 8, 2, 2, .F32, .F32)
	hc_lora_test_expect_failure(t, dir, base, mtp_specs[:], "outside the model")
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
	defer hc_lora_test_adapter_destroy(&adapter)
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
}

@(test)
test_qwen4_hc_lora_fused_and_split_slices_are_equivalent :: proc(t: ^testing.T) {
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
	defer hc_lora_test_adapter_destroy(&fused_adapter)
	split_adapter := LoRA_Adapter{user_scale = 1}
	defer hc_lora_test_adapter_destroy(&split_adapter)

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

@(test)
test_qwen4_hc_lora_preactivation_point_matches_reference :: proc(t: ^testing.T) {
	f: Qwen4_HC_LoRA_Fixture
	if !testing.expect(t, hc_lora_test_fixture_init(&f)) {
		return
	}
	defer hc_lora_test_fixture_destroy(&f)

	adapter := LoRA_Adapter{user_scale = 1.5}
	defer hc_lora_test_adapter_destroy(&adapter)
	hc_lora_test_add_seeded_pair(
		&adapter, "blk.0.hc_attn_down_inject.weight", 2,
		TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, 2, 0.3,
	)
	hc_lora_test_add_seeded_pair(
		&adapter, "blk.0.hc_attn_up.weight", 2,
		TINY_HIDDEN, TINY_LOW_RANK, 2, 0.7,
	)

	for index in 0 ..< len(f.state.res_hc) {
		f.state.res_hc[index] = f32((index%13)-6)*0.07
	}
	block := &f.model.weights.blocks[0]
	qwen4_hc_mix_layer(&f.state, &f.scratch, block, attn = true, lora = &adapter, layer = 0)

	got_mixed := slice.clone(f.state.scratch.mixed[:f.state.width])
	got_inject := slice.clone(f.state.scratch.inject[:f.state.streams])
	defer delete(got_mixed)
	defer delete(got_inject)

	want_mixed, want_inject := hc_lora_test_reference_mix(
		f.state.res_hc, block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up,
		f.state.width, f.state.streams, f.state.cfg.hc_low_rank, f.state.cfg.rms_epsilon,
		&adapter, "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
	)
	defer delete(want_mixed)
	defer delete(want_inject)
	expect_slices_close(t, "HC pre-activation mix", got_mixed, want_mixed, 2e-4)
	expect_slices_close(t, "HC pre-activation inject", got_inject, want_inject, 2e-4)

	// The same delta expressed as split down/inject slices must match.
	split_adapter := LoRA_Adapter{user_scale = 1.5}
	defer hc_lora_test_adapter_destroy(&split_adapter)
	down_pair := adapter.pairs["blk.0.hc_attn_down_inject.weight"]
	down_b := slice.clone(down_pair.b[:TINY_LOW_RANK*down_pair.rank])
	inject_b := slice.clone(down_pair.b[TINY_LOW_RANK*down_pair.rank:])
	defer delete(down_b)
	defer delete(inject_b)
	hc_lora_test_set_pair(&split_adapter, "blk.0.hc_attn_down.weight", down_pair.rank, TINY_LOW_RANK, TINY_HIDDEN, down_pair.scale, down_pair.a, down_b)
	hc_lora_test_set_pair(&split_adapter, "blk.0.hc_attn_inject.weight", down_pair.rank, TINY_STREAMS, TINY_HIDDEN, down_pair.scale, down_pair.a, inject_b)
	up_pair := adapter.pairs["blk.0.hc_attn_up.weight"]
	hc_lora_test_set_pair(&split_adapter, "blk.0.hc_attn_up.weight", up_pair.rank, up_pair.rows, up_pair.cols, up_pair.scale, up_pair.a, up_pair.b)
	f.model.weights.lora = &split_adapter
	qwen4_hc_mix_layer(&f.state, &f.scratch, block, attn = true, lora = &split_adapter, layer = 0)
	expect_slices_close(t, "split HC pre-activation mix", f.state.scratch.mixed[:f.state.width], want_mixed, 2e-4)
	expect_slices_close(t, "split HC pre-activation inject", f.state.scratch.inject[:f.state.streams], want_inject, 2e-4)
}

@(test)
test_qwen4_hc_lora_scale_zero_high_and_quantized_base :: proc(t: ^testing.T) {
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

	adapter := LoRA_Adapter{user_scale = 1}
	defer hc_lora_test_adapter_destroy(&adapter)
	hc_lora_test_add_all_pairs(&adapter, 1)
	f.model.weights.lora = &adapter

	// user_scale zero and pair scale zero both reproduce the base exactly.
	adapter.user_scale = 0
	qwen4_state_reset(&f.state)
	zero_logits, zero_ok := hc_lora_test_tokenwise(&f, tokens[:])
	if !testing.expect(t, zero_ok) {
		return
	}
	defer delete(zero_logits)
	hc_lora_test_expect_slice_equal(t, "user_scale zero logits", base_logits, zero_logits)
	hc_lora_test_expect_slice_equal(t, "user_scale zero residual", base_res, f.state.res_hc)

	zero_pair_adapter := LoRA_Adapter{user_scale = 1}
	defer hc_lora_test_adapter_destroy(&zero_pair_adapter)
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
	defer hc_lora_test_adapter_destroy(&high_adapter)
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
	prefill_logits, prefill_ok := qwen4_forward_tokens(
		&prefill_f.model.weights, &prefill_f.state, &prefill_f.scratch, nil, tokens[:], 0, true,
	)
	if !testing.expect(t, prefill_ok) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "high scale token vs prefill logits", high_logits, prefill_logits)
}

@(test)
test_qwen4_hc_lora_quantized_base_and_no_leakage :: proc(t: ^testing.T) {
	f: Qwen4_HC_Quantized_Fixture
	if !testing.expect(t, hc_lora_test_quantized_fixture_init(&f)) {
		return
	}
	defer hc_lora_test_quantized_fixture_destroy(&f)
	tokens := [4]i32{3, 1, 4, 1}

	base_logits, base_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, base_ok) {
		return
	}
	defer delete(base_logits)
	hc_lora_test_expect_finite(t, base_logits, "quantized base")

	// Copy every HC base tensor's bytes to check immutability across adapted runs.
	hc_views := hc_lora_test_quantized_views(&f)
	base_bytes := make([][]u8, len(hc_views))
	defer {
		for bytes in base_bytes {
			delete(bytes)
		}
		delete(base_bytes)
	}
	for view, index in hc_views {
		base_bytes[index] = slice.clone(view.data)
	}

	adapter := LoRA_Adapter{user_scale = 1}
	defer hc_lora_test_adapter_destroy(&adapter)
	rank := 2
	hidden := f.model.weights.cfg.hc_count * f.model.weights.cfg.embedding_length
	low_rank := f.model.weights.cfg.hc_low_rank
	hc_lora_test_add_seeded_pair(&adapter, "blk.0.hc_attn_down_inject.weight", rank, low_rank+TINY_STREAMS, hidden, 1, 0.2)
	hc_lora_test_add_seeded_pair(&adapter, "blk.0.hc_attn_up.weight", rank, hidden, low_rank, 1, 0.4)
	hc_lora_test_add_seeded_pair(&adapter, "blk.0.hc_ffn_down_inject.weight", rank, low_rank+TINY_STREAMS, hidden, 1, 0.6)
	hc_lora_test_add_seeded_pair(&adapter, "blk.0.hc_ffn_up.weight", rank, hidden, low_rank, 1, 0.8)
	hc_lora_test_add_seeded_pair(&adapter, "output_hc_down.weight", rank, low_rank, hidden, 1, 1.0)
	hc_lora_test_add_seeded_pair(&adapter, "output_hc_up.weight", rank, hidden, low_rank, 1, 1.2)

	// Zero scale matches the unadapted quantized base.
	adapter.user_scale = 0
	f.model.weights.lora = &adapter
	qwen4_state_reset(&f.state)
	zero_logits, zero_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, zero_ok) {
		return
	}
	defer delete(zero_logits)
	hc_lora_test_expect_slice_equal(t, "quantized base scale zero", base_logits, zero_logits)

	// Active adapter adds its delta on top of the decoded quantized base and
	// keeps token/prefill parity.
	adapter.user_scale = 1
	qwen4_state_reset(&f.state)
	adapted_logits, adapted_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, adapted_ok) {
		return
	}
	defer delete(adapted_logits)
	hc_lora_test_expect_finite(t, adapted_logits, "quantized base adapted")
	testing.expect(t, !slice.equal(base_logits, adapted_logits), "HC LoRA must change quantized base logits")

	// Adapter swap and reset do not leak deltas between runs or into the base.
	other := LoRA_Adapter{user_scale = 1}
	defer hc_lora_test_adapter_destroy(&other)
	hc_lora_test_add_seeded_pair(&other, "blk.0.hc_attn_down_inject.weight", rank, low_rank+TINY_STREAMS, hidden, 1, 2.0)
	hc_lora_test_add_seeded_pair(&other, "blk.0.hc_attn_up.weight", rank, hidden, low_rank, 1, 2.2)
	qwen4_state_reset(&f.state)
	f.model.weights.lora = &other
	other_logits, other_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, other_ok) {
		return
	}
	defer delete(other_logits)
	testing.expect(t, !slice.equal(adapted_logits, other_logits), "different adapter must give different logits")

	qwen4_state_reset(&f.state)
	f.model.weights.lora = &adapter
	repeat_logits, repeat_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, repeat_ok) {
		return
	}
	defer delete(repeat_logits)
	hc_lora_test_expect_slice_equal(t, "adapter swap reset", adapted_logits, repeat_logits)

	f.model.weights.lora = nil
	qwen4_state_reset(&f.state)
	again_base, again_ok := hc_lora_test_quantized_tokenwise(&f, tokens[:])
	if !testing.expect(t, again_ok) {
		return
	}
	defer delete(again_base)
	hc_lora_test_expect_slice_equal(t, "base after adapter removal", base_logits, again_base)

	// Router logits and base bytes are unaffected by the HC adapter.
	router_input := make([]f32, TINY_HIDDEN)
	defer delete(router_input)
	for &value, index in router_input {
		value = f32((index%7)-3)*0.03
	}
	// Copy the router result to compare with/without HC adapter.
	base_router_logits := make([]f32, TINY_EXPERTS)
	adapted_router_logits := make([]f32, TINY_EXPERTS)
	defer delete(base_router_logits)
	defer delete(adapted_router_logits)
	f.model.weights.lora = nil
	ok_base := qwen4_router_logits(&f.model.weights, base_router_logits, &f.model.weights.blocks[0], router_input, 1, &f.scratch, nil)
	f.model.weights.lora = &adapter
	ok_adapted := qwen4_router_logits(&f.model.weights, adapted_router_logits, &f.model.weights.blocks[0], router_input, 1, &f.scratch, nil)
	if !testing.expect(t, ok_base && ok_adapted) {
		return
	}
	hc_lora_test_expect_slice_equal(t, "router logits unaffected by HC LoRA", base_router_logits, adapted_router_logits)

	for view, index in hc_views {
		testing.expectf(t, slice.equal(base_bytes[index], view.data), "HC base tensor %d bytes changed", index)
	}
}

@(private = "file")
hc_lora_test_write_base :: proc(t: ^testing.T, dir: string) -> (path: string, ok: bool) {
	// width=4, streams=2, low_rank=2, stream_width=8.
	tensors := []Lora_Test_Tensor{
		hc_lora_test_base_tensor("blk.0.hc_attn_down_inject.weight", 8, 4),
		hc_lora_test_base_tensor("blk.0.hc_attn_up.weight", 2, 8),
		hc_lora_test_base_tensor("blk.0.hc_attn_norm.weight", 8, 1),
		hc_lora_test_base_tensor("blk.0.hc_ffn_down_inject.weight", 8, 4),
		hc_lora_test_base_tensor("blk.0.hc_ffn_up.weight", 2, 8),
		hc_lora_test_base_tensor("blk.0.hc_ffn_norm.weight", 8, 1),
		hc_lora_test_base_tensor("output_hc_down.weight", 8, 2),
		hc_lora_test_base_tensor("output_hc_up.weight", 2, 8),
		hc_lora_test_base_tensor("output_hc_norm.weight", 8, 1),
	}
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(tensors)))
	ltw_u64(&w, 6)
	ltw_kv_string(&w, "general.architecture", "qwen4")
	ltw_kv_u32(&w, "qwen4.block_count", 41)
	ltw_kv_u32(&w, "qwen4.nextn_predict_layers", 1)
	ltw_kv_u32(&w, "qwen4.hyper_connection.count", 2)
	ltw_kv_u32(&w, "qwen4.hyper_connection.low_rank", 2)
	ltw_kv_u32(&w, "qwen4.embedding_length", 4)
	offsets := make([]u64, len(tensors), context.temp_allocator)
	cursor: u64 = 0
	for tensor, index in tensors {
		offsets[index] = cursor
		cursor = (cursor + u64(len(tensor.payload)) + 31) & ~u64(31)
	}
	for tensor, index in tensors {
		ltw_tensor(&w, tensor.name, tensor.dims, tensor.kind, offsets[index])
	}
	ltw_pad(&w, 32)
	written: u64 = 0
	for tensor, index in tensors {
		for written < offsets[index] {
			append(&w.data, 0)
			written += 1
		}
		ltw_bytes(&w, tensor.payload)
		written += u64(len(tensor.payload))
	}
	return lora_test_write_file(t, dir, "qwen4-hc-base.gguf", w.data[:])
}

@(private = "file")
hc_lora_test_base_tensor :: proc(name: string, cols, rows: int) -> Lora_Test_Tensor {
	dims := make([]u64, 2, context.temp_allocator)
	dims[0] = u64(cols)
	dims[1] = u64(rows)
	return Lora_Test_Tensor{
		name = name,
		dims = dims,
		kind = .F32,
		payload = make([]u8, cols*rows*size_of(f32), context.temp_allocator),
	}
}

@(private = "file")
hc_lora_test_pair_specs :: proc(
	target: string,
	cols, rows, rank: int,
	a_kind, b_kind: gguf.GGML_Type,
) -> [2]Lora_Test_Tensor {
	a_dims := make([]u64, 2, context.temp_allocator)
	a_dims[0] = u64(cols)
	a_dims[1] = u64(rank)
	b_dims := make([]u64, 2, context.temp_allocator)
	b_dims[0] = u64(rank)
	b_dims[1] = u64(rows)
	return [2]Lora_Test_Tensor{
		{
			name = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
			dims = a_dims,
			kind = a_kind,
			payload = make([]u8, hc_lora_test_operand_bytes(cols*rank, a_kind), context.temp_allocator),
		},
		{
			name = strings.concatenate({target, ".lora_b"}, context.temp_allocator),
			dims = b_dims,
			kind = b_kind,
			payload = make([]u8, hc_lora_test_operand_bytes(rows*rank, b_kind), context.temp_allocator),
		},
	}
}

@(private = "file")
hc_lora_test_operand_bytes :: proc(elements: int, kind: gguf.GGML_Type) -> int {
	#partial switch kind {
	case .F32:
		return elements*size_of(f32)
	case .F16, .BF16:
		return elements*size_of(u16)
	case .I32:
		return elements*size_of(i32)
	case:
		return elements*size_of(f32)
	}
}

@(private = "file")
hc_lora_test_expect_failure :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", 4, specs)
	if !testing.expect(t, ok) {
		return
	}
	adapter, failure := lora_load(path, base, context.temp_allocator)
	testing.expect(t, adapter == nil)
	testing.expectf(t, strings.contains(failure, want), "failure %q must contain %q", failure, want)
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}

@(private = "file")
hc_lora_test_expect_failure_with_alpha :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	alpha: f32,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", alpha, specs)
	if !testing.expect(t, ok) {
		return
	}
	adapter, failure := lora_load(path, base, context.temp_allocator)
	testing.expect(t, adapter == nil)
	testing.expectf(t, strings.contains(failure, want), "failure %q must contain %q", failure, want)
	if failure != "" {
		delete(failure, context.temp_allocator)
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
	if down_found {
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
	} else {
		for row in 0 ..< low_rank+streams {
			acc: f64 = 0
			for col in 0 ..< hidden {
				acc += f64(down_values[row*hidden+col])*f64(normed[col])
			}
			projection[row] = acc
		}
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
	for row in 0 ..< hidden {
		acc: f64 = 0
		for col in 0 ..< low_rank {
			acc += f64(up_values[row*low_rank+col])*low[col]
		}
		if up_found {
			tmp := make([]f64, up_pair.rank)
			for r in 0 ..< up_pair.rank {
				t: f64 = 0
				for col in 0 ..< low_rank {
					t += f64(up_pair.a[r*low_rank+col])*low[col]
				}
				tmp[r] = t
			}
			delta: f64 = 0
			for r in 0 ..< up_pair.rank {
				delta += f64(up_pair.b[row*up_pair.rank+r])*tmp[r]
			}
			acc += f64(up_pair.scale*adapter.user_scale)*delta
			delete(tmp)
		}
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

@(private = "file")
Qwen4_HC_Quantized_Fixture :: struct {
	model:      Tiny_Qwen4,
	state:      Qwen4_State,
	scratch:    cpu.Scratch,
	q8_blocks:  [dynamic][]quant.Block_Q8_0,
}

@(private = "file")
hc_lora_test_q8_view :: proc(
	f: ^Qwen4_HC_Quantized_Fixture,
	rows, cols: int,
	low, high: f32,
) -> Tensor_View {
	values := make([]f32, rows*cols)
	defer delete(values)
	state: u64 = 0x51A7_2500
	for &value, index in values {
		state = state ~ u64(index)
		value = low+(high-low)*tiny_rand(&state)
	}
	blocks := make([]quant.Block_Q8_0, rows*cols/32)
	quant.quantize_row_q8_0(values, blocks)
	append(&f.q8_blocks, blocks)
	return Tensor_View {
		data = mem.slice_to_bytes(blocks),
		dtype = .Q8_0,
		rows = rows,
		cols = cols,
	}
}

@(private = "file")
hc_lora_test_quantized_fixture_init :: proc(f: ^Qwen4_HC_Quantized_Fixture) -> bool {
	if !tiny_init(&f.model) {
		return false
	}
	// low_rank=32 makes every HC up/down row a whole Q8_0 block (32 values).
	f.model.cfg.hc_low_rank = TINY_HIDDEN
	f.model.weights.cfg.hc_low_rank = TINY_HIDDEN
	for &block in f.model.weights.blocks {
		block.hc_attn_down_inject = hc_lora_test_q8_view(f, TINY_HIDDEN+TINY_STREAMS, TINY_HIDDEN, -0.1, 0.1)
		block.hc_attn_up = hc_lora_test_q8_view(f, TINY_HIDDEN, TINY_HIDDEN, -0.1, 0.1)
		block.hc_ffn_down_inject = hc_lora_test_q8_view(f, TINY_HIDDEN+TINY_STREAMS, TINY_HIDDEN, -0.1, 0.1)
		block.hc_ffn_up = hc_lora_test_q8_view(f, TINY_HIDDEN, TINY_HIDDEN, -0.1, 0.1)
	}
	f.model.weights.output_hc_down = hc_lora_test_q8_view(f, TINY_HIDDEN, TINY_HIDDEN, -0.1, 0.1)
	f.model.weights.output_hc_up = hc_lora_test_q8_view(f, TINY_HIDDEN, TINY_HIDDEN, -0.1, 0.1)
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
hc_lora_test_quantized_fixture_destroy :: proc(f: ^Qwen4_HC_Quantized_Fixture) {
	cpu.scratch_destroy(&f.scratch)
	qwen4_state_destroy(&f.state)
	tiny_destroy(&f.model)
	for blocks in f.q8_blocks {
		delete(blocks)
	}
	delete(f.q8_blocks)
	f^ = {}
}

@(private = "file")
hc_lora_test_quantized_views :: proc(f: ^Qwen4_HC_Quantized_Fixture) -> []Tensor_View {
	views := make([dynamic]Tensor_View, context.temp_allocator)
	for &block in f.model.weights.blocks {
		append(&views, block.hc_attn_down_inject, block.hc_attn_up, block.hc_ffn_down_inject, block.hc_ffn_up)
	}
	append(&views, f.model.weights.output_hc_down, f.model.weights.output_hc_up)
	return views[:]
}

@(private = "file")
hc_lora_test_quantized_tokenwise :: proc(
	f: ^Qwen4_HC_Quantized_Fixture,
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
