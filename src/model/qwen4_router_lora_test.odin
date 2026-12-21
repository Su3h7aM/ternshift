package model

import "core:mem"
import "core:os"
import "core:strings"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"

@(test)
test_qwen4_router_lora_gguf_topk :: proc(t: ^testing.T) {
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
		payload = lora_test_f32_payload(a_values),
	}
	b := Lora_Test_Tensor{
		name    = b_name,
		dims    = []u64{2, 3},
		kind    = .F32,
		payload = lora_test_f32_payload(b_values),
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
	info, found := gguf.find_tensor(base, target)
	if !testing.expect(t, found) {
		lora_destroy(valid)
		return
	}
	data, mapped := gguf.tensor_bytes(base, info)
	if !testing.expect(t, mapped) {
		lora_destroy(valid)
		return
	}
	block := Qwen4_Block_Weights{
		ffn_gate_inp = {info = info, data = data, dtype = .F32, rows = 3, cols = 4},
	}
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, 4), mem.Allocator_Error.None) {
		lora_destroy(valid)
		return
	}
	defer cpu.scratch_destroy(&scratch)
	weights := Qwen4_Weights{lora = valid}
	input := []f32{1, 1, 0, 0}
	logits, probabilities: [3]f32
	selected: [2]int
	gates: [2]f32
	base_gate: f32
	for index in 0 ..< 2 {
		valid.user_scale = f32(index)
		if testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input, 1, &scratch, nil)) {
			cpu.qwen4_moe_route(selected[:], gates[:], logits[:], probabilities[:])
			if index == 0 {
				testing.expect_value(t, logits, [3]f32{1, 2, 0})
				testing.expect_value(t, selected, [2]int{1, 0})
				base_gate = gates[0]
			} else {
				testing.expect_value(t, logits, [3]f32{7, 16, 22})
				testing.expect_value(t, selected, [2]int{2, 1})
				testing.expect(t, gates[0] > base_gate)
			}
		}
	}
	lora_destroy(valid)

	transposed_a := a
	transposed_a.dims = []u64{2, 4}
	transposed_b := b
	transposed_b.dims = []u64{3, 2}
	lora_test_expect_load_failure(
		t, dir, "qwen4", 4, base, []Lora_Test_Tensor{transposed_a, transposed_b}, "transposed A/B layout",
	)

	swapped_a := a
	swapped_a.dims = []u64{2, 3}
	swapped_a.payload = lora_test_f32_payload(b_values)
	swapped_b := b
	swapped_b.dims = []u64{4, 2}
	swapped_b.payload = lora_test_f32_payload(a_values)
	lora_test_expect_load_failure(
		t, dir, "qwen4", 4, base, []Lora_Test_Tensor{swapped_a, swapped_b}, "swaps the A/B operands",
	)

	rank_three_a := a
	rank_three_a.dims = []u64{4, 2, 1}
	lora_test_expect_load_failure(
		t, dir, "qwen4", 4, base, []Lora_Test_Tensor{rank_three_a, b}, "rank-2",
	)

}
