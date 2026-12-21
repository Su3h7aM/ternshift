package model

import "core:os"
import "core:slice"
import "core:testing"
import "../gguf"

@(private = "file")
lora_expert_test_open_base :: proc(t: ^testing.T, dir, name: string, count: u32) -> ^gguf.File {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, 1)
	ltw_u64(&w, 6)
	ltw_kv_string(&w, "general.architecture", "qwen4")
	ltw_kv_u32(&w, "qwen4.block_count", 41)
	ltw_kv_u32(&w, "qwen4.nextn_predict_layers", 1)
	ltw_kv_u32(&w, "qwen4.embedding_length", 32)
	ltw_kv_u32(&w, "qwen4.expert_feed_forward_length", 64)
	ltw_kv_u32(&w, "qwen4.expert_count", count)
	ltw_tensor(&w, "blk.0.ffn_gate_exps.weight", []u64{32, 64, 3}, .Q8_0, 0)
	ltw_pad(&w, 32)
	ltw_bytes(&w, make([]u8, 34*64*3, context.temp_allocator))
	path, ok := lora_test_write_file(t, dir, name, w.data[:])
	if !ok {
		return nil
	}
	base, open_err := gguf.open(path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base %s: %v", name, open_err) {
		return nil
	}
	return base
}


@(test)
test_lora_qwen4_expert_slices_and_layout :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-experts-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)

	base := lora_expert_test_open_base(t, dir, "base.gguf", 3)
	if base == nil {
		return
	}
	defer gguf.close(base)
	target :: "blk.0.ffn_gate_exps.weight"
	gate_a: [192]f32
	gate_b: [384]f32
	for expert in 0 ..< 3 {
		gate_a[expert*64] = f32(expert+1)
		gate_b[expert*128+127] = -f32(expert+1)
	}
	good_a := Lora_Test_Tensor{target + ".lora_a", []u64{32, 2, 3}, .F16, lora_test_f16_payload(gate_a[:])}
	good_b := Lora_Test_Tensor{target + ".lora_b", []u64{2, 64, 3}, .F16, lora_test_f16_payload(gate_b[:])}
	specs := []Lora_Test_Tensor{good_a, good_b}
	path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", 6, specs)
	if !ok {
		return
	}
	adapter, failure := lora_load(path, base, context.temp_allocator)
	if !testing.expectf(t, failure == "", "load expert adapter: %s", failure) {
		return
	}
	pair, found := adapter.expert_pairs[target]
	if testing.expect(t, found) {
		testing.expect_value(t, pair.experts, 3)
		for expert in 0 ..< 3 {
			weights, exists := lora_expert_pair_slice(&pair, expert)
			if testing.expect(t, exists) {
				testing.expect_value(t, weights.scale, f32(3))
				testing.expect(t, slice.equal(weights.a, gate_a[expert*64:][:64]))
				testing.expect(t, slice.equal(weights.b, gate_b[expert*128:][:128]))
			}
		}
	}
	lora_destroy(adapter)

	meta_base := lora_expert_test_open_base(t, dir, "count.gguf", 4)
	if meta_base != nil {
		defer gguf.close(meta_base)
		lora_test_expect_load_failure(t, dir, "qwen4", 6, meta_base, specs, "expert count")
	}
	bad_a, bad_b := good_a, good_b
	bad_a.dims, bad_b.dims = []u64{32, 2, 4}, []u64{2, 64, 4}
	bad_a.payload = make([]u8, 32*2*4*2, context.temp_allocator)
	bad_b.payload = make([]u8, 2*64*4*2, context.temp_allocator)
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, []Lora_Test_Tensor{bad_a, bad_b}, "expert count")
	bad_a, bad_b = good_a, good_b
	bad_b.dims = []u64{4, 32, 3}
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, []Lora_Test_Tensor{good_a, bad_b}, "shape/layout")
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, specs[:1], "missing one component")
	bad_a.dims, bad_b.dims = []u64{32, 6}, []u64{6, 64}
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, []Lora_Test_Tensor{bad_a, bad_b}, "unsupported layout")
	bad_a.dims, bad_b.dims = []u64{3, 32, 2}, []u64{3, 64, 2}
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, []Lora_Test_Tensor{bad_a, bad_b}, "unknown expert-major layout")
	bad_a, bad_b = good_a, good_b
	bad_a.name = "blk.0.ffn_gate_up_exps.weight.lora_a"
	bad_b.name = "blk.0.ffn_gate_up_exps.weight.lora_b"
	lora_test_expect_load_failure(t, dir, "qwen4", 6, base, []Lora_Test_Tensor{bad_a, bad_b}, "canonical ffn_gate_exps")
}
