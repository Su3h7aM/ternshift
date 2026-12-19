package model

import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import "../gguf"
import "../tensor"

@(private = "file")
Lora_Expert_Test_Base_Spec :: struct {
	name:    string,
	dims:    []u64,
	kind:    gguf.GGML_Type,
	payload: []u8,
}

@(private = "file")
Lora_Expert_Test_Base_Snapshot :: struct {
	bytes: []u8,
	kind:  gguf.GGML_Type,
}

@(private = "file")
lora_expert_test_write_base :: proc(
	t: ^testing.T,
	dir, name: string,
	embedding_length, expert_ff_len, expert_count, metadata_expert_count: int,
	specs: []Lora_Expert_Test_Base_Spec,
) -> string {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(specs)))
	kv_count := 5
	if metadata_expert_count > 0 {
		kv_count += 1
	}
	ltw_u64(&w, u64(kv_count))
	ltw_kv_string(&w, "general.architecture", "qwen4")
	ltw_kv_u32(&w, "qwen4.block_count", 41)
	ltw_kv_u32(&w, "qwen4.nextn_predict_layers", 1)
	ltw_kv_u32(&w, "qwen4.embedding_length", u32(embedding_length))
	ltw_kv_u32(&w, "qwen4.expert_feed_forward_length", u32(expert_ff_len))
	if metadata_expert_count > 0 {
		ltw_kv_u32(&w, "qwen4.expert_count", u32(metadata_expert_count))
	}
	offsets := make([]u64, len(specs), context.temp_allocator)
	cursor: u64
	for spec, index in specs {
		offsets[index] = cursor
		cursor = (cursor + u64(len(spec.payload)) + 31) & ~u64(31)
		ltw_tensor(&w, spec.name, spec.dims, spec.kind, offsets[index])
	}
	ltw_pad(&w, 32)
	written: u64
	for spec, index in specs {
		for written < offsets[index] {
			append(&w.data, 0)
			written += 1
		}
		ltw_bytes(&w, spec.payload)
		written += u64(len(spec.payload))
	}
	path, ok := lora_test_write_file(t, dir, name, w.data[:])
	if !ok {
		return ""
	}
	return path
}

@(private = "file")
lora_expert_test_open_base :: proc(
	t: ^testing.T,
	dir, name: string,
	embedding_length, expert_ff_len, expert_count, metadata_expert_count: int,
	specs: []Lora_Expert_Test_Base_Spec,
) -> ^gguf.File {
	path := lora_expert_test_write_base(
		t, dir, name, embedding_length, expert_ff_len, expert_count, metadata_expert_count, specs,
	)
	if path == "" {
		return nil
	}
	base, open_err := gguf.open(path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base %s: %v", name, open_err) {
		return nil
	}
	return base
}

@(private = "file")
lora_expert_test_q8_payload :: proc(cols, rows, experts: int, salt: u8) -> []u8 {
	ensure(cols % 32 == 0, "Q8_0 test rows must contain whole blocks")
	row_bytes := (cols / 32) * 34
	payload := make([]u8, row_bytes * rows * experts, context.temp_allocator)
	for &byte, index in payload {
		byte = u8((int(salt) + index * 29) & 0xff)
	}
	return payload
}

@(private = "file")
lora_expert_test_base_spec :: proc(name: string, cols, rows, experts: int, salt: u8) -> Lora_Expert_Test_Base_Spec {
	dims := make([]u64, 3, context.temp_allocator)
	dims[0] = u64(cols)
	dims[1] = u64(rows)
	dims[2] = u64(experts)
	return {
		name    = name,
		dims    = dims,
		kind    = .Q8_0,
		payload = lora_expert_test_q8_payload(cols, rows, experts, salt),
	}
}

@(private = "file")
lora_expert_test_f16_sequence :: proc(count, salt: int) -> []u8 {
	values := make([]f32, count, context.temp_allocator)
	for &value, index in values {
		value = f32(((index + salt) % 31) - 15) * 0.25
	}
	return lora_test_f16_payload(values)
}

@(private = "file")
lora_expert_test_tensor :: proc(
	target, component: string,
	dims: []u64,
	payload: []u8,
) -> Lora_Test_Tensor {
	dims_copy := make([]u64, len(dims), context.temp_allocator)
	copy(dims_copy, dims)
	return {
		name    = strings.concatenate({target, component}, context.temp_allocator),
		dims    = dims_copy,
		kind    = .F16,
		payload = payload,
	}
}

@(private = "file")
lora_expert_test_expect_failure :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", 6, specs)
	if !testing.expect(t, ok, "routed-expert adapter fixture must be written") {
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

@(private = "file")
lora_expert_test_check_pair :: proc(
	t: ^testing.T,
	adapter: ^LoRA_Adapter,
	name: string,
	rank, cols, rows, experts: int,
	alpha: f32,
	a_payload, b_payload: []u8,
	a_salt, b_salt: int,
) {
	pair, found := adapter.expert_pairs[name]
	if !testing.expectf(t, found, "expert pair %s must exist", name) {
		return
	}
	testing.expect_value(t, pair.experts, experts)
	testing.expect_value(t, pair.rank, rank)
	testing.expect_value(t, pair.cols, cols)
	testing.expect_value(t, pair.rows, rows)
	testing.expect_value(t, pair.scale, alpha / f32(rank))
	testing.expect_value(t, pair.a_dtype, tensor.DType.F16)
	testing.expect_value(t, pair.b_dtype, tensor.DType.F16)
	testing.expect_value(t, len(pair.expert_slices), experts)
	testing.expect_value(t, pair.a_expert_bytes, rank * tensor.dtype_byte_size(.F16, cols))
	testing.expect_value(t, pair.b_expert_bytes, rows * tensor.dtype_byte_size(.F16, rank))
	testing.expect_value(t, len(pair.a_raw), len(a_payload))
	testing.expect_value(t, len(pair.b_raw), len(b_payload))
	testing.expect(t, slice.equal(pair.a_raw, a_payload), "full A operand must preserve adapter bytes")
	testing.expect(t, slice.equal(pair.b_raw, b_payload), "full B operand must preserve adapter bytes")

	a_expert_elements := rank * cols
	b_expert_elements := rows * rank
	for expert in 0 ..< experts {
		expert_slice, slice_ok := lora_expert_pair_slice(&pair, expert)
		if !testing.expectf(t, slice_ok, "expert %d slice must exist", expert) {
			return
		}
		testing.expect_value(t, expert_slice.expert, expert)
		testing.expect_value(t, expert_slice.rank, rank)
		testing.expect_value(t, expert_slice.cols, cols)
		testing.expect_value(t, expert_slice.rows, rows)
		testing.expect_value(t, expert_slice.scale, alpha / f32(rank))
		a_start := expert * pair.a_expert_bytes
		b_start := expert * pair.b_expert_bytes
		testing.expect_value(t, len(expert_slice.a_raw), pair.a_expert_bytes)
		testing.expect_value(t, len(expert_slice.b_raw), pair.b_expert_bytes)
		testing.expect(
			t,
			slice.equal(expert_slice.a_raw, a_payload[a_start:a_start + pair.a_expert_bytes]),
			"A expert slice must match its contiguous adapter bytes",
		)
		testing.expect(
			t,
			slice.equal(expert_slice.b_raw, b_payload[b_start:b_start + pair.b_expert_bytes]),
			"B expert slice must match its contiguous adapter bytes",
		)
		decoded_a := make([]f32, a_expert_elements, context.temp_allocator)
		decoded_b := make([]f32, b_expert_elements, context.temp_allocator)
		testing.expect(t, lora_decode_dense_f32(.F16, expert_slice.a_raw, decoded_a))
		testing.expect(t, lora_decode_dense_f32(.F16, expert_slice.b_raw, decoded_b))
		testing.expect_value(t, len(expert_slice.a), a_expert_elements)
		testing.expect_value(t, len(expert_slice.b), b_expert_elements)
		for value, index in decoded_a {
			global_index := expert * a_expert_elements + index
			want := f32(((global_index + a_salt) % 31) - 15) * 0.25
			testing.expectf(t, value == want, "expert %d A[%d] = %v, want %v", expert, index, value, want)
			testing.expectf(t, expert_slice.a[index] == want, "expert %d decoded A[%d] = %v, want %v", expert, index, expert_slice.a[index], want)
		}
		for value, index in decoded_b {
			global_index := expert * b_expert_elements + index
			want := f32(((global_index + b_salt) % 31) - 15) * 0.25
			testing.expectf(t, value == want, "expert %d B[%d] = %v, want %v", expert, index, value, want)
			testing.expectf(t, expert_slice.b[index] == want, "expert %d decoded B[%d] = %v, want %v", expert, index, expert_slice.b[index], want)
		}
	}
}

@(test)
test_lora_qwen4_routed_experts_loads_rank3_slices :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-experts-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)

	emb, ff, experts := 32, 64, 3
	alpha := f32(6)
	gate_target := "blk.0.ffn_gate_exps.weight"
	up_target := "blk.0.ffn_up_exps.weight"
	down_target := "blk.0.ffn_down_exps.weight"
	base_specs := []Lora_Expert_Test_Base_Spec{
		lora_expert_test_base_spec(gate_target, emb, ff, experts, 11),
		lora_expert_test_base_spec(up_target, emb, ff, experts, 23),
		lora_expert_test_base_spec(down_target, ff, emb, experts, 37),
	}
	base := lora_expert_test_open_base(
		t, dir, "qwen4-expert-base.gguf", emb, ff, experts, experts, base_specs,
	)
	if !testing.expect(t, base != nil, "base fixture must open") {
		return
	}
	defer gguf.close(base)

	snapshots := make([]Lora_Expert_Test_Base_Snapshot, len(base_specs), context.temp_allocator)
	for spec, index in base_specs {
		info, found := gguf.find_tensor(base, spec.name)
		if !testing.expectf(t, found, "base tensor %s must exist", spec.name) {
			return
		}
		bytes, mapped := gguf.tensor_bytes(base, info)
		if !testing.expectf(t, mapped, "base tensor %s must map", spec.name) {
			return
		}
		testing.expect_value(t, info.type, gguf.GGML_Type.Q8_0)
		snapshots[index].bytes = make([]u8, len(bytes), context.temp_allocator)
		copy(snapshots[index].bytes, bytes)
		snapshots[index].kind = info.type
	}

	gate_rank, up_rank, down_rank := 2, 3, 2
	gate_a := lora_expert_test_f16_sequence(gate_rank * emb * experts, 1)
	gate_b := lora_expert_test_f16_sequence(ff * gate_rank * experts, 101)
	up_a := lora_expert_test_f16_sequence(up_rank * emb * experts, 301)
	up_b := lora_expert_test_f16_sequence(ff * up_rank * experts, 401)
	down_a := lora_expert_test_f16_sequence(down_rank * ff * experts, 501)
	down_b := lora_expert_test_f16_sequence(emb * down_rank * experts, 601)
	specs := []Lora_Test_Tensor{
		lora_expert_test_tensor(gate_target, ".lora_a", []u64{u64(emb), u64(gate_rank), u64(experts)}, gate_a),
		lora_expert_test_tensor(gate_target, ".lora_b", []u64{u64(gate_rank), u64(ff), u64(experts)}, gate_b),
		lora_expert_test_tensor(up_target, ".lora_a", []u64{u64(emb), u64(up_rank), u64(experts)}, up_a),
		lora_expert_test_tensor(up_target, ".lora_b", []u64{u64(up_rank), u64(ff), u64(experts)}, up_b),
		lora_expert_test_tensor(down_target, ".lora_a", []u64{u64(ff), u64(down_rank), u64(experts)}, down_a),
		lora_expert_test_tensor(down_target, ".lora_b", []u64{u64(down_rank), u64(emb), u64(experts)}, down_b),
	}
	adapter_path, adapter_ok := lora_test_write_adapter_specs(t, dir, "qwen4", alpha, specs)
	if !testing.expect(t, adapter_ok, "routed-expert adapter fixture must be written") {
		return
	}
	adapter, failure := lora_load(adapter_path, base, context.temp_allocator)
	if !testing.expectf(t, failure == "", "load routed-expert adapter: %s", failure) {
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
		return
	}
	defer lora_destroy(adapter)

	testing.expect_value(t, len(adapter.pairs), 0)
	testing.expect_value(t, len(adapter.expert_pairs), 3)
	lora_expert_test_check_pair(
		t, adapter, gate_target, gate_rank, emb, ff, experts, alpha, gate_a, gate_b, 1, 101,
	)
	lora_expert_test_check_pair(
		t, adapter, up_target, up_rank, emb, ff, experts, alpha, up_a, up_b, 301, 401,
	)
	lora_expert_test_check_pair(
		t, adapter, down_target, down_rank, ff, emb, experts, alpha, down_a, down_b, 501, 601,
	)

	for spec, index in base_specs {
		info, found := gguf.find_tensor(base, spec.name)
		if !testing.expectf(t, found, "base tensor %s must remain present", spec.name) {
			continue
		}
		bytes, mapped := gguf.tensor_bytes(base, info)
		if !testing.expectf(t, mapped, "base tensor %s must remain mapped", spec.name) {
			continue
		}
		testing.expect_value(t, info.type, snapshots[index].kind)
		testing.expect(
			t,
			slice.equal(bytes, snapshots[index].bytes),
			"routed-expert LoRA load must not rewrite quantized base weights",
		)
	}
}

@(test)
test_lora_qwen4_routed_experts_rejects_expert_count :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-expert-count-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	emb, ff, experts := 32, 64, 3
	target := "blk.0.ffn_gate_exps.weight"
	base := lora_expert_test_open_base(
		t, dir, "base-count.gguf", emb, ff, experts, experts,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 11)},
	)
	if !testing.expect(t, base != nil, "count base fixture must open") {
		return
	}
	defer gguf.close(base)

	a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb), 2, u64(experts + 1)},
		lora_expert_test_f16_sequence(2 * emb * (experts + 1), 1),
	)
	b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff), u64(experts + 1)},
		lora_expert_test_f16_sequence(ff * 2 * (experts + 1), 2),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{a, b}, "expert count")

	meta_base := lora_expert_test_open_base(
		t, dir, "base-count-metadata.gguf", emb, ff, experts, experts + 1,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 13)},
	)
	if !testing.expect(t, meta_base != nil, "metadata count base fixture must open") {
		return
	}
	defer gguf.close(meta_base)
	good_a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * emb * experts, 3),
	)
	good_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 4),
	)
	lora_expert_test_expect_failure(t, dir, meta_base, []Lora_Test_Tensor{good_a, good_b}, "expert count")
}

@(test)
test_lora_qwen4_routed_experts_rejects_shape_and_rank :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-expert-shape-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	emb, ff, experts := 32, 64, 3
	target := "blk.0.ffn_gate_exps.weight"
	base := lora_expert_test_open_base(
		t, dir, "base-shape.gguf", emb, ff, experts, experts,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 11)},
	)
	if !testing.expect(t, base != nil, "shape base fixture must open") {
		return
	}
	defer gguf.close(base)

	good_a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * emb * experts, 1),
	)
	bad_rows_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff + 16), u64(experts)},
		lora_expert_test_f16_sequence((ff + 16) * 2 * experts, 2),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{good_a, bad_rows_b}, "shape/layout")

	bad_rank_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{3, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 3 * experts, 3),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{good_a, bad_rank_b}, "shape/layout")

	bad_cols_a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb / 2), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * (emb / 2) * experts, 4),
	)
	good_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 5),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{bad_cols_a, good_b}, "shape/layout")
}

@(test)
test_lora_qwen4_routed_experts_rejects_missing_pair :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-expert-pair-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	emb, ff, experts := 32, 64, 3
	target := "blk.0.ffn_gate_exps.weight"
	base := lora_expert_test_open_base(
		t, dir, "base-pair.gguf", emb, ff, experts, experts,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 11)},
	)
	if !testing.expect(t, base != nil, "pair base fixture must open") {
		return
	}
	defer gguf.close(base)

	a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * emb * experts, 1),
	)
	b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 2),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{a}, "missing one component")
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{b}, "missing one component")
}

@(test)
test_lora_qwen4_routed_experts_rejects_unknown_layout_and_aliases :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-expert-layout-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	emb, ff, experts := 32, 64, 3
	target := "blk.0.ffn_gate_exps.weight"
	base := lora_expert_test_open_base(
		t, dir, "base-layout.gguf", emb, ff, experts, experts,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 11)},
	)
	if !testing.expect(t, base != nil, "layout base fixture must open") {
		return
	}
	defer gguf.close(base)

	packed_a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(emb), 2 * u64(experts)},
		lora_expert_test_f16_sequence(2 * experts * emb, 1),
	)
	packed_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2 * u64(experts), u64(ff)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 2),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{packed_a, packed_b}, "unsupported layout")

	expert_major_a := lora_expert_test_tensor(
		target, ".lora_a", []u64{u64(experts), u64(emb), 2},
		lora_expert_test_f16_sequence(2 * emb * experts, 3),
	)
	expert_major_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{u64(experts), u64(ff), 2},
		lora_expert_test_f16_sequence(2 * ff * experts, 4),
	)
	lora_expert_test_expect_failure(
		t, dir, base, []Lora_Test_Tensor{expert_major_a, expert_major_b}, "unknown expert-major layout",
	)

	noncanonical := "blk.00.ffn_gate_exps.weight"
	noncanonical_a := lora_expert_test_tensor(
		noncanonical, ".lora_a", []u64{u64(emb), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * emb * experts, 5),
	)
	noncanonical_b := lora_expert_test_tensor(
		noncanonical, ".lora_b", []u64{2, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 6),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{noncanonical_a, noncanonical_b}, "not canonical")

	fused_target := "blk.0.ffn_gate_up_exps.weight"
	fused_a := lora_expert_test_tensor(
		fused_target, ".lora_a", []u64{u64(emb), 2, u64(experts)},
		lora_expert_test_f16_sequence(2 * emb * experts, 7),
	)
	fused_b := lora_expert_test_tensor(
		fused_target, ".lora_b", []u64{2, u64(2 * ff), u64(experts)},
		lora_expert_test_f16_sequence(2 * ff * 2 * experts, 8),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{fused_a, fused_b}, "canonical ffn_gate_exps")
}

@(test)
test_lora_qwen4_routed_experts_rejects_dtype :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-expert-dtype-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	emb, ff, experts := 32, 64, 3
	target := "blk.0.ffn_gate_exps.weight"
	base := lora_expert_test_open_base(
		t, dir, "base-dtype.gguf", emb, ff, experts, experts,
		[]Lora_Expert_Test_Base_Spec{lora_expert_test_base_spec(target, emb, ff, experts, 11)},
	)
	if !testing.expect(t, base != nil, "dtype base fixture must open") {
		return
	}
	defer gguf.close(base)

	i32_a := Lora_Test_Tensor {
		name    = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
		dims    = []u64{u64(emb), 2, u64(experts)},
		kind    = .I32,
		payload = make([]u8, 2 * emb * experts * 4, context.temp_allocator),
	}
	good_b := lora_expert_test_tensor(
		target, ".lora_b", []u64{2, u64(ff), u64(experts)},
		lora_expert_test_f16_sequence(ff * 2 * experts, 2),
	)
	lora_expert_test_expect_failure(t, dir, base, []Lora_Test_Tensor{i32_a, good_b}, "unsupported LoRA tensor dtype I32")
}
