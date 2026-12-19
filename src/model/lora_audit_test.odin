package model

import "core:encoding/endian"
import "core:mem"
import "core:os"
import "core:strings"
import "core:testing"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

@(private = "file")
Lora_Audit_Tensor :: struct {
	name:    string,
	dims:    []u64,
	kind:    gguf.GGML_Type,
	payload: []u8,
}

@(private = "file")
lora_audit_align32 :: proc(value: u64) -> u64 {
	return (value + 31) & ~u64(31)
}

@(private = "file")
lora_audit_write_file :: proc(t: ^testing.T, dir, name: string, w: ^Lora_Test_Writer) -> string {
	path, ok := lora_test_write_file(t, dir, name, w.data[:])
	if !ok {
		return ""
	}
	return path
}

@(private = "file")
lora_audit_write_base :: proc(
	t: ^testing.T,
	dir, name, target: string,
	cols, rows: int,
) -> string {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, 1)
	ltw_u64(&w, 1)
	ltw_kv_string(&w, "general.architecture", "lfm3")
	ltw_tensor(&w, target, []u64{u64(cols), u64(rows)}, .F32, 0)
	ltw_pad(&w, 32)
	for index in 0 ..< cols*rows {
		ltw_f32(&w, f32(index%9-4)*0.25)
	}
	return lora_audit_write_file(t, dir, name, &w)
}

@(private = "file")
lora_audit_write_adapter :: proc(
	t: ^testing.T,
	dir, name: string,
	arch, general_type, adapter_type: string,
	alpha: f32,
	include_arch, include_general_type, include_adapter_type, include_alpha: bool,
	tensors: []Lora_Audit_Tensor,
) -> string {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(tensors)))
	kv_count := 0
	if include_arch { kv_count += 1 }
	if include_general_type { kv_count += 1 }
	if include_adapter_type { kv_count += 1 }
	if include_alpha { kv_count += 1 }
	ltw_u64(&w, u64(kv_count))
	if include_arch {
		ltw_kv_string(&w, "general.architecture", arch)
	}
	if include_general_type {
		ltw_kv_string(&w, "general.type", general_type)
	}
	if include_adapter_type {
		ltw_kv_string(&w, "adapter.type", adapter_type)
	}
	if include_alpha {
		ltw_kv_f32(&w, "adapter.lora.alpha", alpha)
	}
	offsets := make([]u64, len(tensors), context.temp_allocator)
	cursor: u64
	for spec, index in tensors {
		offsets[index] = cursor
		cursor = lora_audit_align32(cursor + u64(len(spec.payload)))
		ltw_tensor(&w, spec.name, spec.dims, spec.kind, offsets[index])
	}
	ltw_pad(&w, 32)
	// Emit tensor payloads at their declared aligned offsets after the header.
	data_start: u64
	header_len := u64(len(w.data))
	data_start = header_len
	for spec, index in tensors {
		target_len := data_start + offsets[index]
		for u64(len(w.data)) < target_len {
			append(&w.data, 0)
		}
		ltw_bytes(&w, spec.payload)
	}
	return lora_audit_write_file(t, dir, name, &w)
}

@(private = "file")
lora_audit_f16_payload :: proc(values: []f32) -> []u8 {
	bytes := make([]u8, len(values)*2, context.temp_allocator)
	for value, index in values {
		endian.put_u16(bytes[index*2:][:2], .Little, quant.f32_to_f16(value))
	}
	return bytes
}

@(private = "file")
lora_audit_expect_failure :: proc(
	t: ^testing.T,
	base: ^gguf.File,
	path: string,
	want: string,
) {
	testing.expect(t, path != "", "adapter fixture must be written")
	if path == "" {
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
test_lora_q8_0_cpu_mixed_rank_matches_reference :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-q8-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	target := "blk.0.attn_q.weight"
	base_path := lora_audit_write_base(t, dir, "base-q8.gguf", target, 64, 5)
	if !testing.expect(t, base_path != "", "base fixture must be written") {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)

	rank, rows, cols := 3, 5, 64
	a_source := make([]f32, rank*cols, context.temp_allocator)
	for index in 0 ..< len(a_source) {
		a_source[index] = (f32(index%17-8))*0.06 + 0.03
	}
	a_blocks := make([]quant.Block_Q8_0, len(a_source)/quant.QK8_0, context.temp_allocator)
	quant.quantize_row_q8_0(a_source, a_blocks)
	a_want := make([]f32, len(a_source), context.temp_allocator)
	quant.dequantize_row_q8_0(a_blocks, a_want)

	b_source := make([]f32, rows*rank, context.temp_allocator)
	for index in 0 ..< len(b_source) {
		b_source[index] = (f32(index%11-5))*0.09 - 0.02
	}
	b_payload := lora_audit_f16_payload(b_source)
	b_want := make([]f32, len(b_source), context.temp_allocator)
	for value, index in b_source {
		b_want[index] = quant.f16_to_f32(quant.f32_to_f16(value))
	}

	adapter_path := lora_audit_write_adapter(
		t, dir, "adapter-q8-mixed.gguf",
		"lfm3", "adapter", "lora", 6,
		true, true, true, true,
		[]Lora_Audit_Tensor{
			{
				name = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
				dims = []u64{u64(cols), u64(rank)},
				kind = .Q8_0,
				payload = mem.slice_to_bytes(a_blocks),
			},
			{
				name = strings.concatenate({target, ".lora_b"}, context.temp_allocator),
				dims = []u64{u64(rank), u64(rows)},
				kind = .F16,
				payload = b_payload,
			},
		},
	)
	if !testing.expect(t, adapter_path != "", "mixed Q8_0/F16 adapter fixture must be written") {
		return
	}
	adapter, failure := lora_load(adapter_path, base, context.temp_allocator)
	if !testing.expectf(t, failure == "", "load mixed Q8_0/F16 adapter: %s", failure) {
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
		return
	}
	defer lora_destroy(adapter)
	pair, found := adapter.pairs[target]
	if !testing.expect(t, found, "loaded adapter must contain the target pair") {
		return
	}
	testing.expect_value(t, pair.rank, rank)
	testing.expect_value(t, pair.rows, rows)
	testing.expect_value(t, pair.cols, cols)
	testing.expect_value(t, pair.scale, f32(2))
	testing.expect_value(t, pair.a_dtype, tensor.DType.Q8_0)
	testing.expect_value(t, pair.b_dtype, tensor.DType.F16)
	expect_slices_close(t, "decoded Q8_0 A", pair.a, a_want, 0)
	expect_slices_close(t, "decoded F16 B", pair.b, b_want, 0)

	token_count := 3
	source := make([]f32, token_count*cols, context.temp_allocator)
	dst := make([]f32, token_count*rows, context.temp_allocator)
	want := make([]f32, len(dst), context.temp_allocator)
	for index in 0 ..< len(source) {
		source[index] = f32(index%13-6)*0.2
	}
	for index in 0 ..< len(dst) {
		dst[index] = f32(index%7-3)*0.4
		want[index] = dst[index]
	}
	base_dst := make([]f32, len(dst), context.temp_allocator)
	copy(base_dst, dst)
	adapter.user_scale = 0.5
	for token in 0 ..< token_count {
		x := source[token*cols:][:cols]
		tmp: [3]f32
		for r in 0 ..< rank {
			a_row := a_want[r*cols:][:cols]
			sum: f32
			for value, col in a_row {
				sum += value*x[col]
			}
			tmp[r] = sum
		}
		y := want[token*rows:][:rows]
		for row_index in 0 ..< rows {
			b_row := b_want[row_index*rank:][:rank]
			sum: f32
			for value, r in b_row {
				sum += value*tmp[r]
			}
			y[row_index] += pair.scale*adapter.user_scale*sum
		}
	}
	lora_apply_pair(adapter, pair, dst, source, token_count)
	expect_slices_close(t, "mixed Q8_0/F16 CPU delta", dst, want, 1e-4)

	info: gguf.Tensor
	info.name = target
	dst_view := make([]f32, len(dst), context.temp_allocator)
	copy(dst_view, base_dst)
	lora_apply_view(adapter, dst_view, source, Tensor_View{info = &info}, token_count)
	expect_slices_close(t, "lora_apply_view mixed operands", dst_view, want, 1e-4)
}

@(test)
test_lora_metadata_contract_rejects_bad_headers :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-meta-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	target := "blk.0.attn_q.weight"
	base_path := lora_audit_write_base(t, dir, "base-meta.gguf", target, 4, 3)
	if !testing.expect(t, base_path != "", "base fixture must be written") {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)
	tensors := []Lora_Audit_Tensor{
		{
			name = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
			dims = []u64{4, 2},
			kind = .F16,
			payload = lora_audit_f16_payload([]f32{1, 0, 1, 0, 0, 1, 0, 1}),
		},
		{
			name = strings.concatenate({target, ".lora_b"}, context.temp_allocator),
			dims = []u64{2, 3},
			kind = .F16,
			payload = lora_audit_f16_payload([]f32{1, 2, 3, 4, 5, 6}),
		},
	}

	bad_general := lora_audit_write_adapter(
		t, dir, "bad-general.gguf", "lfm3", "model", "lora", 4,
		true, true, true, true, tensors,
	)
	lora_audit_expect_failure(t, base, bad_general, "general.type")
	bad_adapter := lora_audit_write_adapter(
		t, dir, "bad-adapter.gguf", "lfm3", "adapter", "full", 4,
		true, true, true, true, tensors,
	)
	lora_audit_expect_failure(t, base, bad_adapter, "adapter.type")
	missing_arch := lora_audit_write_adapter(
		t, dir, "missing-arch.gguf", "", "adapter", "lora", 4,
		false, true, true, true, tensors,
	)
	lora_audit_expect_failure(t, base, missing_arch, "general.architecture")
	missing_alpha := lora_audit_write_adapter(
		t, dir, "missing-alpha.gguf", "lfm3", "adapter", "lora", 0,
		true, true, true, false, tensors,
	)
	lora_audit_expect_failure(t, base, missing_alpha, "alpha")
}

@(test)
test_lora_rejects_q8_0_operand_with_unaligned_rows :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-q8-rows-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	target := "blk.0.attn_q.weight"
	base_path := lora_audit_write_base(t, dir, "base-q8-rows.gguf", target, 64, 32)
	if !testing.expect(t, base_path != "", "base fixture must be written") {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)
	a_payload := lora_audit_f16_payload(make([]f32, 64*3, context.temp_allocator))
	// B has 3x32 = 96 total Q8_0 elements (three whole blocks) but each row
	// has only 3 values, so the GGUF shape contract must reject it.
	b_payload := make([]u8, 3*size_of(quant.Block_Q8_0), context.temp_allocator)
	adapter_path := lora_audit_write_adapter(
		t, dir, "adapter-q8-bad-rows.gguf",
		"lfm3", "adapter", "lora", 2,
		true, true, true, true,
		[]Lora_Audit_Tensor{
			{
				name = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
				dims = []u64{64, 3},
				kind = .F16,
				payload = a_payload,
			},
			{
				name = strings.concatenate({target, ".lora_b"}, context.temp_allocator),
				dims = []u64{3, 32},
				kind = .Q8_0,
				payload = b_payload,
			},
		},
	)
	lora_audit_expect_failure(t, base, adapter_path, "cannot open LoRA adapter")
}
