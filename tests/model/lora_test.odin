package model

import "core:encoding/endian"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:testing"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

@(private)
Lora_Test_Writer :: struct {
	data: [dynamic]u8,
}

@(private)
ltw_bytes :: proc(w: ^Lora_Test_Writer, bytes: []u8) {
	append(&w.data, ..bytes)
}

@(private)
ltw_u32 :: proc(w: ^Lora_Test_Writer, value: u32) {
	buf: [4]u8
	endian.put_u32(buf[:], .Little, value)
	ltw_bytes(w, buf[:])
}

@(private)
ltw_u64 :: proc(w: ^Lora_Test_Writer, value: u64) {
	buf: [8]u8
	endian.put_u64(buf[:], .Little, value)
	ltw_bytes(w, buf[:])
}

@(private)
ltw_f32 :: proc(w: ^Lora_Test_Writer, value: f32) {
	ltw_u32(w, transmute(u32)value)
}

@(private)
ltw_string :: proc(w: ^Lora_Test_Writer, value: string) {
	ltw_u64(w, u64(len(value)))
	ltw_bytes(w, transmute([]u8)value)
}

@(private)
ltw_kv_string :: proc(w: ^Lora_Test_Writer, key, value: string) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.String))
	ltw_string(w, value)
}

@(private)
ltw_kv_f32 :: proc(w: ^Lora_Test_Writer, key: string, value: f32) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.F32))
	ltw_f32(w, value)
}

@(private)
ltw_kv_u32 :: proc(w: ^Lora_Test_Writer, key: string, value: u32) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.U32))
	ltw_u32(w, value)
}

@(private)
ltw_tensor :: proc(w: ^Lora_Test_Writer, name: string, dims: []u64, kind: gguf.GGML_Type, offset: u64) {
	ltw_string(w, name)
	ltw_u32(w, u32(len(dims)))
	for dim in dims {
		ltw_u64(w, dim)
	}
	ltw_u32(w, u32(kind))
	ltw_u64(w, offset)
}

@(private)
ltw_pad :: proc(w: ^Lora_Test_Writer, alignment: int) {
	for len(w.data) % alignment != 0 {
		append(&w.data, 0)
	}
}

@(private)
lora_test_write_file :: proc(t: ^testing.T, dir, name: string, bytes: []u8) -> (path: string, ok: bool) {
	joined, join_err := filepath.join([]string{dir, name}, context.temp_allocator)
	if !testing.expectf(t, join_err == nil, "join %s: %v", name, join_err) {
		return "", false
	}
	if !testing.expectf(t, os.write_entire_file(joined, bytes) == nil, "write %s", joined) {
		return "", false
	}
	return joined, true
}

@(private)
lora_test_write_base :: proc(t: ^testing.T, dir, arch: string) -> (string, bool) {
	values := [12]f32{
		1, 0, 0, 0,
		0, 2, 0, 0,
		0, 0, 3, 0,
	}
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, 3)
	ltw_u64(&w, 1)
	ltw_kv_string(&w, "general.architecture", arch)
	ltw_tensor(&w, "blk.0.attn_q.weight", []u64{4, 3}, .F32, 0)
	ltw_tensor(&w, "blk.0.shortconv.conv.weight", []u64{4, 3}, .F32, 64)
	ltw_tensor(&w, "token_embd.weight", []u64{4, 3}, .F32, 128)
	ltw_pad(&w, 32)
	for tensor in 0 ..< 3 {
		if tensor > 0 {
			ltw_pad(&w, 32)
		}
		for value in values {
			ltw_f32(&w, value)
		}
	}
	return lora_test_write_file(t, dir, fmt.tprintf("base-%s.gguf", arch), w.data[:])
}

@(private)
lora_test_write_adapter :: proc(
	t: ^testing.T,
	dir, arch, target: string,
	alpha: f32,
) -> (string, bool) {
	return lora_test_write_adapter_specs(t, dir, arch, alpha, []Lora_Test_Tensor{
		{fmt.tprintf("%s.lora_a", target), []u64{4, 2}, .F16, lora_test_f16_payload([]f32{1, 0, 1, 0, 0, 1, 0, 1})},
		{fmt.tprintf("%s.lora_b", target), []u64{2, 3}, .F16, lora_test_f16_payload([]f32{1, 2, 3, 4, 5, 6})},
	})
}

@(private)
Lora_Test_Tensor :: struct {
	name:    string,
	dims:    []u64,
	kind:    gguf.GGML_Type,
	payload: []u8,
}

@(private)
lora_test_write_adapter_specs :: proc(
	t: ^testing.T,
	dir, arch: string,
	alpha: f32,
	specs: []Lora_Test_Tensor,
	general_type := "adapter",
	adapter_type := "lora",
	include_alpha := true,
) -> (string, bool) {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(specs)))
	ltw_u64(&w, 2 + u64(arch != "") + u64(include_alpha))
	if arch != "" {
		ltw_kv_string(&w, "general.architecture", arch)
	}
	ltw_kv_string(&w, "general.type", general_type)
	ltw_kv_string(&w, "adapter.type", adapter_type)
	if include_alpha {
		ltw_kv_f32(&w, "adapter.lora.alpha", alpha)
	}
	cursor: u64
	for spec in specs {
		ltw_tensor(&w, spec.name, spec.dims, spec.kind, cursor)
		cursor = (cursor + u64(len(spec.payload)) + 31) & ~u64(31)
	}
	for spec in specs {
		ltw_pad(&w, 32)
		ltw_bytes(&w, spec.payload)
	}
	return lora_test_write_file(t, dir, "adapter.gguf", w.data[:])
}

@(private)
lora_test_f16_payload :: proc(values: []f32) -> []u8 {
	bytes := make([]u8, len(values)*2, context.temp_allocator)
	for value, index in values {
		endian.put_u16(bytes[index*2:][:2], .Little, quant.f32_to_f16(value))
	}
	return bytes
}

@(private)
lora_test_f32_payload :: proc(values: []f32) -> []u8 {
	bytes := make([]u8, len(values)*size_of(f32), context.temp_allocator)
	for value, index in values {
		endian.put_u32(bytes[index*4:][:4], .Little, transmute(u32)value)
	}
	return bytes
}

@(private)
lora_test_pack_q4_k_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for index in 0 ..< 4 {
		packed[index] = (scales[index] & 0x3f) | ((scales[index + 4] >> 4) << 6)
		packed[index + 4] = (mins[index] & 0x3f) | ((mins[index + 4] >> 4) << 6)
		packed[index + 8] = (scales[index + 4] & 0x0f) | ((mins[index + 4] & 0x0f) << 4)
	}
	return packed
}

@(private)
lora_test_fill_q4_k_blocks :: proc(blocks: []quant.Block_Q4_K, seed := 0) {
	for &block, block_index in blocks {
		block.d = quant.f32_to_f16(0.0015 + f32((block_index + seed)%5)*0.00025)
		block.dmin = quant.f32_to_f16(0.0004 + f32((block_index + seed)%3)*0.0001)
		scales: [8]u8
		mins: [8]u8
		for index in 0 ..< 8 {
			scales[index] = u8(2 + (index*3 + block_index + seed)%30)
			mins[index] = u8(1 + (index*5 + block_index*2 + seed)%20)
		}
		block.scales = lora_test_pack_q4_k_scales(scales, mins)
		for &value, index in block.qs {
			value = u8((index*37 + block_index*13 + seed*7 + 7) & 0xff)
		}
	}
}

@(private)
lora_test_encode_operand :: proc(
	values: []f32,
	dtype: tensor.DType,
	seed := 0,
) -> (raw: []u8, decoded: []f32, ok: bool) {
	decoded = make([]f32, len(values))
	#partial switch dtype {
	case .F32:
		raw = make([]u8, len(values)*size_of(f32))
		copy(raw, mem.slice_to_bytes(values))
		copy(decoded, values)
	case .F16, .BF16:
		raw = make([]u8, len(values)*size_of(u16))
		for value, index in values {
			word: u16
			if dtype == .F16 {
				word = quant.f32_to_f16(value)
				decoded[index] = quant.f16_to_f32(word)
			} else {
				word = quant.f32_to_bf16(value)
				decoded[index] = quant.bf16_to_f32(word)
			}
			endian.put_u16(raw[index*2:][:2], .Little, word)
		}
	case .Q8_0:
		if len(values)%quant.QK8_0 != 0 {
			delete(decoded)
			return nil, nil, false
		}
		blocks := make([]quant.Block_Q8_0, len(values)/quant.QK8_0)
		defer delete(blocks)
		quant.quantize_row_q8_0(values, blocks)
		raw = make([]u8, len(blocks)*size_of(quant.Block_Q8_0))
		copy(raw, mem.slice_to_bytes(blocks))
		quant.dequantize_row_q8_0(blocks, decoded)
	case .Q4_K:
		if len(values)%quant.QK_K != 0 {
			delete(decoded)
			return nil, nil, false
		}
		blocks := make([]quant.Block_Q4_K, len(values)/quant.QK_K)
		defer delete(blocks)
		lora_test_fill_q4_k_blocks(blocks, seed)
		raw = make([]u8, len(blocks)*size_of(quant.Block_Q4_K))
		copy(raw, mem.slice_to_bytes(blocks))
		quant.dequantize_row_q4_k(blocks, decoded)
	case:
		delete(decoded)
		return nil, nil, false
	}
	return raw, decoded, true
}

@(private)
lora_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	if adapter.pairs != nil {
		for key, pair in adapter.pairs {
			delete(key)
			delete(pair.a)
			delete(pair.b)
			delete(pair.a_raw)
			delete(pair.b_raw)
		}
		delete(adapter.pairs)
	}
	if adapter.expert_pairs != nil {
		for key, pair in adapter.expert_pairs {
			delete(key)
			delete(pair.a_raw)
			delete(pair.b_raw)
			pair_copy := pair
			lora_expert_pair_destroy(&pair_copy, context.allocator)
		}
		delete(adapter.expert_pairs)
	}
	adapter^ = {}
}

@(private)
lora_test_expect_load_failure :: proc(
	t: ^testing.T,
	dir, arch: string,
	alpha: f32,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, arch, alpha, specs)
	if !testing.expect(t, ok, "adapter fixture must be written") {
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
test_lora_load_rejects_unsupported_target_and_cleans_up :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-target-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	base_path, base_ok := lora_test_write_base(t, dir, "lfm3")
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)
	for target in ([]string{"blk.0.shortconv.conv.weight", "token_embd.weight"}) {
		path, ok := lora_test_write_adapter(t, dir, "lfm3", target, 4)
		if !ok {
			return
		}
		adapter, failure := lora_load(path, base, context.temp_allocator)
		testing.expect(t, adapter == nil, "unsupported target must be rejected")
		testing.expect(t, strings.contains(failure, "not supported"), failure)
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
	}

	// A rejected load frees its adapter file and decoded buffers.
	bad_path, bad_ok := lora_test_write_adapter(t, dir, "lfm3", "blk.0.attn_q.weight", 0)
	if !bad_ok {
		return
	}
	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	defer mem.tracking_allocator_destroy(&tracker)
	allocator := mem.tracking_allocator(&tracker)
	adapter, failure := lora_load(bad_path, base, allocator)
	testing.expect(t, adapter == nil)
	testing.expect(t, failure != "")
	if failure != "" {
		delete(failure, allocator)
	}
	testing.expect_value(t, len(tracker.allocation_map), 0)
}
