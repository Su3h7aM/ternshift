package model

import "core:encoding/endian"
import "core:fmt"
import "core:math"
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
lora_test_write_qwen4_base :: proc(t: ^testing.T, dir, tensor_name: string) -> (path: string, ok: bool) {
	values := [12]f32{
		1, 0, 0, 0,
		0, 2, 0, 0,
		0, 0, 3, 0,
	}
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, 1)
	ltw_u64(&w, 3)
	ltw_kv_string(&w, "general.architecture", "qwen4")
	ltw_kv_u32(&w, "qwen4.block_count", 41)
	ltw_kv_u32(&w, "qwen4.nextn_predict_layers", 1)
	ltw_tensor(&w, tensor_name, []u64{4, 3}, .F32, 0)
	ltw_pad(&w, 32)
	for value in values {
		ltw_f32(&w, value)
	}
	return lora_test_write_file(t, dir, "qwen4-base.gguf", w.data[:])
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

@(private)
lora_test_f32_slice :: proc(values: []f32) -> []f32 {
	dst := make([]f32, len(values), context.temp_allocator)
	copy(dst, values)
	return dst
}

@(private)
lora_test_fill :: proc(bytes: []u8, value: u8) {
	for &byte in bytes {
		byte = value
	}
}

@(private)
lora_test_dtype_fixture :: proc(dtype: tensor.DType) -> (src: []u8, want: []f32) {
	switch dtype {
	case .F32:
		values := lora_test_f32_slice([]f32{1.5, -2.25})
		return mem.slice_to_bytes(values), values
	case .F16:
		bytes := make([]u8, 4, context.temp_allocator)
		endian.put_u16(bytes[:2], .Little, quant.f32_to_f16(1.5))
		endian.put_u16(bytes[2:], .Little, quant.f32_to_f16(-2))
		return bytes, lora_test_f32_slice([]f32{1.5, -2})
	case .BF16:
		bytes := make([]u8, 4, context.temp_allocator)
		endian.put_u16(bytes[:2], .Little, quant.f32_to_bf16(1.5))
		endian.put_u16(bytes[2:], .Little, quant.f32_to_bf16(-2))
		return bytes, lora_test_f32_slice([]f32{1.5, -2})
	case .F8_E4M3:
		bytes := make([]u8, 3, context.temp_allocator)
		bytes[0], bytes[1], bytes[2] = 0x38, 0x40, 0x3c
		return bytes, lora_test_f32_slice([]f32{1, 2, 1.5})
	case .Q8_0:
		blocks := make([]quant.Block_Q8_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q8_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q4_0:
		blocks := make([]quant.Block_Q4_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q4_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q4_1:
		blocks := make([]quant.Block_Q4_1, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		blocks[0].m = quant.f32_to_f16(0.25)
		values := quant.dequantize_q4_1(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q5_0:
		blocks := make([]quant.Block_Q5_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q5_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q5_1:
		blocks := make([]quant.Block_Q5_1, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		blocks[0].m = quant.f32_to_f16(0.25)
		values := quant.dequantize_q5_1(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q8_1:
		blocks := make([]quant.Block_Q8_1, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q8_1(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q2_K:
		blocks := make([]quant.Block_Q2_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		blocks[0].dmin = quant.f32_to_f16(0.25)
		values := quant.dequantize_q2_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q3_K:
		blocks := make([]quant.Block_Q3_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q3_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q4_K:
		blocks := make([]quant.Block_Q4_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		blocks[0].dmin = quant.f32_to_f16(0.25)
		values := quant.dequantize_q4_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q5_K:
		blocks := make([]quant.Block_Q5_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		blocks[0].dmin = quant.f32_to_f16(0.25)
		values := quant.dequantize_q5_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q6_K:
		blocks := make([]quant.Block_Q6_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q6_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q8_K:
		blocks := make([]quant.Block_Q8_K, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = 0.5
		values := quant.dequantize_q8_k(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ4_XS:
		blocks := make([]quant.Block_IQ4_XS, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq4_xs(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ4_NL:
		blocks := make([]quant.Block_IQ4_NL, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq4_nl(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ2_XXS:
		blocks := make([]quant.Block_IQ2_XXS, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq2_xxs(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ2_XS:
		blocks := make([]quant.Block_IQ2_XS, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq2_xs(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ2_S:
		blocks := make([]quant.Block_IQ2_S, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq2_s(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ3_XXS:
		blocks := make([]quant.Block_IQ3_XXS, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq3_xxs(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ3_S:
		blocks := make([]quant.Block_IQ3_S, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq3_s(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ1_S:
		blocks := make([]quant.Block_IQ1_S, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_iq1_s(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .IQ1_M:
		blocks := make([]quant.Block_IQ1_M, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		for &scale in blocks[0].scales {
			scale = 0
		}
		blocks[0].scales[5] = 0xc0
		blocks[0].scales[7] = 0x30
		values := quant.dequantize_iq1_m(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .TQ1_0:
		blocks := make([]quant.Block_TQ1_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_tq1_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .TQ2_0:
		blocks := make([]quant.Block_TQ2_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_tq2_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .MXFP4:
		blocks := make([]quant.Block_MXFP4, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].exponent = 127
		values := quant.dequantize_mxfp4(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .NVFP4:
		blocks := make([]quant.Block_NVFP4, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		for &scale in blocks[0].scales {
			scale = 0x38
		}
		values := quant.dequantize_nvfp4(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q1_0:
		blocks := make([]quant.Block_Q1_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q1_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .Q2_0:
		blocks := make([]quant.Block_Q2_0, 1, context.temp_allocator)
		lora_test_fill(mem.slice_to_bytes(blocks), 0x11)
		blocks[0].d = quant.f32_to_f16(0.5)
		values := quant.dequantize_q2_0(blocks[0])
		return mem.slice_to_bytes(blocks), lora_test_f32_slice(values[:])
	case .I32, .U32:
		return nil, nil
	}
	return nil, nil
}

@(private)
lora_test_expect_adapter_failure :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	want: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "lfm3", 4, specs)
	if !ok {
		return
	}
	lora_test_expect_failure(t, base, path, want)
}

@(private)
lora_test_expect_failure :: proc(t: ^testing.T, base: ^gguf.File, path, want: string) {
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

@(private)
lora_test_collect_failure :: proc(t: ^testing.T, tensors: []gguf.Tensor, want: string) {
	file_tensors := make([dynamic]gguf.Tensor, context.temp_allocator)
	append(&file_tensors, ..tensors)
	file := gguf.File{tensors = file_tensors}
	builds, failure := lora_collect_builds(&file, context.temp_allocator)
	testing.expectf(t, builds == nil, "pair collection must fail with %q", want)
	testing.expectf(t, strings.contains(failure, want), "failure %q must contain %q", failure, want)
	if builds != nil {
		lora_builds_destroy(builds, context.temp_allocator)
	}
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}

@(test)
test_lora_load_and_validate :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-test-*", context.temp_allocator)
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
	base_info, base_found := gguf.find_tensor(base, "blk.0.attn_q.weight")
	if !testing.expect(t, base_found, "base tensor must exist") {
		return
	}
	before, before_ok := gguf.tensor_bytes(base, base_info)
	if !testing.expect(t, before_ok, "base tensor bytes must map") {
		return
	}
	snapshot := make([]u8, len(before), context.temp_allocator)
	copy(snapshot, before)
	before_type := base_info.type

	adapter_path, adapter_ok := lora_test_write_adapter(t, dir, "lfm3", "blk.0.attn_q.weight", 4)
	if !adapter_ok {
		return
	}
	adapter, failure := lora_load(adapter_path, base, context.temp_allocator)
	if !testing.expectf(t, failure == "", "load adapter: %s", failure) {
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
		return
	}
	defer lora_destroy(adapter)
	testing.expect_value(t, adapter.alpha, f32(4))
	testing.expect_value(t, len(adapter.pairs), 1)
	pair, found := adapter.pairs["blk.0.attn_q.weight"]
	if !testing.expect(t, found, "pair must be indexed by base tensor name") {
		return
	}
	testing.expect_value(t, pair.rank, 2)
	testing.expect_value(t, pair.rows, 3)
	testing.expect_value(t, pair.cols, 4)
	testing.expect_value(t, pair.scale, f32(2))
	remaining, mapped := gguf.tensor_bytes(base, base_info)
	testing.expect(t, mapped, "base tensor bytes must stay mapped")
	testing.expect_value(t, base_info.type, before_type)
	testing.expect_value(t, mem.compare(remaining, snapshot), 0)

	src := []f32{1, 1, 1, 1, 1, 0, 1, 0}
	dst := make([]f32, 6, context.temp_allocator)
	lora_apply_pair(adapter, pair, dst, src, 2)
	expect_slices_close(t, "loaded adapter delta", dst, []f32{12, 28, 44, 4, 12, 20}, 1e-5)
	adapter.user_scale = 0.5
	scaled := make([]f32, 3, context.temp_allocator)
	lora_apply_pair(adapter, pair, scaled, src[:4], 1)
	expect_slices_close(t, "LoRA user scale", scaled, []f32{6, 14, 22}, 1e-5)

	// Architecture mismatch is rejected before any base tensor lookup.
	wrong_arch_path, wrong_arch_ok := lora_test_write_adapter(t, dir, "qwen4exp", "blk.0.attn_q.weight", 4)
	if !testing.expect(t, wrong_arch_ok) {
		return
	}
	lora_test_expect_failure(t, base, wrong_arch_path, "does not match base model architecture")
	// Missing base tensor is rejected.
	missing_path, missing_ok := lora_test_write_adapter(t, dir, "lfm3", "blk.99.attn_q.weight", 4)
	if !testing.expect(t, missing_ok) {
		return
	}
	lora_test_expect_failure(t, base, missing_path, "does not exist in the base model")
}

@(test)
test_lora_rejects_nonpositive_or_nonfinite_alpha_and_scale :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-alpha-*", context.temp_allocator)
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

	for invalid in ([]f32{0, -1, math.QNAN_F32, math.INF_F32, -math.INF_F32}) {
		path, ok := lora_test_write_adapter(t, dir, "lfm3", "blk.0.attn_q.weight", invalid)
		if !ok {
			return
		}
		lora_test_expect_failure(t, base, path, "alpha")
	}
	for invalid in ([]f32{0, -0.5, math.QNAN_F32, math.INF_F32, -math.INF_F32}) {
		testing.expect(t, !lora_scale_is_valid(invalid))
	}
	testing.expect(t, lora_scale_is_valid(0.25))
	testing.expect(t, lora_scale_is_valid(1))
}

@(test)
test_lora_supported_target_coverage :: proc(t: ^testing.T) {
	lfm3_supported := []string{
		"output.weight",
		"blk.0.attn_q.weight",
		"blk.0.attn_k.weight",
		"blk.0.attn_v.weight",
		"blk.0.attn_gate.weight",
		"blk.0.attn_output.weight",
		"blk.0.ffn_gate.weight",
		"blk.0.ffn_up.weight",
		"blk.0.ffn_down.weight",
		"blk.0.shortconv.in_proj.weight",
		"blk.0.shortconv.out_proj.weight",
	}
	for name in lfm3_supported {
		testing.expectf(t, lora_target_supported("lfm3", name), "LFM3 target %s must be supported", name)
	}
	lfm3_unsupported := []string{
		"token_embd.weight",
		"blk.0.shortconv.conv.weight",
		"blk.0.attn_norm.weight",
		"blk.0.ffn_gate_inp.weight",
		"blk..attn_q.weight",
	}
	for name in lfm3_unsupported {
		testing.expectf(t, !lora_target_supported("lfm3", name), "LFM3 target %s must be rejected", name)
	}
	qwen4_supported := []string{
		"output.weight",
		"blk.3.attn_q.weight",
		"blk.3.attn_k.weight",
		"blk.3.attn_v.weight",
		"blk.3.attn_output.weight",
		"blk.3.indexer.q_proj.weight",
		"blk.3.indexer.k_proj.weight",
		"blk.3.attn_qkv_gate.weight",
		"blk.3.ssm_beta_alpha.weight",
		"blk.3.ssm_out.weight",
		"blk.1.ple_key.weight",
		"blk.1.ple_value.weight",
		"blk.3.ffn_gate_shexp.weight",
		"blk.3.ffn_up_shexp.weight",
		"blk.3.ffn_down_shexp.weight",
		"blk.3.ffn_gate_inp.weight",
		"blk.3.hc_attn_down_inject.weight",
		"blk.3.hc_attn_down.weight",
		"blk.3.hc_attn_inject.weight",
		"blk.3.hc_attn_up.weight",
		"blk.3.hc_ffn_down_inject.weight",
		"blk.3.hc_ffn_down.weight",
		"blk.3.hc_ffn_inject.weight",
		"blk.3.hc_ffn_up.weight",
		"output_hc_down.weight",
		"output_hc_up.weight",
	}
	for name in qwen4_supported {
		testing.expectf(t, lora_target_supported("qwen4", name), "Qwen4 target %s must be supported", name)
	}
	qwen4_unsupported := []string{
		"token_embd.weight",
		"per_layer_token_embd.weight",
		"blk.3.hc_attn_norm.weight",
		"blk.3.hc_ffn_norm.weight",
		"blk.3.ffn_gate_exps.weight",
		"blk.3.ffn_up_exps.weight",
		"blk.3.ffn_down_exps.weight",
		"blk.3.ffn_gate_inp_shexp.weight",
		"blk.3.ple_conv1d.weight",
		"blk.3.ple_norm_key.weight",
		"blk.3.ssm_conv1d.weight",
		"blk.3.ssm_norm.weight",
		"blk.3.ssm_a",
		"blk.3.ssm_dt.bias",
		"blk.3.indexer.q_norm.weight",
		"blk.3.attn_q_norm.weight",
		"output_hc_norm.weight",
		"blk.3.nextn_eh_proj.weight",
	}
	for name in qwen4_unsupported {
		testing.expectf(t, !lora_target_supported("qwen4", name), "Qwen4 target %s must be rejected", name)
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

@(test)
test_lora_decode_tensor_rejects_overflow :: proc(t: ^testing.T) {
	info: gguf.Tensor
	info.type = .F32
	info.n_dims = 2
	info.dims[0] = u64(max(int))
	info.dims[1] = 2
	_, overflow_failure := lora_decode_tensor(nil, &info, context.temp_allocator)
	testing.expect(t, strings.contains(overflow_failure, "overflows"), overflow_failure)
	if overflow_failure != "" {
		delete(overflow_failure, context.temp_allocator)
	}

	info.dims[0] = u64(max(int)) + 1
	info.dims[1] = 1
	_, dim_failure := lora_decode_tensor(nil, &info, context.temp_allocator)
	testing.expect(t, strings.contains(dim_failure, "invalid tensor dimension"), dim_failure)
	if dim_failure != "" {
		delete(dim_failure, context.temp_allocator)
	}
}

@(test)
test_lora_decode_dense_f32_covers_all_exact_dtypes :: proc(t: ^testing.T) {
	for dtype in tensor.DType {
		if dtype == .I32 || dtype == .U32 {
			testing.expectf(t, !lora_dtype_has_exact_decoder(dtype), "%v must stay unsupported", dtype)
			continue
		}
		testing.expectf(t, lora_dtype_has_exact_decoder(dtype), "%v must have an exact decoder", dtype)
		src, want := lora_test_dtype_fixture(dtype)
		testing.expectf(
			t,
			len(want) >= tensor.dtype_block_elements(dtype) &&
			len(want) % tensor.dtype_block_elements(dtype) == 0,
			"%v fixture size %d",
			dtype,
			len(want),
		)
		got := make([]f32, len(want), context.temp_allocator)
		testing.expectf(t, lora_decode_dense_f32(dtype, src, got), "%v must decode", dtype)
		expect_slices_close(t, fmt.tprintf("dense %v", dtype), got, want, 0)
	}
}

@(test)
test_lora_decode_dense_f32_rejects_unsupported_and_bad_geometry :: proc(t: ^testing.T) {
	unsupported_src := make([]u8, 32, context.temp_allocator)
	unsupported_dst := make([]f32, 8, context.temp_allocator)
	testing.expect(t, !lora_decode_dense_f32(.I32, unsupported_src, unsupported_dst))
	testing.expect(t, !lora_decode_dense_f32(.U32, unsupported_src, unsupported_dst))
	testing.expect(t, !lora_decode_dense_f32(tensor.DType(255), unsupported_src, unsupported_dst))

	q8_src := make([]u8, 34, context.temp_allocator)
	short_dst := make([]f32, 16, context.temp_allocator)
	testing.expect(t, !lora_decode_dense_f32(.Q8_0, q8_src, short_dst))
	full_dst := make([]f32, 32, context.temp_allocator)
	short_src := make([]u8, 33, context.temp_allocator)
	testing.expect(t, !lora_decode_dense_f32(.Q8_0, short_src, full_dst))
	testing.expect(t, !lora_decode_dense_f32(.F32, make([]u8, 4, context.temp_allocator), make([]f32, 2, context.temp_allocator)))

	info := gguf.Tensor{type = .I32, n_dims = 2, dims = {4, 1, 0, 0}}
	_, dtype_failure := lora_decode_tensor(nil, &info, context.temp_allocator)
	testing.expect(t, strings.contains(dtype_failure, "unsupported LoRA tensor dtype I32"), dtype_failure)
	if dtype_failure != "" {
		delete(dtype_failure, context.temp_allocator)
	}

	info = gguf.Tensor{type = .Q8_0, n_dims = 2, dims = {16, 2, 0, 0}}
	_, row_failure := lora_decode_tensor(nil, &info, context.temp_allocator)
	testing.expect(t, strings.contains(row_failure, "row is not a whole number of blocks"), row_failure)
	if row_failure != "" {
		delete(row_failure, context.temp_allocator)
	}
}

@(test)
test_lora_load_rejects_invalid_pair_contract :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-contract-*", context.temp_allocator)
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

	a_payload := lora_test_f16_payload([]f32{1, 0, 1, 0, 0, 1, 0, 1})
	b_payload := lora_test_f16_payload([]f32{1, 2, 3, 4, 5, 6})
	a := Lora_Test_Tensor{name = "blk.0.attn_q.weight.lora_a", dims = []u64{4, 2}, kind = .F16, payload = a_payload}
	b := Lora_Test_Tensor{name = "blk.0.attn_q.weight.lora_b", dims = []u64{2, 3}, kind = .F16, payload = b_payload}

	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a}, "missing one component")
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{b}, "missing one component")

	rank_mismatch := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_b",
		dims = []u64{3, 3},
		kind = .F16,
		payload = make([]u8, 18, context.temp_allocator),
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a, rank_mismatch}, "have shapes")

	a_wrong_cols := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_a",
		dims = []u64{3, 2},
		kind = .F16,
		payload = lora_test_f16_payload([]f32{1, 2, 3, 4, 5, 6}),
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a_wrong_cols, b}, "have shapes")

	b_wrong_rows := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_b",
		dims = []u64{2, 2},
		kind = .F16,
		payload = lora_test_f16_payload([]f32{1, 2, 3, 4}),
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a, b_wrong_rows}, "have shapes")

	a_rank_one := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_a",
		dims = []u64{8},
		kind = .F16,
		payload = a_payload,
	}
	b_rank_three := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_b",
		dims = []u64{2, 3, 1},
		kind = .F16,
		payload = b_payload,
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a_rank_one, b}, "rank-2 matrices")
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a, b_rank_three}, "rank-2 matrices")

	a_i32 := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_a",
		dims = []u64{4, 2},
		kind = .I32,
		payload = make([]u8, 32, context.temp_allocator),
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a_i32, b}, "unsupported LoRA tensor dtype I32")

	a_i8 := Lora_Test_Tensor{
		name = "blk.0.attn_q.weight.lora_a",
		dims = []u64{4, 2},
		kind = .I8,
		payload = make([]u8, 8, context.temp_allocator),
	}
	lora_test_expect_adapter_failure(t, dir, base, []Lora_Test_Tensor{a_i8, b}, "unsupported tensor type")

	base_1d := Lora_Test_Writer{}
	base_1d.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&base_1d, transmute([]u8)string("GGUF"))
	ltw_u32(&base_1d, 3)
	ltw_u64(&base_1d, 1)
	ltw_u64(&base_1d, 1)
	ltw_kv_string(&base_1d, "general.architecture", "lfm3")
	ltw_tensor(&base_1d, "blk.0.attn_q.weight", []u64{12}, .F32, 0)
	ltw_pad(&base_1d, 32)
	for _ in 0 ..< 12 {
		ltw_f32(&base_1d, 0)
	}
	base_1d_path, base_1d_ok := lora_test_write_file(t, dir, "base-1d.gguf", base_1d.data[:])
	if testing.expect(t, base_1d_ok) {
		base_1d_file, base_1d_err := gguf.open(base_1d_path, .Mmap, context.temp_allocator)
		if testing.expectf(t, base_1d_err == .None, "open 1D base: %v", base_1d_err) {
			lora_test_expect_adapter_failure(t, dir, base_1d_file, []Lora_Test_Tensor{a, b}, "not a matrix")
			gguf.close(base_1d_file)
		}
	}
}

@(test)
test_lora_collect_builds_rejects_duplicate_empty_and_unsupported_pairs :: proc(t: ^testing.T) {
	a := gguf.Tensor{name = "blk.0.attn_q.weight.lora_a"}
	b := gguf.Tensor{name = "blk.0.attn_q.weight.lora_b"}
	unsupported := gguf.Tensor{name = "blk.0.attn_q.weight"}

	lora_test_collect_failure(t, []gguf.Tensor{a, a}, "duplicate component")
	lora_test_collect_failure(t, []gguf.Tensor{a, b, b}, "duplicate component")
	lora_test_collect_failure(t, []gguf.Tensor{}, "no tensor pairs")
	lora_test_collect_failure(t, []gguf.Tensor{unsupported}, "unsupported suffix")
}

@(test)
test_qwen4_router_applies_lora_on_stored_path :: proc(t: ^testing.T) {
	words: [12]u16
	target := "blk.0.ffn_gate_inp.weight"
	info: gguf.Tensor
	info.name = target
	block := Qwen4_Block_Weights {
		ffn_gate_inp = Tensor_View {
			info  = &info,
			data  = mem.slice_to_bytes(words[:]),
			dtype = .F16,
			rows  = 3,
			cols  = 4,
		},
	}
	input := [4]f32{1, 0, 0, 0}
	logits: [3]f32
	weights: Qwen4_Weights
	testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, nil, nil))
	testing.expect_value(t, logits, [3]f32{0, 0, 0})

	adapter := LoRA_Adapter{user_scale = 1}
	adapter.pairs = make(map[string]LoRA_Pair, context.temp_allocator)
	defer delete(adapter.pairs)
	adapter.pairs[target] = LoRA_Pair {
		name  = target,
		rank  = 1,
		cols  = 4,
		rows  = 3,
		scale = 1,
		a     = []f32{1, 0, 0, 0},
		b     = []f32{1, 2, 3},
	}
	weights.lora = &adapter
	testing.expect(t, qwen4_router_logits(&weights, logits[:], &block, input[:], 1, nil, nil))
	testing.expect_value(t, logits, [3]f32{1, 2, 3})
}

@(test)
test_lora_load_rejects_qwen4_mtp_block_adapter :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-mtp-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	base_path, base_ok := lora_test_write_qwen4_base(t, dir, "blk.40.nextn.enorm.weight")
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open Qwen4 base: %v", open_err) {
		return
	}
	defer gguf.close(base)
	adapter_path, adapter_ok := lora_test_write_adapter(t, dir, "qwen4", "blk.40.nextn.enorm.weight", 4)
	if !adapter_ok {
		return
	}
	adapter, failure := lora_load(adapter_path, base, context.temp_allocator)
	testing.expect(t, adapter == nil, "MTP norm adapter must be rejected")
	testing.expectf(t, strings.contains(failure, "norm parameter"), "failure %q", failure)
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}

@(test)
test_lora_load_accepts_qwen4_router_target :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-qwen4-router-*", context.temp_allocator)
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
	adapter_path, adapter_ok := lora_test_write_adapter(t, dir, "qwen4", "blk.0.ffn_gate_inp.weight", 4)
	if !adapter_ok {
		return
	}
	adapter, failure := lora_load(adapter_path, base, context.temp_allocator)
	if !testing.expectf(t, adapter != nil && failure == "", "router adapter must load: %s", failure) {
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
		return
	}
	defer lora_destroy(adapter)
	pair, found := adapter.pairs["blk.0.ffn_gate_inp.weight"]
	testing.expect(t, found, "router adapter pair must be present")
	testing.expect_value(t, pair.rank, 2)
	testing.expect_value(t, pair.rows, 3)
	testing.expect_value(t, pair.cols, 4)
	testing.expect_value(t, pair.scale, f32(2))
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}
