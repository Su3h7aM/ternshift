package model

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// Synthetic Vulkan LoRA parity tests. The adapter is built directly instead of
// from a GGUF fixture so every supported LFM3 projection, operand dtype and
// batch shape can be exercised against the CPU LoRA path.

@(private)
LFM3_Vk_LoRA_Test_Names :: struct {
	infos: [128]gguf.Tensor,
	bufs:  [128][64]u8,
	count: int,
}

@(private)
lfm3_vk_lora_test_name :: proc(
	names: ^LFM3_Vk_LoRA_Test_Names,
	view: ^Tensor_View,
	layer: int,
	suffix: string,
) {
	index := names.count
	names.count += 1
	ensure(index < len(names.infos), "LoRA test name table is full")
	name := fmt.bprintf(names.bufs[index][:], "%s", suffix) if layer < 0 else
		fmt.bprintf(names.bufs[index][:], "blk.%d.%s", layer, suffix)
	names.infos[index].name = name
	view.info = &names.infos[index]
}

@(private)
lfm3_vk_lora_test_bind_names :: proc(names: ^LFM3_Vk_LoRA_Test_Names, m: ^Synthetic_Model) {
	names^ = {}
	lfm3_vk_lora_test_name(names, &m.weights.output, -1, "output.weight")
	for &layer, index in m.weights.layers {
		lfm3_vk_lora_test_name(names, &layer.ffn_gate, index, "ffn_gate.weight")
		lfm3_vk_lora_test_name(names, &layer.ffn_up, index, "ffn_up.weight")
		lfm3_vk_lora_test_name(names, &layer.ffn_down, index, "ffn_down.weight")
		switch layer.kind {
		case .ShortConv:
			lfm3_vk_lora_test_name(names, &layer.shortconv_in_proj, index, "shortconv.in_proj.weight")
			lfm3_vk_lora_test_name(names, &layer.shortconv_out_proj, index, "shortconv.out_proj.weight")
		case .Full_Attn, .SWA_Attn:
			lfm3_vk_lora_test_name(names, &layer.attn_q, index, "attn_q.weight")
			lfm3_vk_lora_test_name(names, &layer.attn_k, index, "attn_k.weight")
			lfm3_vk_lora_test_name(names, &layer.attn_v, index, "attn_v.weight")
			lfm3_vk_lora_test_name(names, &layer.attn_gate, index, "attn_gate.weight")
			lfm3_vk_lora_test_name(names, &layer.attn_output, index, "attn_output.weight")
		}
	}
}

@(private)
LFM3_Vk_LoRA_Test_Adapter :: struct {
	adapter: LoRA_Adapter,
	raws:    [dynamic][]u8,
}

@(private)
lfm3_vk_lora_test_init_adapter :: proc(ta: ^LFM3_Vk_LoRA_Test_Adapter) {
	ta^ = {}
	ta.adapter = LoRA_Adapter{user_scale = 0.75}
	ta.adapter.pairs = make(map[string]LoRA_Pair, allocator = context.allocator)
	ta.raws = make([dynamic][]u8, 0, 16, context.allocator)
}

@(private)
lfm3_vk_lora_test_encode :: proc(
	ta: ^LFM3_Vk_LoRA_Test_Adapter,
	values: []f32,
	dtype: tensor.DType,
	seed: u32,
) -> (
	decoded: []f32,
	raw: []u8,
) {
	decoded = make([]f32, len(values))
	#partial switch dtype {
	case .F32:
		copy(decoded, values)
		raw = make([]u8, len(values) * size_of(f32))
		for value, index in decoded {
			word := transmute(u32)value
			raw[index * 4 + 0] = u8(word)
			raw[index * 4 + 1] = u8(word >> 8)
			raw[index * 4 + 2] = u8(word >> 16)
			raw[index * 4 + 3] = u8(word >> 24)
		}
	case .F16:
		raw = make([]u8, len(values) * size_of(u16))
		for value, index in values {
			word := quant.f32_to_f16(value)
			raw[index * 2 + 0] = u8(word)
			raw[index * 2 + 1] = u8(word >> 8)
			decoded[index] = quant.f16_to_f32(word)
		}
	case .BF16:
		raw = make([]u8, len(values) * size_of(u16))
		for value, index in values {
			word := quant.f32_to_bf16(value)
			raw[index * 2 + 0] = u8(word)
			raw[index * 2 + 1] = u8(word >> 8)
			decoded[index] = quant.bf16_to_f32(word)
		}
	case .Q8_0:
		ensure(len(values)%quant.QK8_0 == 0, "Q8_0 LoRA test fixture needs whole blocks")
		blocks := make([]quant.Block_Q8_0, len(values)/quant.QK8_0)
		defer delete(blocks)
		quant.quantize_row_q8_0(values, blocks)
		raw = make([]u8, len(blocks)*size_of(quant.Block_Q8_0))
		for block, index in blocks {
			bytes := transmute([size_of(quant.Block_Q8_0)]u8)block
			copy(raw[index*size_of(quant.Block_Q8_0):][:size_of(quant.Block_Q8_0)], bytes[:])
		}
		quant.dequantize_row_q8_0(blocks, decoded)
	case .Q4_K:
		ensure(len(values)%quant.QK_K == 0, "Q4_K LoRA test fixture needs whole blocks")
		blocks := make([]quant.Block_Q4_K, len(values)/quant.QK_K)
		defer delete(blocks)
		lfm3_vk_lora_test_fill_q4_k_blocks(blocks, seed)
		raw = make([]u8, len(blocks)*size_of(quant.Block_Q4_K))
		for block, index in blocks {
			bytes := transmute([size_of(quant.Block_Q4_K)]u8)block
			copy(raw[index*size_of(quant.Block_Q4_K):][:size_of(quant.Block_Q4_K)], bytes[:])
		}
		quant.dequantize_row_q4_k(blocks, decoded)
	case:
		panic("unsupported LoRA test dtype")
	}
	append(&ta.raws, raw)
	return decoded, raw
}

@(private)
lfm3_vk_lora_test_fill_q4_k_blocks :: proc(blocks: []quant.Block_Q4_K, seed: u32) {
	for &block, block_index in blocks {
		d := f32(0.00025 + f32((block_index + int(seed))%5)*0.00004)
		block.d = quant.f32_to_f16(d)
		// Keep the mixed-scale blocks near zero mean so full-graph parity
		// checks exercise the same update magnitude as the F16 fixtures.
		block.dmin = quant.f32_to_f16(d * 8.15)
		scales := [8]u8{2, 5, 8, 11, 14, 17, 20, 23}
		mins := [8]u8{1, 4, 7, 10, 13, 16, 19, 22}
		block.scales = lora_test_pack_q4_k_scales(scales, mins)
		for &value, index in block.qs {
			value = u8((index*37 + block_index*13 + int(seed)*17 + 7) & 0xff)
		}
	}
}

@(private)
lfm3_vk_lora_test_add_pair :: proc(
	ta: ^LFM3_Vk_LoRA_Test_Adapter,
	layer: int,
	suffix: string,
	rank, rows, cols: int,
	scale: f32,
	seed: u32,
	a_dtype, b_dtype: tensor.DType,
) {
	a_values := make([]f32, rank * cols, context.temp_allocator)
	b_values := make([]f32, rows * rank, context.temp_allocator)
	forward_test_fill(a_values, seed)
	forward_test_fill(b_values, seed + 97)
	for &value in a_values {
		value *= 0.08
	}
	for &value in b_values {
		value *= 0.08
	}
	a, a_raw := lfm3_vk_lora_test_encode(ta, a_values, a_dtype, seed)
	b, b_raw := lfm3_vk_lora_test_encode(ta, b_values, b_dtype, seed + 97)
	key := fmt.aprintf("%s", suffix, allocator = context.allocator) if layer < 0 else
		fmt.aprintf("blk.%d.%s", layer, suffix, allocator = context.allocator)
	ta.adapter.pairs[key] = LoRA_Pair{
		name    = key,
		rank    = rank,
		cols    = cols,
		rows    = rows,
		scale   = scale,
		a       = a,
		b       = b,
		a_dtype = a_dtype,
		b_dtype = b_dtype,
		a_raw   = a_raw,
		b_raw   = b_raw,
	}
}

@(private)
lfm3_vk_lora_test_destroy_adapter :: proc(ta: ^LFM3_Vk_LoRA_Test_Adapter) {
	for key, pair in ta.adapter.pairs {
		delete(key, context.allocator)
		delete(pair.a)
		delete(pair.b)
	}
	delete(ta.adapter.pairs)
	for raw in ta.raws {
		delete(raw)
	}
	delete(ta.raws)
	ta^ = {}
}

@(private)
lfm3_vk_lora_test_build :: proc(
	ta: ^LFM3_Vk_LoRA_Test_Adapter,
	include_attn, include_ffn, include_shortconv, include_output: bool,
	a_dtype, b_dtype: tensor.DType,
	seed: u32,
	rank := 4,
) {
	lfm3_vk_lora_test_init_adapter(ta)
	emb := SYNTHETIC_EMBEDDING
	ff := SYNTHETIC_FF
	heads := SYNTHETIC_HEADS
	kv_heads := SYNTHETIC_KV_HEADS
	head_dim := SYNTHETIC_HEAD_DIM
	query_dim := heads * head_dim
	kv_dim := kv_heads * head_dim
	counter := seed
	for layer in 0 ..< 3 {
		if include_ffn {
			lfm3_vk_lora_test_add_pair(ta, layer, "ffn_gate.weight", rank, ff, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "ffn_up.weight", rank, ff, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "ffn_down.weight", rank, emb, ff, 1.5, counter, a_dtype, b_dtype)
			counter += 3
		}
		if include_shortconv && layer == 0 {
			lfm3_vk_lora_test_add_pair(ta, layer, "shortconv.in_proj.weight", rank, 3 * emb, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "shortconv.out_proj.weight", rank, emb, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
		}
		if include_attn && layer > 0 {
			lfm3_vk_lora_test_add_pair(ta, layer, "attn_q.weight", rank, query_dim, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "attn_k.weight", rank, kv_dim, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "attn_v.weight", rank, kv_dim, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "attn_gate.weight", rank, heads, emb, 1.5, counter, a_dtype, b_dtype)
			counter += 3
			lfm3_vk_lora_test_add_pair(ta, layer, "attn_output.weight", rank, emb, query_dim, 1.5, counter, a_dtype, b_dtype)
			counter += 3
		}
	}
	if include_output {
		lfm3_vk_lora_test_add_pair(ta, -1, "output.weight", rank, SYNTHETIC_VOCAB, emb, 1.5, counter, a_dtype, b_dtype)
	}
}

@(private)
lfm3_vk_lora_test_download_weight_buffer :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	label: string,
) -> (bytes: []u8, ok: bool) {
	bytes = make([]u8, int(ex.weight_buffer.size))
	if err := vk.download_bytes(&ex.ctx, &ex.weight_buffer, bytes); err != .None {
		testing.expectf(t, false, "%s: download base weight buffer: %s", label, vk.vk_error_string(err))
		delete(bytes)
		return nil, false
	}
	return bytes, true
}

@(private)
lfm3_vk_lora_test_compare :: proc(
	t: ^testing.T,
	m: ^Synthetic_Model,
	ex: ^LFM3_Vk_Executor,
	adapter: ^LoRA_Adapter,
	tokens: []i32,
	label: string,
) -> bool {
	m.weights.lora = adapter
	lfm3_state_reset(&m.state_a)
	want := lfm3_forward_batch(&m.weights, &m.state_a, &m.scratch, &m.pool, tokens, 0, true)
	ids := make([]u32, len(tokens), context.temp_allocator)
	for token, index in tokens {
		ids[index] = u32(token)
	}
	if err := lfm3_vk_reset(ex); err != .None {
		testing.expectf(t, false, "%s: Vulkan reset: %s", label, lfm3_vk_error_string(err))
		return false
	}
	got, err := lfm3_vk_forward_batch(ex, ids, 0, true)
	if !testing.expectf(t, err == .None, "%s: Vulkan forward: %s", label, lfm3_vk_error_string(err)) {
		return false
	}
	cosine := forward_test_cosine(got, want[:SYNTHETIC_VOCAB])
	worst := lfm3_vk_parity_test_worst(got, want[:SYNTHETIC_VOCAB])
	testing.expectf(
		t,
		cosine >= 0.99995 && worst <= 5e-3,
		"%s: logits cosine %v worst %v",
		label,
		cosine,
		worst,
	)
	return cosine >= 0.99995 && worst <= 5e-3
}

@(private)
lfm3_vk_lora_test_set :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	adapter: ^LoRA_Adapter,
	label: string,
) -> bool {
	failure := lfm3_vk_set_lora(ex, adapter, context.allocator)
	if failure != "" {
		testing.expectf(t, false, "%s: set LoRA: %s", label, failure)
		delete(failure, context.allocator)
		return false
	}
	return true
}

// Attention, FFN and ShortConv adapters are each checked on the single-token
// decode path, using mixed F32/F16/BF16 operand dtypes so every linked LoRA
// delta variant and both fused-shortcut disables are exercised.
@(test)
test_lfm3_vk_lora_decode_targets_parity :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)
	tokens := SYNTHETIC_TOKENS[:1]

	attention: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&attention, true, false, false, false, .F16, .BF16, 11)
	defer lfm3_vk_lora_test_destroy_adapter(&attention)
	if lfm3_vk_lora_test_set(t, &ex, &attention.adapter, "attention") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &attention.adapter, tokens, "attention decode")
	}

	ffn: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&ffn, false, true, false, false, .BF16, .F16, 29)
	defer lfm3_vk_lora_test_destroy_adapter(&ffn)
	if lfm3_vk_lora_test_set(t, &ex, &ffn.adapter, "ffn") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &ffn.adapter, tokens, "FFN decode")
	}

	shortconv: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&shortconv, false, false, true, false, .F32, .F32, 47)
	defer lfm3_vk_lora_test_destroy_adapter(&shortconv)
	if lfm3_vk_lora_test_set(t, &ex, &shortconv.adapter, "shortconv") {
		testing.expect(t, ex.pipes.in_proj_conv_lora[int(vk.LoRA_Delta_Format.F32)].pipeline != 0, "missing F32 fused conv LoRA pipeline")
		lfm3_vk_lora_test_compare(t, &m, &ex, &shortconv.adapter, tokens, "ShortConv decode")
	}
}

// A combined adapter over every supported LFM3 target, including the LM head,
// is checked on the tiled multi-token prefill path against the CPU forward.
@(test)
test_lfm3_vk_lora_prefill_parity :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)

	combined: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&combined, true, true, true, true, .BF16, .F32, 71)
	defer lfm3_vk_lora_test_destroy_adapter(&combined)
	if lfm3_vk_lora_test_set(t, &ex, &combined.adapter, "combined") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &combined.adapter, SYNTHETIC_TOKENS[:], "combined prefill")
	}
}

// Quantized LFM3 adapters cover every runtime projection and both the
// single-token decode fused paths and the batched prefill path. The synthetic
// base weights are Q4_K, so the fused gate/up and ShortConv in_proj kernels are
// selected whenever their B pipeline is present.
@(test)
test_lfm3_vk_lora_quantized_decode_prefill_parity :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)
	tokens := SYNTHETIC_TOKENS[:1]
	testing.expect(
		t,
		ex.layers[0].has_fused_in_proj_conv && ex.layers[0].has_fused_gate_up,
		"synthetic fixture must exercise the fused decode paths",
	)

	q4_f16: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&q4_f16, true, true, true, true, .Q4_K, .F16, 101, 32)
	defer lfm3_vk_lora_test_destroy_adapter(&q4_f16)
	if lfm3_vk_lora_test_set(t, &ex, &q4_f16.adapter, "Q4_K A / F16 B") {
		testing.expect(t, ex.pipes.lora_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing Q4_K A pipeline")
		testing.expect(t, ex.pipes.lora_a_multi[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing batched Q4_K A pipeline")
		testing.expect(t, ex.pipes.lora_b[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 B pipeline")
		testing.expect(t, ex.pipes.lora_b_multi[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing batched F16 B pipeline")
		testing.expect(t, ex.pipes.gate_up_lora[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 fused gate/up LoRA pipeline")
		testing.expect(t, ex.pipes.in_proj_conv_lora[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 fused ShortConv LoRA pipeline")
		lfm3_vk_lora_test_compare(t, &m, &ex, &q4_f16.adapter, tokens, "Q4_K A / F16 B decode")
		lfm3_vk_lora_test_compare(
			t, &m, &ex, &q4_f16.adapter, SYNTHETIC_TOKENS[:], "Q4_K A / F16 B prefill",
		)
	}

	f16_q4: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&f16_q4, true, true, true, true, .F16, .Q4_K, 103, 256)
	defer lfm3_vk_lora_test_destroy_adapter(&f16_q4)
	if lfm3_vk_lora_test_set(t, &ex, &f16_q4.adapter, "F16 A / Q4_K B") {
		testing.expect(t, ex.pipes.lora_a[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 A pipeline")
		testing.expect(t, ex.pipes.lora_b[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing Q4_K B pipeline")
		testing.expect(t, ex.pipes.lora_b_multi[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing batched Q4_K B pipeline")
		testing.expect(t, ex.pipes.gate_up_lora[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing Q4_K fused gate/up LoRA pipeline")
		testing.expect(t, ex.pipes.in_proj_conv_lora[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0, "missing Q4_K fused ShortConv LoRA pipeline")
		lfm3_vk_lora_test_compare(t, &m, &ex, &f16_q4.adapter, tokens, "F16 A / Q4_K B decode")
		lfm3_vk_lora_test_compare(
			t, &m, &ex, &f16_q4.adapter, SYNTHETIC_TOKENS[:4], "F16 A / Q4_K B prefill",
		)
	}

	q8_q8: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&q8_q8, true, true, true, true, .Q8_0, .Q8_0, 107, 32)
	defer lfm3_vk_lora_test_destroy_adapter(&q8_q8)
	if lfm3_vk_lora_test_set(t, &ex, &q8_q8.adapter, "Q8_0 A / Q8_0 B") {
		testing.expect(t, ex.pipes.lora_a[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing Q8_0 A pipeline")
		testing.expect(t, ex.pipes.lora_a_multi[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing batched Q8_0 A pipeline")
		testing.expect(t, ex.pipes.lora_b[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing Q8_0 B pipeline")
		testing.expect(t, ex.pipes.lora_b_multi[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing batched Q8_0 B pipeline")
		testing.expect(t, ex.pipes.gate_up_lora[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing Q8_0 fused gate/up LoRA pipeline")
		testing.expect(t, ex.pipes.in_proj_conv_lora[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0, "missing Q8_0 fused ShortConv LoRA pipeline")
		lfm3_vk_lora_test_compare(t, &m, &ex, &q8_q8.adapter, tokens, "Q8_0 A / Q8_0 B decode")
		lfm3_vk_lora_test_compare(
			t, &m, &ex, &q8_q8.adapter, SYNTHETIC_TOKENS[:], "Q8_0 A / Q8_0 B prefill",
		)
	}
}

// Zero-scale quantized adapters are no-ops, failed swaps leave the active
// quantized adapter intact, and swaps/unloads never touch the uploaded base
// weight arena.
@(test)
test_lfm3_vk_lora_quantized_zero_scale_swap_and_base_bytes :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)
	tokens := SYNTHETIC_TOKENS[:1]

	base_bytes, base_ok := lfm3_vk_lora_test_download_weight_buffer(t, &ex, "initial")
	defer delete(base_bytes)

	q8: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&q8, true, true, true, true, .Q8_0, .Q8_0, 111, 32)
	defer lfm3_vk_lora_test_destroy_adapter(&q8)
	if lfm3_vk_lora_test_set(t, &ex, &q8.adapter, "Q8_0 active") {
		ex.lora.user_scale = 0
		lfm3_vk_lora_test_compare(t, &m, &ex, nil, tokens, "Q8_0 zero-scale decode")
		ex.lora.user_scale = q8.adapter.user_scale
		lfm3_vk_lora_test_compare(t, &m, &ex, &q8.adapter, tokens, "Q8_0 active decode")

		zero_scale := q8.adapter.user_scale
		q8.adapter.user_scale = 0
		failure := lfm3_vk_set_lora(&ex, &q8.adapter, context.allocator)
		q8.adapter.user_scale = zero_scale
		testing.expect(t, failure != "", "zero adapter user scale must be rejected")
		if failure != "" {
			testing.expect(t, strings.contains(failure, "positive"), failure)
			delete(failure, context.allocator)
		}
		lfm3_vk_lora_test_compare(t, &m, &ex, &q8.adapter, tokens, "Q8_0 after zero-scale rejection")
	}

	unsupported_dtype: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&unsupported_dtype)
	defer lfm3_vk_lora_test_destroy_adapter(&unsupported_dtype)
	lfm3_vk_lora_test_add_pair(
		&unsupported_dtype, 1, "ffn_down.weight", 8, SYNTHETIC_EMBEDDING, SYNTHETIC_FF,
		1.0, 113, .F16, .F16,
	)
	unsupported_key :: "blk.1.ffn_down.weight"
	unsupported_pair := unsupported_dtype.adapter.pairs[unsupported_key]
	unsupported_pair.a_dtype = .Q4_0
	unsupported_dtype.adapter.pairs[unsupported_key] = unsupported_pair
	ex.recorded_slot = 4
	ex.recorded_verify_width = 2
	failure := lfm3_vk_set_lora(&ex, &unsupported_dtype.adapter, context.allocator)
	testing.expect(t, failure != "", "unsupported quantized operand dtype must be rejected")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "unsupported"), failure)
		testing.expect(t, strings.contains(failure, "Q4_0"), failure)
		delete(failure, context.allocator)
	}
	testing.expect_value(t, ex.recorded_slot, 4)
	testing.expect_value(t, ex.recorded_verify_width, 2)
	lfm3_vk_lora_test_compare(t, &m, &ex, &q8.adapter, tokens, "Q8_0 after unsupported dtype swap")

	bad_block: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&bad_block)
	defer lfm3_vk_lora_test_destroy_adapter(&bad_block)
	lfm3_vk_lora_test_add_pair(
		&bad_block, 1, "ffn_down.weight", 4, SYNTHETIC_EMBEDDING, SYNTHETIC_FF,
		1.0, 127, .F16, .Q8_0,
	)
	failure = lfm3_vk_set_lora(&ex, &bad_block.adapter, context.allocator)
	testing.expect(t, failure != "", "non-block-aligned Q8_0 B rows must be rejected")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "whole Q8_0 blocks"), failure)
		delete(failure, context.allocator)
	}
	lfm3_vk_lora_test_compare(t, &m, &ex, &q8.adapter, tokens, "Q8_0 after bad-block swap")

	q4_f16: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&q4_f16, true, true, true, true, .Q4_K, .F16, 129, 32)
	defer lfm3_vk_lora_test_destroy_adapter(&q4_f16)
	if lfm3_vk_lora_test_set(t, &ex, &q4_f16.adapter, "Q4_K/F16 after Q8_0") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &q4_f16.adapter, tokens, "Q4_K/F16 after Q8_0 decode")
		failure = lfm3_vk_set_lora(&ex, &unsupported_dtype.adapter, context.allocator)
		testing.expect(t, failure != "", "second unsupported swap must be rejected")
		if failure != "" {
			delete(failure, context.allocator)
		}
		lfm3_vk_lora_test_compare(
			t, &m, &ex, &q4_f16.adapter, tokens, "Q4_K/F16 after rejected swap",
		)
	}

	if !lfm3_vk_lora_test_set(t, &ex, nil, "clear") {
		return
	}
	lfm3_vk_lora_test_compare(t, &m, &ex, nil, tokens, "base after quantized clear")

	if base_ok {
		after_bytes, after_ok := lfm3_vk_lora_test_download_weight_buffer(t, &ex, "final")
		if after_ok {
			defer delete(after_bytes)
			testing.expect(t, slice.equal(base_bytes, after_bytes), "LoRA swaps modified the uploaded base weight bytes")
		}
	}
}

// Unsupported target mappings and shape mismatches fail explicitly, keep the
// previously active adapter intact, and unloading restores the base forward.
@(test)
test_lfm3_vk_lora_rejects_unsupported_and_clears :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)

	active: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&active, true, false, false, false, .F16, .F16, 13)
	defer lfm3_vk_lora_test_destroy_adapter(&active)
	if !lfm3_vk_lora_test_set(t, &ex, &active.adapter, "active") {
		return
	}
	tokens := SYNTHETIC_TOKENS[:1]
	lfm3_vk_lora_test_compare(t, &m, &ex, &active.adapter, tokens, "active decode")

	unsupported: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&unsupported)
	defer lfm3_vk_lora_test_destroy_adapter(&unsupported)
	lfm3_vk_lora_test_add_pair(
		&unsupported, 0, "ffn_wut.weight", 1, SYNTHETIC_FF, SYNTHETIC_EMBEDDING, 1, 5, .F32, .F32,
	)
	ex.recorded_slot = 0
	ex.recorded_verify_width = 2
	failure := lfm3_vk_set_lora(&ex, &unsupported.adapter, context.allocator)
	testing.expect(t, failure != "", "unsupported LFM3 target must be rejected")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "unsupported"), failure)
		delete(failure, context.allocator)
	}
	testing.expect_value(t, ex.recorded_slot, 0)
	testing.expect_value(t, ex.recorded_verify_width, 2)

	mismatch: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&mismatch)
	defer lfm3_vk_lora_test_destroy_adapter(&mismatch)
	lfm3_vk_lora_test_add_pair(
		&mismatch, 1, "attn_q.weight", 1, SYNTHETIC_HEADS * SYNTHETIC_HEAD_DIM + 1, SYNTHETIC_EMBEDDING,
		1, 5, .F32, .F32,
	)
	failure = lfm3_vk_set_lora(&ex, &mismatch.adapter, context.allocator)
	testing.expect(t, failure != "", "mismatched LFM3 target shape must be rejected")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "shape"), failure)
		delete(failure, context.allocator)
	}
	testing.expect_value(t, ex.recorded_slot, 0)
	testing.expect_value(t, ex.recorded_verify_width, 2)

	// Failed swaps leave the old adapter installed.
	lfm3_vk_lora_test_compare(t, &m, &ex, &active.adapter, tokens, "active decode after failed swaps")

	// Clearing restores the untouched base model.
	if !lfm3_vk_lora_test_set(t, &ex, nil, "clear") {
		return
	}
	testing.expect(t, !lfm3_vk_lora_active(&ex), "clearing must drop the active adapter")
	m.weights.lora = nil
	lfm3_vk_lora_test_compare(t, &m, &ex, nil, tokens, "base decode after clear")
}

// Invalid activation views and high-rank/large-prefill adapters fail through
// the executor error path instead of terminating the process, and leave the
// previously active adapter runtime intact.
@(test)
test_lfm3_vk_lora_rejects_insufficient_views_and_high_rank_prefill :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)

	active: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&active, true, false, false, false, .F16, .F16, 13)
	defer lfm3_vk_lora_test_destroy_adapter(&active)
	if !lfm3_vk_lora_test_set(t, &ex, &active.adapter, "active") {
		return
	}
	tokens := SYNTHETIC_TOKENS[:1]
	lfm3_vk_lora_test_compare(t, &m, &ex, &active.adapter, tokens, "active decode")

	key := "blk.1.attn_q.weight"
	pair, found := ex.lora.pairs[key]
	testing.expect(t, found, "active adapter must contain the attention projection")
	if !found {
		return
	}
	command, cmd_err := lfm3_vk_cmd_begin(&ex)
	if !testing.expectf(t, cmd_err == .None, "begin command: %s", lfm3_vk_error_string(cmd_err)) {
		return
	}
	bad_stride := lfm3_vk_apply_lora_buffers(
		&ex, &command, key,
		&ex.act_buffer, ex.acts.h.offset, pair.cols - 1,
		&ex.act_buffer, ex.acts.q.offset, pair.rows,
		2,
	)
	testing.expect_value(t, bad_stride, LFM3_Vk_Error.Invalid_Argument)
	bad_range := lfm3_vk_apply_lora_buffers(
		&ex, &command, key,
		&ex.act_buffer, ex.acts.h.offset, pair.cols,
		&ex.act_buffer, ex.act_buffer.size - size_of(f32), pair.rows,
		2,
	)
	testing.expect_value(t, bad_range, LFM3_Vk_Error.Invalid_Argument)
	bad_offset := lfm3_vk_apply_lora_buffers(
		&ex, &command, key,
		&ex.act_buffer, u64(max(u32)) + size_of(f32), pair.cols,
		&ex.act_buffer, ex.acts.q.offset, pair.rows,
		2,
	)
	testing.expect_value(t, bad_offset, LFM3_Vk_Error.Invalid_Argument)
	bad_tokens := lfm3_vk_apply_lora_buffers(
		&ex, &command, key,
		&ex.act_buffer, ex.acts.h.offset, pair.cols,
		&ex.act_buffer, ex.acts.q.offset, pair.rows,
		ex.lora.tmp_tokens + 1,
	)
	testing.expect_value(t, bad_tokens, LFM3_Vk_Error.Invalid_Argument)
	if discard_err := lfm3_vk_discard_recording(&ex); discard_err != .None {
		testing.expectf(t, false, "discard recording: %s", lfm3_vk_error_string(discard_err))
	}
	lfm3_vk_lora_test_compare(t, &m, &ex, &active.adapter, tokens, "active decode after invalid views")

	high_rank: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&high_rank)
	defer lfm3_vk_lora_test_destroy_adapter(&high_rank)
	lfm3_vk_lora_test_add_pair(
		&high_rank, 0, "ffn_gate.weight", 512, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1, 5, .F16, .F16,
	)
	saved_max_batch := ex.max_batch
	ex.max_batch = 1 << 22
	failure := lfm3_vk_set_lora(&ex, &high_rank.adapter, context.allocator)
	ex.max_batch = saved_max_batch
	testing.expect(t, failure != "", "high-rank large-prefill adapter must be rejected")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "overflow"), failure)
		delete(failure, context.allocator)
	}
	lfm3_vk_lora_test_compare(t, &m, &ex, &active.adapter, tokens, "active decode after rejected high-rank adapter")
}

// The fused gate/up B path covers rank-32 adapters, one-sided adapters, and
// falls back to the general A/B path when the two projections disagree on
// operand dtype.
@(test)
test_lfm3_vk_lora_gate_up_fused_variants :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)
	tokens := SYNTHETIC_TOKENS[:1]

	both: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&both)
	defer lfm3_vk_lora_test_destroy_adapter(&both)
	lfm3_vk_lora_test_add_pair(
		&both, 0, "ffn_gate.weight", 32, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 71, .F16, .F16,
	)
	lfm3_vk_lora_test_add_pair(
		&both, 0, "ffn_up.weight", 32, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 73, .F16, .F16,
	)
	if lfm3_vk_lora_test_set(t, &ex, &both.adapter, "gate/up rank 32") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &both.adapter, tokens, "gate/up rank 32 decode")
	}

	mixed: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&mixed)
	defer lfm3_vk_lora_test_destroy_adapter(&mixed)
	lfm3_vk_lora_test_add_pair(
		&mixed, 0, "ffn_gate.weight", 8, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 79, .BF16, .F16,
	)
	lfm3_vk_lora_test_add_pair(
		&mixed, 0, "ffn_up.weight", 8, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 83, .BF16, .BF16,
	)
	if lfm3_vk_lora_test_set(t, &ex, &mixed.adapter, "gate/up mixed dtype") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &mixed.adapter, tokens, "gate/up mixed dtype decode")
	}

	gate_only: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&gate_only)
	defer lfm3_vk_lora_test_destroy_adapter(&gate_only)
	lfm3_vk_lora_test_add_pair(
		&gate_only, 0, "ffn_gate.weight", 8, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 89, .F16, .F16,
	)
	if lfm3_vk_lora_test_set(t, &ex, &gate_only.adapter, "gate only") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &gate_only.adapter, tokens, "gate only decode")
	}

	up_only: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&up_only)
	defer lfm3_vk_lora_test_destroy_adapter(&up_only)
	lfm3_vk_lora_test_add_pair(
		&up_only, 0, "ffn_up.weight", 8, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 97, .F16, .BF16,
	)
	if lfm3_vk_lora_test_set(t, &ex, &up_only.adapter, "up only") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &up_only.adapter, tokens, "up only decode")
	}
}

// The fused ShortConv in_proj-B path covers dense and quantized adapter operands,
// while higher-rank adapters fall back to the general stage without changing
// parity.
@(test)
test_lfm3_vk_lora_in_proj_fused :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)
	tokens := SYNTHETIC_TOKENS[:1]

	bf16_shortconv: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_build(&bf16_shortconv, false, false, true, false, .BF16, .BF16, 43)
	defer lfm3_vk_lora_test_destroy_adapter(&bf16_shortconv)
	if lfm3_vk_lora_test_set(t, &ex, &bf16_shortconv.adapter, "shortconv bf16") {
		testing.expect(t, ex.pipes.in_proj_conv_lora[2].pipeline != 0, "missing BF16 fused conv LoRA pipeline")
		lfm3_vk_lora_test_compare(t, &m, &ex, &bf16_shortconv.adapter, tokens, "shortconv bf16 decode")
	}

	high_rank: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&high_rank)
	defer lfm3_vk_lora_test_destroy_adapter(&high_rank)
	lfm3_vk_lora_test_add_pair(
		&high_rank, 0, "ffn_down.weight", 300, SYNTHETIC_EMBEDDING, SYNTHETIC_FF,
		1.5, 47, .F16, .F16,
	)
	if lfm3_vk_lora_test_set(t, &ex, &high_rank.adapter, "high-rank ffn_down") {
		lfm3_vk_lora_test_compare(t, &m, &ex, &high_rank.adapter, tokens, "high-rank ffn_down decode")
	}
}

@(test)
test_lfm3_vk_lora_quantized_operand_validation :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	supported := [?]tensor.DType{.F32, .F16, .BF16, .Q4_K, .Q8_0}
	for dtype in supported {
		_, ok := lfm3_vk_lora_format(dtype)
		testing.expectf(t, ok, "LFM3 Vulkan must accept operand dtype %v", dtype)
	}
	for dtype in ([]tensor.DType{.Q4_0, .Q5_K, .Q6_K}) {
		_, ok := lfm3_vk_lora_format(dtype)
		testing.expectf(t, !ok, "LFM3 Vulkan must reject operand dtype %v", dtype)
	}
	q4_format, q4_ok := lfm3_vk_lora_format(.Q4_K)
	q8_format, q8_ok := lfm3_vk_lora_format(.Q8_0)
	testing.expect(t, q4_ok && q4_format == .Q4_K)
	testing.expect(t, q8_ok && q8_format == .Q8_0)
	testing.expect_value(t, lfm3_vk_lora_bytes(.Q4_K, quant.QK_K), size_of(quant.Block_Q4_K))
	testing.expect_value(t, lfm3_vk_lora_bytes(.Q8_0, quant.QK8_0), quant.Q8_0_GPU_BLOCK_BYTES)

	adapter: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&adapter)
	defer lfm3_vk_lora_test_destroy_adapter(&adapter)
	lfm3_vk_lora_test_add_pair(
		&adapter, 0, "ffn_gate.weight", 32, SYNTHETIC_FF, SYNTHETIC_EMBEDDING,
		1.5, 71, .Q4_K, .Q8_0,
	)
	key := "blk.0.ffn_gate.weight"
	pair, found := adapter.adapter.pairs[key]
	if !testing.expect(t, found, "quantized LFM3 test pair must exist") {
		return
	}
	if failure := lfm3_vk_lora_validate_pair(&ex, key, pair, context.allocator); failure != "" {
		testing.expectf(t, false, "valid Q4_K/Q8_0 LFM3 pair rejected: %s", failure)
		delete(failure)
	}

	missing_raw := pair
	missing_raw.a_raw = nil
	if failure := lfm3_vk_lora_validate_pair(
		&ex, key, missing_raw, context.allocator,
	); failure == "" {
		testing.expect(t, false, "quantized LFM3 operand without raw bytes must fail")
	} else {
		testing.expect(t, strings.contains(failure, "Vulkan"), failure)
		delete(failure)
	}

	bad_b_raw := make([]u8, (SYNTHETIC_FF*32/quant.QK_K)*size_of(quant.Block_Q4_K))
	defer delete(bad_b_raw)
	bad_b_values := make([]f32, SYNTHETIC_FF*32)
	defer delete(bad_b_values)
	bad_geometry := pair
	bad_geometry.b_dtype = .Q4_K
	bad_geometry.b_raw = bad_b_raw
	bad_geometry.b = bad_b_values
	if failure := lfm3_vk_lora_validate_pair(
		&ex, key, bad_geometry, context.allocator,
	); failure == "" {
		testing.expect(t, false, "rank-32 Q4_K LFM3 B operand must fail row block validation")
	} else {
		testing.expect(t, strings.contains(failure, "whole Q4_K blocks"), failure)
		delete(failure)
	}

	unsupported_dtype := pair
	unsupported_dtype.a_dtype = .Q4_0
	if failure := lfm3_vk_lora_validate_pair(
		&ex, key, unsupported_dtype, context.allocator,
	); failure == "" {
		testing.expect(t, false, "unsupported Q4_0 LFM3 operand must fail")
	} else {
		testing.expect(t, strings.contains(failure, "unsupported Vulkan dtype"), failure)
		testing.expect(t, strings.contains(failure, "Q4_0"), failure)
		delete(failure)
	}

	bad_q8_b := pair
	bad_q8_b.b_dtype = .Q8_0
	bad_q8_b.rank = 4
	bad_q8_b.b_raw = make([]u8, (SYNTHETIC_FF*4/quant.QK8_0)*size_of(quant.Block_Q8_0))
	defer delete(bad_q8_b.b_raw)
	bad_q8_b.b = make([]f32, SYNTHETIC_FF*4)
	defer delete(bad_q8_b.b)
	if failure := lfm3_vk_lora_validate_pair(
		&ex, key, bad_q8_b, context.allocator,
	); failure == "" {
		testing.expect(t, false, "rank-4 Q8_0 LFM3 B operand must fail row block validation")
	} else {
		testing.expect(t, strings.contains(failure, "whole Q8_0 blocks"), failure)
		delete(failure)
	}
}

// Regression: when tokens > 1 && tokens % 8 == 1 (here tokens = 9), the last
// token tile enters the `live == 1` branch of `lfm3_lora_{b,b_multi}`. Verify
// token 0 is untouched by token 8's delta and token 8 receives its own delta
// for both the single-target and batched B kernels.
@(test)
test_lfm3_vk_lora_b_tokens_9_tail_single :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	names: LFM3_Vk_LoRA_Test_Names
	lfm3_vk_lora_test_bind_names(&names, &m)

	TOKENS :: 9
	ROWS :: SYNTHETIC_FF
	COLS :: SYNTHETIC_EMBEDDING
	RANK :: 4
	KEYS :: [2]string{"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"}

	ta: LFM3_Vk_LoRA_Test_Adapter
	lfm3_vk_lora_test_init_adapter(&ta)
	defer lfm3_vk_lora_test_destroy_adapter(&ta)
	lfm3_vk_lora_test_add_pair(&ta, 0, "ffn_gate.weight", RANK, ROWS, COLS, 1.5, 211, .F16, .F16)
	lfm3_vk_lora_test_add_pair(&ta, 0, "ffn_up.weight", RANK, ROWS, COLS, 1.5, 223, .F16, .F16)
	if !lfm3_vk_lora_test_set(t, &ex, &ta.adapter, "tokens=9 F16") {
		return
	}
	testing.expect(t, ex.pipes.lora_b[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 B pipeline")
	testing.expect(t, ex.pipes.lora_b_multi[int(vk.LoRA_Delta_Format.F16)].pipeline != 0, "missing F16 batched B pipeline")

	src_data := make([]f32, TOKENS*COLS)
	defer delete(src_data)
	forward_test_fill(src_data, 307)
	// Give token 8 a distinctly larger magnitude so overwriting token 0 is unmistakable.
	for &v in src_data[8*COLS:] {
		v *= 5.0
	}

	src_buf, src_err := vk.create_buffer(&ex.ctx, u64(len(src_data)*size_of(f32)), .Host_Visible)
	if !testing.expectf(t, src_err == .None, "src buffer: %s", vk.vk_error_string(src_err)) {
		return
	}
	defer vk.destroy_buffer(&ex.ctx, &src_buf)
	if err := vk.upload_bytes(&ex.ctx, &src_buf, slice.to_bytes(src_data)); !testing.expectf(t, err == .None, "upload src: %s", vk.vk_error_string(err)) {
		return
	}

	base_dst := make([]f32, TOKENS*ROWS)
	defer delete(base_dst)
	for &v, i in base_dst {
		v = f32((i%17)-8) * 0.1
	}

	check_target :: proc(t: ^testing.T, label: string, got, base, src: []f32, adapter: ^LoRA_Adapter, key: string) {
		pair := adapter.pairs[key]
		want := slice.clone(base)
		defer delete(want)
		lora_apply_pair(adapter, pair, want, src, TOKENS)
		worst_tok0 := f32(0)
		worst_tok8 := f32(0)
		worst_all := f32(0)
		tok8_delta := f32(0)
		for tok in 0 ..< TOKENS {
			for row in 0 ..< ROWS {
				idx := tok*ROWS + row
				err := math.abs(got[idx] - want[idx])
				worst_all = math.max(worst_all, err)
				if tok == 0 {
					worst_tok0 = math.max(worst_tok0, err)
				} else if tok == 8 {
					worst_tok8 = math.max(worst_tok8, err)
					tok8_delta = math.max(tok8_delta, math.abs(want[idx] - base[idx]))
				}
			}
		}
		testing.expectf(t, tok8_delta > 1e-4, "%s (%s): token 8 reference delta too small (%v)", label, key, tok8_delta)
		testing.expectf(t, worst_tok0 <= 1e-4, "%s (%s): token 0 corrupted, max err %v", label, key, worst_tok0)
		testing.expectf(t, worst_tok8 <= 1e-4, "%s (%s): token 8 missing/wrong delta, max err %v", label, key, worst_tok8)
		testing.expectf(t, worst_all <= 1e-4, "%s (%s): max err across %d tokens: %v", label, key, TOKENS, worst_all)
	}

	// Single-target path (`lfm3_lora_b`).
	dst_single, dst_single_err := vk.create_buffer(&ex.ctx, u64(len(base_dst)*size_of(f32)), .Readback)
	if !testing.expectf(t, dst_single_err == .None, "dst_single buffer: %s", vk.vk_error_string(dst_single_err)) {
		return
	}
	defer vk.destroy_buffer(&ex.ctx, &dst_single)
	if err := vk.upload_bytes(&ex.ctx, &dst_single, slice.to_bytes(base_dst)); !testing.expectf(t, err == .None, "upload dst_single: %s", vk.vk_error_string(err)) {
		return
	}
	command, cmd_err := vk.cmd_begin(&ex.ctx)
	if !testing.expectf(t, cmd_err == .None, "begin single: %s", vk.vk_error_string(cmd_err)) {
		return
	}
	if err := lfm3_vk_apply_lora_buffers(
		&ex, &command, KEYS[0],
		&src_buf, 0, COLS,
		&dst_single, 0, ROWS,
		TOKENS,
	); !testing.expectf(t, err == .None, "apply single: %s", lfm3_vk_error_string(err)) {
		vk.cmd_cancel(&command)
		return
	}
	if err := vk.cmd_end_and_submit(&command); !testing.expectf(t, err == .None, "submit single: %s", vk.vk_error_string(err)) {
		return
	}
	got_single := make([]f32, TOKENS*ROWS)
	defer delete(got_single)
	if err := vk.download_bytes(&ex.ctx, &dst_single, slice.to_bytes(got_single)); !testing.expectf(t, err == .None, "download single: %s", vk.vk_error_string(err)) {
		return
	}
	check_target(t, "b", got_single, base_dst, src_data, &ta.adapter, KEYS[0])

	// Multi-target path (`lfm3_lora_b_multi`).
	multi_dst := make([]f32, 2*TOKENS*ROWS)
	defer delete(multi_dst)
	copy(multi_dst[:TOKENS*ROWS], base_dst)
	copy(multi_dst[TOKENS*ROWS:], base_dst)
	dst_multi, dst_multi_err := vk.create_buffer(&ex.ctx, u64(len(multi_dst)*size_of(f32)), .Readback)
	if !testing.expectf(t, dst_multi_err == .None, "dst_multi buffer: %s", vk.vk_error_string(dst_multi_err)) {
		return
	}
	defer vk.destroy_buffer(&ex.ctx, &dst_multi)
	if err := vk.upload_bytes(&ex.ctx, &dst_multi, slice.to_bytes(multi_dst)); !testing.expectf(t, err == .None, "upload dst_multi: %s", vk.vk_error_string(err)) {
		return
	}
	target_stride_bytes := u64(TOKENS*ROWS*size_of(f32))
	items := [2]LFM3_Vk_LoRA_Item{
		{name = KEYS[0], src_buf = &src_buf, src_offset = 0, src_stride = COLS, dst_buf = &dst_multi, dst_offset = 0, dst_stride = ROWS, tokens = TOKENS},
		{name = KEYS[1], src_buf = &src_buf, src_offset = 0, src_stride = COLS, dst_buf = &dst_multi, dst_offset = target_stride_bytes, dst_stride = ROWS, tokens = TOKENS},
	}
	command, cmd_err = vk.cmd_begin(&ex.ctx)
	if !testing.expectf(t, cmd_err == .None, "begin multi: %s", vk.vk_error_string(cmd_err)) {
		return
	}
	if err := lfm3_vk_apply_lora_batch(&ex, &command, items[:]); !testing.expectf(t, err == .None, "apply multi: %s", lfm3_vk_error_string(err)) {
		vk.cmd_cancel(&command)
		return
	}
	if err := vk.cmd_end_and_submit(&command); !testing.expectf(t, err == .None, "submit multi: %s", vk.vk_error_string(err)) {
		return
	}
	got_multi := make([]f32, 2*TOKENS*ROWS)
	defer delete(got_multi)
	if err := vk.download_bytes(&ex.ctx, &dst_multi, slice.to_bytes(got_multi)); !testing.expectf(t, err == .None, "download multi: %s", vk.vk_error_string(err)) {
		return
	}
	check_target(t, "b_multi[0]", got_multi[:TOKENS*ROWS], base_dst, src_data, &ta.adapter, KEYS[0])
	check_target(t, "b_multi[1]", got_multi[TOKENS*ROWS:], base_dst, src_data, &ta.adapter, KEYS[1])

	// End-to-end forward parity at tokens = 9.
	lfm3_vk_lora_test_compare(t, &m, &ex, &ta.adapter, SYNTHETIC_TOKENS[:TOKENS], "tokens=9 prefill")
}
