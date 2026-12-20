package model

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:testing"
import "../quant"
import "../tensor"
import "../vk"

@(private)
lora_vk_test_adapter :: proc(rank, rows, cols: int, scale: f32, seed: f32) -> LoRA_Adapter {
	adapter := LoRA_Adapter{user_scale = scale}
	adapter.pairs = make(map[string]LoRA_Pair)
	a := make([]f32, rank*cols)
	b := make([]f32, rows*rank)
	for index in 0 ..< len(a) {
		a[index] = (f32(index%13) - 6.0 + seed) * 0.03
	}
	for index in 0 ..< len(b) {
		b[index] = (f32(index%11) - 5.0 - seed) * 0.02
	}
	key, _ := strings.clone("blk.0.attn_q.weight")
	adapter.pairs[key] = LoRA_Pair{
		name  = key,
		rank  = rank,
		rows  = rows,
		cols  = cols,
		scale = 1.25,
		a     = a,
		b     = b,
	}
	return adapter
}

@(private)
lora_vk_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	for key, pair in adapter.pairs {
		delete(key)
		delete(pair.a)
		delete(pair.b)
		delete(pair.a_raw)
		delete(pair.b_raw)
	}
	delete(adapter.pairs)
	adapter^ = {}
}

@(private)
lora_vk_test_pack_q4_k_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for index in 0 ..< 4 {
		packed[index] = (scales[index] & 0x3f) | ((scales[index + 4] >> 4) << 6)
		packed[index + 4] = (mins[index] & 0x3f) | ((mins[index + 4] >> 4) << 6)
		packed[index + 8] = (scales[index + 4] & 0x0f) | ((mins[index + 4] & 0x0f) << 4)
	}
	return packed
}

@(private)
lora_vk_test_fill_q4_k_blocks :: proc(blocks: []quant.Block_Q4_K, seed: int) {
	for &block, block_index in blocks {
		block.d = quant.f32_to_f16(0.0015 + f32((block_index + seed)%5)*0.00025)
		block.dmin = quant.f32_to_f16(0.0004 + f32((block_index + seed)%3)*0.0001)
		scales: [8]u8
		mins: [8]u8
		for index in 0 ..< 8 {
			scales[index] = u8(2 + (index*3 + block_index + seed)%30)
			mins[index] = u8(1 + (index*5 + block_index*2 + seed)%20)
		}
		block.scales = lora_vk_test_pack_q4_k_scales(scales, mins)
		for &value, index in block.qs {
			value = u8((index*37 + block_index*13 + seed*7) & 0xff)
		}
	}
}

@(private)
lora_vk_test_encode_operand :: proc(
	values: []f32,
	dtype: tensor.DType,
	seed: int,
) -> (
	decoded: []f32,
	raw: []u8,
	ok: bool,
) {
	decoded = make([]f32, len(values))
	#partial switch dtype {
	case .F32:
		copy(decoded, values)
		raw = make([]u8, len(values)*size_of(f32))
		copy(raw, slice.to_bytes(decoded))
	case .F16:
		raw = make([]u8, len(values)*size_of(u16))
		for value, index in values {
			word := quant.f32_to_f16(value)
			raw[index*2] = u8(word)
			raw[index*2+1] = u8(word >> 8)
			decoded[index] = quant.f16_to_f32(word)
		}
	case .BF16:
		raw = make([]u8, len(values)*size_of(u16))
		for value, index in values {
			word := quant.f32_to_bf16(value)
			raw[index*2] = u8(word)
			raw[index*2+1] = u8(word >> 8)
			decoded[index] = quant.bf16_to_f32(word)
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
		copy(raw, slice.to_bytes(blocks))
		quant.dequantize_row_q8_0(blocks, decoded)
	case .Q4_K:
		if len(values)%quant.QK_K != 0 {
			delete(decoded)
			return nil, nil, false
		}
		blocks := make([]quant.Block_Q4_K, len(values)/quant.QK_K)
		defer delete(blocks)
		lora_vk_test_fill_q4_k_blocks(blocks, seed)
		raw = make([]u8, len(blocks)*size_of(quant.Block_Q4_K))
		copy(raw, slice.to_bytes(blocks))
		quant.dequantize_row_q4_k(blocks, decoded)
	case:
		delete(decoded)
		return nil, nil, false
	}
	return decoded, raw, true
}

@(private)
LoRA_Vk_Test_Pair_Spec :: struct {
	name:     string,
	rank:     int,
	rows:     int,
	cols:     int,
	scale:    f32,
	seed:     int,
	a_dtype:  tensor.DType,
	b_dtype:  tensor.DType,
}

@(private)
lora_vk_test_build_adapter :: proc(user_scale: f32, specs: []LoRA_Vk_Test_Pair_Spec) -> LoRA_Adapter {
	adapter := LoRA_Adapter{user_scale = user_scale}
	adapter.pairs = make(map[string]LoRA_Pair)
	for spec in specs {
		a_values := make([]f32, spec.rank*spec.cols)
		b_values := make([]f32, spec.rows*spec.rank)
		for index in 0 ..< len(a_values) {
			a_values[index] = f32((index*3 + spec.seed)%13 - 6.0)*0.03
		}
		for index in 0 ..< len(b_values) {
			b_values[index] = f32((index*5 + spec.seed*2)%11 - 5.0)*0.02
		}
		a, a_raw, a_ok := lora_vk_test_encode_operand(a_values, spec.a_dtype, spec.seed)
		b, b_raw, b_ok := lora_vk_test_encode_operand(b_values, spec.b_dtype, spec.seed + 17)
		delete(a_values)
		delete(b_values)
		if !a_ok || !b_ok {
			delete(a)
			delete(a_raw)
			delete(b)
			delete(b_raw)
			continue
		}
		key, _ := strings.clone(spec.name)
		adapter.pairs[key] = LoRA_Pair{
			name    = key,
			rank    = spec.rank,
			rows    = spec.rows,
			cols    = spec.cols,
			scale   = spec.scale,
			a       = a,
			b       = b,
			a_dtype = spec.a_dtype,
			b_dtype = spec.b_dtype,
			a_raw   = a_raw,
			b_raw   = b_raw,
		}
	}
	return adapter
}

@(private)
lora_vk_test_run_apply :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^LoRA_Vk_Runtime,
	name: string,
	src_data: []f32,
	tokens, rows, cols: int,
) -> (got: []f32, ok: bool) {
	src, src_err := vk.create_buffer(ctx, u64(len(src_data))*size_of(f32), .Device_Local)
	if !testing.expectf(t, src_err == .None, "create source buffer: %s", vk.vk_error_string(src_err)) {
		return nil, false
	}
	defer vk.destroy_buffer(ctx, &src)
	dst, dst_err := vk.create_buffer(ctx, u64(tokens*rows)*size_of(f32), .Device_Local)
	if !testing.expectf(t, dst_err == .None, "create destination buffer: %s", vk.vk_error_string(dst_err)) {
		return nil, false
	}
	defer vk.destroy_buffer(ctx, &dst)
	if err := vk.upload_bytes(ctx, &src, slice.to_bytes(src_data)); err != .None {
		testing.expectf(t, false, "upload source: %s", vk.vk_error_string(err))
		return nil, false
	}
	zeros := make([]f32, tokens*rows, context.temp_allocator)
	if err := vk.upload_bytes(ctx, &dst, slice.to_bytes(zeros)); err != .None {
		testing.expectf(t, false, "zero destination: %s", vk.vk_error_string(err))
		return nil, false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expectf(t, cmd_err == .None, "begin command: %s", vk.vk_error_string(cmd_err)) {
		return nil, false
	}
	src_view := LoRA_Vk_View{buffer = &src, offset_bytes = 0, row_stride = cols}
	dst_view := LoRA_Vk_View{buffer = &dst, offset_bytes = 0, row_stride = rows}
	if err := lora_vk_apply(rt, &command, name, src_view, dst_view, tokens); err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "apply LoRA: %s", vk.vk_error_string(err))
		return nil, false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit LoRA: %s", vk.vk_error_string(err))
		return nil, false
	}
	result := make([]f32, tokens*rows)
	if err := vk.download_bytes(ctx, &dst, slice.to_bytes(result)); err != .None {
		testing.expectf(t, false, "download LoRA result: %s", vk.vk_error_string(err))
		delete(result)
		return nil, false
	}
	return result, true
}

@(test)
test_lora_vk_numeric_and_runtime_replacement :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU LoRA test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping GPU LoRA test: device has no push descriptors")
		return
	}
	rank, rows, cols, tokens := 3, 5, 7, 2
	src_data := make([]f32, tokens*cols)
	defer delete(src_data)
	for index in 0 ..< len(src_data) {
		src_data[index] = f32(index%7-3)*0.25 + f32(index%5)*0.1
	}
	adapter := lora_vk_test_adapter(rank, rows, cols, 0.75, 0.4)
	defer lora_vk_test_adapter_destroy(&adapter)
	rt: LoRA_Vk_Runtime
	if failure := lora_vk_runtime_set(&ctx, &rt, &adapter, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "runtime set: %s", failure)
		delete(failure)
		return
	}
	defer lora_vk_runtime_destroy(&rt)
	got, ok := lora_vk_test_run_apply(t, &ctx, &rt, "blk.0.attn_q.weight", src_data, tokens, rows, cols)
	if !ok {
		return
	}
	defer delete(got)
	pair := adapter.pairs["blk.0.attn_q.weight"]
	want := make([]f32, tokens*rows)
	defer delete(want)
	lora_apply_pair(&adapter, pair, want, src_data, tokens)
	expect_slices_close(t, "GPU LoRA matches CPU", got, want, 1e-4)

	// Replacing the adapter swaps the complete GPU pair set and scale.
	replacement := lora_vk_test_adapter(rank, rows, cols, 1.0, -0.7)
	defer lora_vk_test_adapter_destroy(&replacement)
	if failure := lora_vk_runtime_set(&ctx, &rt, &replacement, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "replace runtime: %s", failure)
		delete(failure)
		return
	}
	got2, ok2 := lora_vk_test_run_apply(t, &ctx, &rt, "blk.0.attn_q.weight", src_data, tokens, rows, cols)
	if !ok2 {
		return
	}
	defer delete(got2)
	pair2 := replacement.pairs["blk.0.attn_q.weight"]
	want2 := make([]f32, tokens*rows)
	defer delete(want2)
	lora_apply_pair(&replacement, pair2, want2, src_data, tokens)
	expect_slices_close(t, "replacement GPU LoRA matches CPU", got2, want2, 1e-4)

	// A malformed replacement fails before the old runtime is detached.
	bad := replacement
	bad_pairs := make(map[string]LoRA_Pair)
	bad_pair := pair2
	bad_pair.a = bad_pair.a[:len(bad_pair.a)-1]
	bad_pairs["blk.0.attn_q.weight"] = bad_pair
	bad.pairs = bad_pairs
	defer delete(bad_pairs)
	if failure := lora_vk_runtime_set(&ctx, &rt, &bad, 8, context.allocator); failure == "" {
		testing.expect(t, false, "malformed adapter replacement must fail")
	} else {
		delete(failure)
	}
	got3, ok3 := lora_vk_test_run_apply(t, &ctx, &rt, "blk.0.attn_q.weight", src_data, tokens, rows, cols)
	if !ok3 {
		return
	}
	defer delete(got3)
	expect_slices_close(t, "failed replacement keeps the old GPU LoRA", got3, want2, 1e-4)

	if failure := lora_vk_runtime_set(&ctx, &rt, nil, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "unload runtime: %s", failure)
		delete(failure)
	} else {
		testing.expect(t, !lora_vk_active(&rt), "unload must clear the active GPU adapter")
	}
}

@(private)
lora_vk_test_expected_upload_bytes :: proc(format: vk.LoRA_Delta_Format, raw: []u8) -> (bytes: []u8, ok: bool) {
	#partial switch format {
	case .Q8_0:
		if len(raw) == 0 || len(raw)%size_of(quant.Block_Q8_0) != 0 {
			return nil, false
		}
		bytes = make([]u8, len(raw)/size_of(quant.Block_Q8_0)*quant.Q8_0_GPU_BLOCK_BYTES)
		if !quant.repack_q8_0_for_gpu_into(bytes, raw) {
			delete(bytes)
			return nil, false
		}
	case .Q4_K:
		if len(raw) == 0 || len(raw)%size_of(quant.Block_Q4_K) != 0 {
			return nil, false
		}
		bytes = make([]u8, len(raw))
		mem.copy(raw_data(bytes), raw_data(raw), len(raw))
	case:
		bytes = make([]u8, len(raw))
		mem.copy(raw_data(bytes), raw_data(raw), len(raw))
	}
	return bytes, true
}

@(private)
lora_vk_test_apply_and_compare :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^LoRA_Vk_Runtime,
	adapter: ^LoRA_Adapter,
	name: string,
	tokens: int,
) -> (want: []f32, ok: bool) {
	pair, found := adapter.pairs[name]
	if !testing.expectf(t, found, "adapter pair %q missing", name) {
		return nil, false
	}
	src := make([]f32, tokens*pair.cols)
	defer delete(src)
	want = make([]f32, tokens*pair.rows)
	for index in 0 ..< len(src) {
		src[index] = f32((index*7 + 3)%19 - 9)*0.125 + 0.25
	}
	lora_apply_pair(adapter, pair, want, src, tokens)
	got, got_ok := lora_vk_test_run_apply(t, ctx, rt, name, src, tokens, pair.rows, pair.cols)
	if !got_ok {
		delete(want)
		return nil, false
	}
	defer delete(got)
	expect_slices_close(t, fmt.tprintf("GPU %s matches CPU", name), got, want, 2e-4)
	return want, true
}

@(test)
test_lora_vk_quantized_upload_mixed_rank32_and_swap :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU quantized LoRA test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping GPU quantized LoRA test: device has no push descriptors")
		return
	}

	specs := []LoRA_Vk_Test_Pair_Spec{
		{
			name = "blk.0.attn_q.weight", rank = 32, rows = 9, cols = 256,
			scale = 1.25, seed = 3, a_dtype = .Q4_K, b_dtype = .F16,
		},
		{
			name = "blk.0.attn_k.weight", rank = 32, rows = 5, cols = 64,
			scale = 0.625, seed = 5, a_dtype = .Q8_0, b_dtype = .Q8_0,
		},
		{
			name = "blk.0.ffn_up.weight", rank = 256, rows = 3, cols = 256,
			scale = 0.5, seed = 7, a_dtype = .Q4_K, b_dtype = .Q4_K,
		},
	}
	adapter := lora_vk_test_build_adapter(0.75, specs)
	defer lora_vk_test_adapter_destroy(&adapter)
	rt: LoRA_Vk_Runtime
	if failure := lora_vk_runtime_set(&ctx, &rt, &adapter, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "quantized runtime set: %s", failure)
		delete(failure)
		return
	}
	defer lora_vk_runtime_destroy(&rt)

	testing.expect(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0)
	testing.expect(t, rt.pipeline_b[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0)
	testing.expect(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0)
	testing.expect(t, rt.pipeline_b[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0)

	storage := make([]u8, int(rt.storage.size))
	defer delete(storage)
	if err := vk.download_bytes(&ctx, &rt.storage, storage); err != .None {
		testing.expectf(t, false, "download LoRA storage: %s", vk.vk_error_string(err))
		return
	}
	for spec in specs {
		meta, found := rt.pairs[spec.name]
		if !testing.expectf(t, found, "runtime pair %q missing", spec.name) {
			return
		}
		pair := adapter.pairs[spec.name]
		a_stride, a_ok := vk.lora_delta_operand_device_bytes(meta.a_format, spec.cols)
		b_stride, b_ok := vk.lora_delta_operand_device_bytes(meta.b_format, spec.rank)
		if !testing.expect(t, a_ok && b_ok, "quantized operand byte geometry") {
			return
		}
		testing.expect_value(t, meta.a_stride, u32(a_stride))
		testing.expect_value(t, meta.b_stride, u32(b_stride))
		a_want, a_want_ok := lora_vk_test_expected_upload_bytes(meta.a_format, pair.a_raw)
		b_want, b_want_ok := lora_vk_test_expected_upload_bytes(meta.b_format, pair.b_raw)
		if !testing.expect(t, a_want_ok && b_want_ok, "expected upload layout") {
			delete(a_want)
			delete(b_want)
			return
		}
		defer delete(a_want)
		defer delete(b_want)
		a_at := int(meta.a_offset)
		b_at := int(meta.b_offset)
		testing.expectf(
			t, mem.compare(storage[a_at:][:len(a_want)], a_want) == 0,
			"pair %s A upload does not match %v device layout", spec.name, meta.a_format,
		)
		testing.expectf(
			t, mem.compare(storage[b_at:][:len(b_want)], b_want) == 0,
			"pair %s B upload does not match %v device layout", spec.name, meta.b_format,
		)
	}
	for spec in specs {
		want, ok := lora_vk_test_apply_and_compare(t, &ctx, &rt, &adapter, spec.name, 2)
		if !ok {
			return
		}
		delete(want)
	}

	// Replacing the adapter swaps the pair set while keeping loaded pipelines.
	first_pipeline := rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline
	replacement_specs := []LoRA_Vk_Test_Pair_Spec{
		{
			name = "blk.0.attn_q.weight", rank = 32, rows = 9, cols = 256,
			scale = 2.0, seed = 11, a_dtype = .Q8_0, b_dtype = .F16,
		},
	}
	replacement := lora_vk_test_build_adapter(1.0, replacement_specs)
	defer lora_vk_test_adapter_destroy(&replacement)
	if failure := lora_vk_runtime_set(&ctx, &rt, &replacement, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "swap to replacement: %s", failure)
		delete(failure)
		return
	}
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, first_pipeline)
	replacement_want, replacement_ok := lora_vk_test_apply_and_compare(
		t, &ctx, &rt, &replacement, "blk.0.attn_q.weight", 2,
	)
	if !replacement_ok {
		return
	}
	defer delete(replacement_want)

	// Rank-32 Q4_K B is not block-aligned; a failed swap preserves the active
	// replacement and its device buffers.
	bad_specs := []LoRA_Vk_Test_Pair_Spec{
		{
			name = "blk.0.attn_q.weight", rank = 32, rows = 8, cols = 256,
			scale = 1.0, seed = 13, a_dtype = .Q4_K, b_dtype = .Q4_K,
		},
	}
	bad := lora_vk_test_build_adapter(1.0, bad_specs)
	defer lora_vk_test_adapter_destroy(&bad)
	if failure := lora_vk_runtime_set(&ctx, &rt, &bad, 8, context.allocator); failure == "" {
		testing.expect(t, false, "rank-32 Q4_K B must fail runtime validation")
	} else {
		delete(failure)
	}
	after_bad, after_bad_ok := lora_vk_test_apply_and_compare(
		t, &ctx, &rt, &replacement, "blk.0.attn_q.weight", 2,
	)
	if !after_bad_ok {
		return
	}
	defer delete(after_bad)
	expect_slices_close(t, "failed quantized swap keeps active adapter", after_bad, replacement_want, 0)

	// A quantized operand without stored raw bytes must fail instead of being
	// requantized from decoded values.
	missing_raw := lora_vk_test_build_adapter(1.0, replacement_specs)
	defer lora_vk_test_adapter_destroy(&missing_raw)
	if pair, found := missing_raw.pairs["blk.0.attn_q.weight"]; found {
		delete(pair.a_raw)
		pair.a_raw = nil
		missing_raw.pairs["blk.0.attn_q.weight"] = pair
	}
	if failure := lora_vk_runtime_set(&ctx, &rt, &missing_raw, 8, context.allocator); failure == "" {
		testing.expect(t, false, "quantized runtime must require stored raw bytes")
	} else {
		delete(failure)
	}
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, first_pipeline)

	// Unloading clears the active adapter but keeps the pipeline cache for a
	// later quantized load.
	if failure := lora_vk_runtime_set(&ctx, &rt, nil, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "unload quantized runtime: %s", failure)
		delete(failure)
		return
	}
	testing.expect(t, !lora_vk_active(&rt))
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, first_pipeline)
	if failure := lora_vk_runtime_set(&ctx, &rt, &replacement, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "reload quantized runtime: %s", failure)
		delete(failure)
		return
	}
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, first_pipeline)
}
