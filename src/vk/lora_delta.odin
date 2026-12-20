package vk

import "core:mem"
import "core:slice"
import "../quant"

LoRA_Delta_Format :: enum u8 {
	F32,
	F16,
	BF16,
	Q4_K,
	Q8_0,
}

LORA_DELTA_FORMAT_COUNT :: 5

LORA_DELTA_Q4_K_BLOCK_ELEMENTS :: quant.QK_K
LORA_DELTA_Q4_K_BLOCK_BYTES :: size_of(quant.Block_Q4_K)
LORA_DELTA_Q8_0_BLOCK_ELEMENTS :: quant.QK8_0
LORA_DELTA_Q8_0_HOST_BLOCK_BYTES :: size_of(quant.Block_Q8_0)
LORA_DELTA_Q8_0_DEVICE_BLOCK_BYTES :: quant.Q8_0_GPU_BLOCK_BYTES

#assert(LORA_DELTA_Q4_K_BLOCK_ELEMENTS == 256)
#assert(LORA_DELTA_Q4_K_BLOCK_BYTES == 144)
#assert(LORA_DELTA_Q8_0_BLOCK_ELEMENTS == 32)
#assert(LORA_DELTA_Q8_0_HOST_BLOCK_BYTES == 34)
#assert(LORA_DELTA_Q8_0_DEVICE_BLOCK_BYTES == 36)

lora_delta_format_name :: proc(format: LoRA_Delta_Format) -> string {
	switch format {
	case .F32:
		return "f32"
	case .F16:
		return "f16"
	case .BF16:
		return "bf16"
	case .Q4_K:
		return "q4_k"
	case .Q8_0:
		return "q8_0"
	}
	return ""
}

// lora_delta_format_bytes returns the per-element size of dense float operand
// formats. Block-quantized formats have no integer element size and return 0;
// use the operand byte-size helpers below instead.
lora_delta_format_bytes :: proc(format: LoRA_Delta_Format) -> int {
	switch format {
	case .F32:
		return 4
	case .F16, .BF16:
		return 2
	case .Q4_K, .Q8_0:
		return 0
	}
	return 0
}

@(private)
lora_delta_quantized_block_layout :: proc(format: LoRA_Delta_Format) -> (
	block_elements: int,
	host_block_bytes: int,
	device_block_bytes: int,
	ok: bool,
) {
	switch format {
	case .Q4_K:
		return LORA_DELTA_Q4_K_BLOCK_ELEMENTS,
			LORA_DELTA_Q4_K_BLOCK_BYTES,
			LORA_DELTA_Q4_K_BLOCK_BYTES,
			true
	case .Q8_0:
		return LORA_DELTA_Q8_0_BLOCK_ELEMENTS,
			LORA_DELTA_Q8_0_HOST_BLOCK_BYTES,
			LORA_DELTA_Q8_0_DEVICE_BLOCK_BYTES,
			true
	case .F32, .F16, .BF16:
		return 0, 0, 0, false
	}
	return 0, 0, 0, false
}

lora_delta_operand_host_bytes :: proc(format: LoRA_Delta_Format, elements: int) -> (int, bool) {
	if elements <= 0 {
		return 0, false
	}
	block_elements, host_block, _, quantized := lora_delta_quantized_block_layout(format)
	if quantized {
		blocks := elements / block_elements
		if blocks <= 0 || elements % block_elements != 0 || blocks > max(int)/host_block {
			return 0, false
		}
		return blocks*host_block, true
	}
	elem_bytes := lora_delta_format_bytes(format)
	if elem_bytes <= 0 || elements > max(int)/elem_bytes {
		return 0, false
	}
	return elements*elem_bytes, true
}

lora_delta_operand_device_bytes :: proc(format: LoRA_Delta_Format, elements: int) -> (int, bool) {
	if elements <= 0 {
		return 0, false
	}
	block_elements, _, device_block, quantized := lora_delta_quantized_block_layout(format)
	if quantized {
		blocks := elements / block_elements
		if blocks <= 0 || elements % block_elements != 0 || blocks > max(int)/device_block {
			return 0, false
		}
		return blocks*device_block, true
	}
	return lora_delta_operand_host_bytes(format, elements)
}

lora_delta_operand_valid :: proc(
	format: LoRA_Delta_Format,
	elements: int,
	raw_len: int,
	values_len: int,
) -> bool {
	if elements <= 0 || raw_len < 0 || values_len < 0 {
		return false
	}
	expected, ok := lora_delta_operand_host_bytes(format, elements)
	if !ok {
		return false
	}
	if raw_len > 0 {
		return raw_len == expected
	}
	_, _, _, quantized := lora_delta_quantized_block_layout(format)
	if quantized {
		return false
	}
	return values_len >= elements
}

// lora_delta_prepare_operand writes one operand into its complete Vulkan
// storage layout. Stored raw bytes preserve the adapter dtype exactly; Q8_0
// raw GGUF blocks are repacked into the 36-byte GPU block layout, and Q4_K
// blocks are copied unchanged. Memory adapters encode their F32 values on
// upload for dense float formats only.
lora_delta_prepare_operand :: proc(
	format: LoRA_Delta_Format,
	raw: []u8,
	values: []f32,
	elements: int,
	dst: []u8,
) -> bool {
	device_expected, device_ok := lora_delta_operand_device_bytes(format, elements)
	if !device_ok || len(dst) != device_expected {
		return false
	}
	_, _, _, quantized := lora_delta_quantized_block_layout(format)
	if quantized {
		host_expected, host_ok := lora_delta_operand_host_bytes(format, elements)
		if !host_ok || len(raw) != host_expected {
			return false
		}
		switch format {
		case .Q4_K:
			mem.copy(raw_data(dst), raw_data(raw), len(dst))
			return true
		case .Q8_0:
			return quant.repack_q8_0_for_gpu_into(dst, raw)
		case .F32, .F16, .BF16:
			return false
		}
		return false
	}
	expected, ok := lora_delta_operand_host_bytes(format, elements)
	if !ok || len(dst) != expected {
		return false
	}
	if len(raw) > 0 {
		if len(raw) != expected {
			return false
		}
		mem.copy(raw_data(dst), raw_data(raw), expected)
		return true
	}
	if len(values) < elements {
		return false
	}
	switch format {
	case .F32:
		mem.copy(raw_data(dst), raw_data(values[:elements]), elements*size_of(f32))
	case .F16:
		for index in 0 ..< elements {
			word := quant.f32_to_f16(values[index])
			dst[index*2] = u8(word)
			dst[index*2+1] = u8(word >> 8)
		}
	case .BF16:
		for index in 0 ..< elements {
			word := quant.f32_to_bf16(values[index])
			dst[index*2] = u8(word)
			dst[index*2+1] = u8(word >> 8)
		}
	case .Q4_K, .Q8_0:
		return false
	}
	return true
}

// lora_delta_upload_operand copies `elements` values into the device-local
// buffer `dst` at `dst_offset`, converting through `staging`. Quantized raw
// blocks are copied in block-aligned chunks (Q8_0 repacked to the GPU layout);
// dense float operands convert values when no raw bytes are supplied.
lora_delta_upload_operand :: proc(
	ctx: ^Compute_Context,
	dst, staging: ^Buffer,
	dst_offset: u64,
	format: LoRA_Delta_Format,
	raw: []u8,
	values: []f32,
	elements: int,
) -> Vk_Error {
	if ctx == nil || dst == nil || staging == nil || dst.handle == 0 ||
	   staging.handle == 0 || staging.mapped == nil || staging.size == 0 {
		return .Invalid_Buffer_Size
	}
	device_expected, device_ok := lora_delta_operand_device_bytes(format, elements)
	if !device_ok || dst_offset > dst.size || u64(device_expected) > dst.size-dst_offset {
		return .Invalid_Buffer_Size
	}
	has_raw := len(raw) > 0
	if has_raw {
		host_expected, host_ok := lora_delta_operand_host_bytes(format, elements)
		if !host_ok || len(raw) != host_expected {
			return .Invalid_Buffer_Size
		}
	} else if !lora_delta_operand_valid(format, elements, 0, len(values)) {
		return .Invalid_Buffer_Size
	}
	stage := slice.from_ptr((^u8)(staging.mapped), int(staging.size))
	block_elements, host_block, device_block, quantized := lora_delta_quantized_block_layout(format)
	if quantized {
		if !has_raw || dst_offset % 4 != 0 {
			return .Invalid_Buffer_Size
		}
		blocks := elements / block_elements
		blocks_per_chunk := int(staging.size) / device_block
		if blocks_per_chunk <= 0 {
			return .Buffer_Too_Small
		}
		for block_offset := 0; block_offset < blocks; block_offset += blocks_per_chunk {
			count := min(blocks_per_chunk, blocks-block_offset)
			stage_bytes := count*device_block
			src_offset := block_offset*host_block
			if format == .Q8_0 {
				host_bytes := count*host_block
				if !quant.repack_q8_0_for_gpu_into(
					stage[:stage_bytes], raw[src_offset:][:host_bytes],
				) {
					return .Invalid_Buffer_Size
				}
			} else {
				mem.copy(raw_data(stage[:stage_bytes]), raw_data(raw[src_offset:]), stage_bytes)
			}
			device_offset := dst_offset + u64(block_offset*device_block)
			if err := copy_buffer(
				ctx, dst, staging, u64(stage_bytes), device_offset, 0,
			); err != .None {
				return err
			}
		}
		return .None
	}
	elem_bytes := lora_delta_format_bytes(format)
	if elem_bytes <= 0 {
		return .Invalid_Buffer_Size
	}
	per_chunk := int(staging.size) / elem_bytes
	if per_chunk <= 0 {
		return .Buffer_Too_Small
	}
	for offset := 0; offset < elements; offset += per_chunk {
		count := min(per_chunk, elements-offset)
		stage_bytes := count*elem_bytes
		if has_raw {
			src := raw[offset*elem_bytes:][:stage_bytes]
			mem.copy(raw_data(stage), raw_data(src), stage_bytes)
		} else {
			switch format {
			case .F32:
				mem.copy(raw_data(stage), raw_data(values[offset:offset+count]), stage_bytes)
			case .F16:
				for index in 0 ..< count {
					word := quant.f32_to_f16(values[offset+index])
					stage[index*2] = u8(word)
					stage[index*2+1] = u8(word >> 8)
				}
			case .BF16:
				for index in 0 ..< count {
					word := quant.f32_to_bf16(values[offset+index])
					stage[index*2] = u8(word)
					stage[index*2+1] = u8(word >> 8)
				}
			case .Q4_K, .Q8_0:
				return .Invalid_Buffer_Size
			}
		}
		device_offset := dst_offset + u64(offset*elem_bytes)
		if err := copy_buffer(ctx, dst, staging, u64(stage_bytes), device_offset, 0); err != .None {
			return err
		}
	}
	return .None
}

// Packed push-constant block shared with shaders/kernels/lora_delta.bento.
// Every offset and row stride is a byte offset into the whole bound buffer, so
// one dispatch can target a strided window of an activation arena or adapter
// buffer without descriptor rewrites. `dst` and `tmp` are F32 views whose
// offsets and row strides are 4-byte aligned; adapter operands are read in
// their stored F32/F16/BF16/Q4_K/Q8_0 dtype.
LoRA_Delta_Params :: struct #packed {
	tokens:     u32,
	rows:       u32,
	cols:       u32,
	rank:       u32,
	a_offset:   u32,
	b_offset:   u32,
	src_offset: u32,
	dst_offset: u32,
	tmp_offset: u32,
	a_stride:   u32,
	b_stride:   u32,
	src_stride: u32,
	dst_stride: u32,
	tmp_stride: u32,
	scale:      f32,
}

#assert(size_of(LoRA_Delta_Params) == 60)

// Records both generic LoRA delta stages on `command`:
//   tmp[token, r]      = A[r] . src[token]            (pipeline_a)
//   dst[token, row]   += scale * B[row] . tmp[token]  (pipeline_b)
// `bindings` must hold five whole-buffer ranges in binding order
// [A, B, src, dst, tmp]. The caller selects the A/B shader variants matching
// each operand's dtype and must keep `params` consistent with those views.
lora_delta_dispatch :: proc(
	command: ^Command,
	pipeline_a, pipeline_b: ^Compute_Pipeline,
	bindings: []Buffer_Range,
	params: LoRA_Delta_Params,
) -> Vk_Error {
	if command == nil || pipeline_a == nil || pipeline_b == nil {
		return .Invalid_Buffer_Size
	}
	if len(bindings) != 5 || pipeline_a.bindings != 5 || pipeline_b.bindings != 5 {
		return .Invalid_Binding_Count
	}
	if !pipeline_a.push_descriptors || !pipeline_b.push_descriptors {
		return .Device_Unsupported
	}
	if params.tokens == 0 || params.rows == 0 || params.cols == 0 || params.rank == 0 {
		return .Invalid_Buffer_Size
	}
	if params.dst_offset % 4 != 0 || params.dst_stride % 4 != 0 ||
	   params.tmp_offset % 4 != 0 || params.tmp_stride % 4 != 0 ||
	   params.dst_stride < params.rows * 4 || params.tmp_stride < params.rank * 4 {
		return .Invalid_Buffer_Size
	}
	a_items := u64(params.tokens) * u64(params.rank)
	b_items := u64(params.tokens) * u64(params.rows)
	if a_items > u64(max(u32)) || b_items > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}

	local_params := params
	cmd_barrier_compute(command)
	if err := cmd_push_descriptor_ranges(command, pipeline_a, bindings); err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline_a)
	cmd_push_constants(command, pipeline_a, &local_params, u32(size_of(local_params)))
	cmd_dispatch(command, u32((a_items + 255) / 256))
	cmd_barrier_compute(command)
	if err := cmd_push_descriptor_ranges(command, pipeline_b, bindings); err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline_b)
	cmd_push_constants(command, pipeline_b, &local_params, u32(size_of(local_params)))
	cmd_dispatch(command, u32((b_items + 255) / 256))
	cmd_barrier_compute(command)
	return .None
}

// Records the same two LoRA delta stages with an indexed B row gather:
//   tmp[token, r]   = A[r] . src[token]                  (pipeline_a)
//   dst[token, slot] += scale * B[indices[slot]] . tmp   (pipeline_b)
// `bindings` must hold six whole-buffer ranges in binding order
// [A, B, src, dst, tmp, indices]; `pipeline_a` expects five bindings and
// `pipeline_b` the six-binding indexed layout. `params.rows` is the number of
// output slots (not the B matrix row count).
lora_delta_dispatch_indexed_b :: proc(
	command: ^Command,
	pipeline_a, pipeline_b: ^Compute_Pipeline,
	bindings: []Buffer_Range,
	params: LoRA_Delta_Params,
) -> Vk_Error {
	if command == nil || pipeline_a == nil || pipeline_b == nil {
		return .Invalid_Buffer_Size
	}
	if len(bindings) != 6 || pipeline_a.bindings != 5 || pipeline_b.bindings != 6 {
		return .Invalid_Binding_Count
	}
	if !pipeline_a.push_descriptors || !pipeline_b.push_descriptors {
		return .Device_Unsupported
	}
	if params.tokens == 0 || params.rows == 0 || params.cols == 0 || params.rank == 0 {
		return .Invalid_Buffer_Size
	}
	if params.dst_offset % 4 != 0 || params.dst_stride % 4 != 0 ||
	   params.tmp_offset % 4 != 0 || params.tmp_stride % 4 != 0 ||
	   params.dst_stride < params.rows * 4 || params.tmp_stride < params.rank * 4 {
		return .Invalid_Buffer_Size
	}
	a_items := u64(params.tokens) * u64(params.rank)
	b_items := u64(params.tokens) * u64(params.rows)
	if a_items > u64(max(u32)) || b_items > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}

	local_params := params
	cmd_barrier_compute(command)
	if err := cmd_push_descriptor_ranges(command, pipeline_a, bindings[:5]); err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline_a)
	cmd_push_constants(command, pipeline_a, &local_params, u32(size_of(local_params)))
	cmd_dispatch(command, u32((a_items + 255) / 256))
	cmd_barrier_compute(command)
	if err := cmd_push_descriptor_ranges(command, pipeline_b, bindings); err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline_b)
	cmd_push_constants(command, pipeline_b, &local_params, u32(size_of(local_params)))
	cmd_dispatch(command, u32((b_items + 255) / 256))
	cmd_barrier_compute(command)
	return .None
}
