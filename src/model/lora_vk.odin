package model

import "core:fmt"
import "core:mem"
import "core:strings"
import "../tensor"
import "../vk"

// Shared GPU LoRA runtime for the Vulkan executors.
//
// Every accepted adapter pair is updated on the host and uploaded once with all
// pairs concatenated into one device-local storage buffer. A read-modify-write
// swap builds and uploads the replacement before replacing the old device
// buffers, so a failed swap leaves the active adapter intact.
// The CPU and GPU paths use the same decoded `LoRA_Adapter`; base weights are
// never modified.
//
// The generic `lora_delta` pipelines take the adapter operand format as a
// compile-time parameter, so F32/F16/BF16/Q4_K/Q8_0 operands share one
// descriptor layout and one push-constant block.
//
// Devices without VK_KHR_push_descriptor reject GPU adapters. If a quantized
// operand is not supported, setup fails explicitly before any device buffer or
// active adapter is replaced; it never falls back to CPU.

LoRA_Vk_Params :: vk.LoRA_Delta_Params

LoRA_Vk_Pair :: struct {
	rank:      int,
	rows:      int,
	cols:      int,
	scale:     f32,
	a_format:  vk.LoRA_Delta_Format,
	b_format:  vk.LoRA_Delta_Format,
	a_offset:  u32,
	b_offset:  u32,
	a_stride:  u32,
	b_stride:  u32,
}

LoRA_Vk_View :: struct {
	buffer:       ^vk.Buffer,
	offset_bytes: u64,
	row_stride:   int,
}

LoRA_Vk_Runtime :: struct {
	ctx:        ^vk.Compute_Context,
	allocator:  mem.Allocator,
	pipeline_a: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	pipeline_b: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	storage:    vk.Buffer,
	tmp:        vk.Buffer,
	tmp_tokens: int,
	tmp_rank:   int,
	user_scale: f32,
	pairs:      map[string]LoRA_Vk_Pair,
}

// lora_operand_format maps a validated adapter tensor dtype to the GPU operand
// format. Q4_K is uploaded as its stored 144-byte superblocks and Q8_0 is
// repacked to the word-aligned 36-byte GPU block layout. Other quantized
// formats remain CPU-only and fail explicitly here.
lora_operand_format :: proc(dtype: tensor.DType) -> (format: vk.LoRA_Delta_Format, ok: bool) {
	#partial switch dtype {
	case .F32:
		return .F32, true
	case .F16:
		return .F16, true
	case .BF16:
		return .BF16, true
	case .Q4_K:
		return .Q4_K, true
	case .Q8_0:
		return .Q8_0, true
	}
	return .F32, false
}

lora_operand_row_bytes :: proc(
	format: vk.LoRA_Delta_Format,
	elements: int,
) -> (int, bool) {
	return vk.lora_delta_operand_device_bytes(format, elements)
}

lora_vk_active :: proc(rt: ^LoRA_Vk_Runtime) -> bool {
	return rt != nil && len(rt.pairs) > 0
}

// lora_vk_targets reports whether the active adapter contains `name`. The GPU
// executors use it to disable fused shortcuts that would hide a projection
// output from the adapter.
lora_vk_targets :: proc(rt: ^LoRA_Vk_Runtime, name: string) -> bool {
	if !lora_vk_active(rt) {
		return false
	}
	_, found := rt.pairs[name]
	return found
}

@(private)
lora_vk_clear_data :: proc(rt: ^LoRA_Vk_Runtime) {
	if rt == nil {
		return
	}
	if rt.ctx != nil && rt.ctx.device != nil {
		vk.destroy_buffer(rt.ctx, &rt.storage)
		vk.destroy_buffer(rt.ctx, &rt.tmp)
	}
	if rt.pairs != nil {
		for key in rt.pairs {
			delete(key, rt.allocator)
		}
		delete(rt.pairs)
		rt.pairs = nil
	}
	rt.tmp_tokens = 0
	rt.tmp_rank = 0
	rt.user_scale = 0
}

// lora_vk_runtime_destroy releases the pipelines, device buffers and pair
// metadata. It is safe on a zero runtime and leaves it zeroed.
lora_vk_runtime_destroy :: proc(rt: ^LoRA_Vk_Runtime) {
	if rt == nil {
		return
	}
	lora_vk_clear_data(rt)
	if rt.ctx != nil && rt.ctx.device != nil && !vk.submission_wait_failed(rt.ctx) {
		for &pipeline in rt.pipeline_a {
			vk.destroy_compute_pipeline(rt.ctx, &pipeline)
		}
		for &pipeline in rt.pipeline_b {
			vk.destroy_compute_pipeline(rt.ctx, &pipeline)
		}
	}
	rt^ = {}
}

@(private)
lora_vk_load_pipeline :: proc(
	ctx: ^vk.Compute_Context,
	shader_name: string,
	allocator: mem.Allocator,
) -> (pipeline: vk.Compute_Pipeline, failure: string) {
	shader, shader_err := vk.load_shader(shader_name, allocator, ctx)
	if shader_err != .None {
		return {}, fmt.aprintf(
			"cannot load Vulkan LoRA pipeline %s: %s",
			shader_name, vk.vk_error_string(shader_err), allocator = allocator,
		)
	}
	defer vk.destroy_shader(&shader, allocator)
	created, create_err := vk.create_compute_pipeline(
		ctx, shader, 5, u32(size_of(vk.LoRA_Delta_Params)), true,
	)
	if create_err != .None {
		return {}, fmt.aprintf(
			"cannot create Vulkan LoRA pipeline %s: %s",
			shader_name, vk.vk_error_string(create_err), allocator = allocator,
		)
	}
	if !created.push_descriptors {
		vk.destroy_compute_pipeline(ctx, &created)
		return {}, strings.clone(
			"Vulkan device lacks push descriptors required for LoRA adapters", allocator,
		)
	}
	return created, ""
}

@(private)
lora_vk_ensure_pipelines :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^LoRA_Vk_Runtime,
	need_a, need_b: [vk.LORA_DELTA_FORMAT_COUNT]bool,
	allocator: mem.Allocator,
) -> (failure: string) {
	next_a := rt.pipeline_a
	next_b := rt.pipeline_b
	created_a: [vk.LORA_DELTA_FORMAT_COUNT]bool
	created_b: [vk.LORA_DELTA_FORMAT_COUNT]bool
	defer if failure != "" {
		for index in 0 ..< vk.LORA_DELTA_FORMAT_COUNT {
			if created_a[index] {
				vk.destroy_compute_pipeline(ctx, &next_a[index])
			}
			if created_b[index] {
				vk.destroy_compute_pipeline(ctx, &next_b[index])
			}
		}
	}
	for format in vk.LoRA_Delta_Format {
		index := int(format)
		lower := vk.lora_delta_format_name(format)
		if need_a[index] && next_a[index].pipeline == 0 {
			name: [64]u8
			shader_name := fmt.bprintf(name[:], "lora_delta_a_%s.spv", lower)
			loaded, load_failure := lora_vk_load_pipeline(ctx, shader_name, allocator)
			if load_failure != "" {
				return load_failure
			}
			next_a[index] = loaded
			created_a[index] = true
		}
		if need_b[index] && next_b[index].pipeline == 0 {
			name: [64]u8
			shader_name := fmt.bprintf(name[:], "lora_delta_b_%s.spv", lower)
			loaded, load_failure := lora_vk_load_pipeline(ctx, shader_name, allocator)
			if load_failure != "" {
				return load_failure
			}
			next_b[index] = loaded
			created_b[index] = true
		}
	}
	rt.pipeline_a = next_a
	rt.pipeline_b = next_b
	return ""
}

// lora_vk_runtime_set builds the device adapter from `adapter` and swaps it in
// when complete. `adapter == nil` clears the GPU adapter while keeping the
// pipelines loaded. The caller must ensure the device is idle before calling.
// On failure the previous GPU adapter is untouched; a missing shader variant
// fails before any upload or buffer replacement.
lora_vk_runtime_set :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^LoRA_Vk_Runtime,
	adapter: ^LoRA_Adapter,
	max_tokens: int,
	allocator: mem.Allocator,
) -> (failure: string) {
	if ctx == nil || rt == nil {
		return strings.clone("LoRA GPU runtime needs a Vulkan context", allocator)
	}
	if adapter == nil || len(adapter.pairs) == 0 {
		if rt.ctx == nil {
			rt.ctx = ctx
			rt.allocator = allocator
		}
		lora_vk_clear_data(rt)
		return ""
	}
	if !ctx.caps.push_descriptor {
		return strings.clone(
			"Vulkan device lacks push descriptors required for LoRA adapters", allocator,
		)
	}
	if max_tokens <= 0 {
		return strings.clone("LoRA GPU runtime needs a positive token capacity", allocator)
	}
	if !lora_scale_is_valid(adapter.user_scale) {
		return strings.clone("LoRA GPU user scale must be finite and positive", allocator)
	}

	total_bytes := u64(0)
	max_rank := 0
	need_a: [vk.LORA_DELTA_FORMAT_COUNT]bool
	need_b: [vk.LORA_DELTA_FORMAT_COUNT]bool
	pairs := make(map[string]LoRA_Vk_Pair, allocator = allocator)
	committed := false
	new_storage: vk.Buffer
	new_tmp: vk.Buffer
	defer if !committed {
		if new_storage.handle != 0 {
			vk.destroy_buffer(ctx, &new_storage)
		}
		if new_tmp.handle != 0 {
			vk.destroy_buffer(ctx, &new_tmp)
		}
		for key in pairs {
			delete(key, allocator)
		}
		delete(pairs)
	}
	for key, pair in adapter.pairs {
		if pair.rank <= 0 || pair.rows <= 0 || pair.cols <= 0 ||
		   pair.rank > max(int)/pair.cols || pair.rows > max(int)/pair.rank {
			return fmt.aprintf("LoRA pair %q has invalid dimensions", key, allocator = allocator)
		}
		a_format, a_ok := lora_operand_format(pair.a_dtype)
		b_format, b_ok := lora_operand_format(pair.b_dtype)
		if !a_ok || !b_ok {
			return fmt.aprintf(
				"LoRA pair %q has unsupported Vulkan operand dtype A=%v B=%v",
				key, pair.a_dtype, pair.b_dtype, allocator = allocator,
			)
		}
		a_stride, a_stride_ok := lora_operand_row_bytes(a_format, pair.cols)
		b_stride, b_stride_ok := lora_operand_row_bytes(b_format, pair.rank)
		if !a_stride_ok || !b_stride_ok {
			return fmt.aprintf(
				"LoRA pair %q has a row that is not a whole number of device blocks",
				key, allocator = allocator,
			)
		}
		a_count := pair.rank*pair.cols
		b_count := pair.rows*pair.rank
		if !vk.lora_delta_operand_valid(
			a_format, a_count, len(pair.a_raw), len(pair.a),
		) || !vk.lora_delta_operand_valid(
			b_format, b_count, len(pair.b_raw), len(pair.b),
		) {
			return fmt.aprintf(
				"LoRA pair %q has malformed or undersized stored operands",
				key, allocator = allocator,
			)
		}
		if !lora_scale_is_valid(pair.scale*adapter.user_scale) {
			return fmt.aprintf("LoRA pair %q has a non-finite scale", key, allocator = allocator)
		}
		if pair.rank > int(max(u32)) || pair.rows > int(max(u32)) ||
		   pair.cols > int(max(u32)) || a_stride > int(max(u32)) ||
		   b_stride > int(max(u32)) {
			return fmt.aprintf(
				"LoRA pair %q exceeds the GPU operand range", key, allocator = allocator,
			)
		}
		a_bytes := u64(pair.rank) * u64(a_stride)
		b_bytes := u64(pair.rows) * u64(b_stride)
		total_bytes = (total_bytes + 15) & ~u64(15)
		if total_bytes > u64(max(u32)) || a_bytes > u64(max(u32))-total_bytes {
			return fmt.aprintf(
				"LoRA pair %q exceeds the GPU byte offset range", key, allocator = allocator,
			)
		}
		a_offset := total_bytes
		total_bytes += a_bytes
		total_bytes = (total_bytes + 15) & ~u64(15)
		if total_bytes > u64(max(u32)) || b_bytes > u64(max(u32))-total_bytes {
			return fmt.aprintf(
				"LoRA pair %q exceeds the GPU byte offset range", key, allocator = allocator,
			)
		}
		b_offset := total_bytes
		total_bytes += b_bytes
		cloned_key, _ := strings.clone(key, allocator)
		pairs[cloned_key] = LoRA_Vk_Pair{
			rank     = pair.rank,
			rows     = pair.rows,
			cols     = pair.cols,
			scale    = pair.scale,
			a_format = a_format,
			b_format = b_format,
			a_offset = u32(a_offset),
			b_offset = u32(b_offset),
			a_stride = u32(a_stride),
			b_stride = u32(b_stride),
		}
		need_a[int(a_format)] = true
		need_b[int(b_format)] = true
		max_rank = max(max_rank, pair.rank)
	}
	if total_bytes == 0 || max_rank <= 0 {
		return strings.clone("LoRA adapter has no usable tensor pairs", allocator)
	}
	if max_tokens > int(max(u32)) || max_tokens > max(int)/max_rank ||
	   max_tokens*max_rank > max(int)/size_of(f32) {
		return strings.clone("LoRA temporary capacity overflows", allocator)
	}
	if ensure_failure := lora_vk_ensure_pipelines(ctx, rt, need_a, need_b, allocator); ensure_failure != "" {
		return ensure_failure
	}
	if rt.ctx == nil {
		rt.ctx = ctx
		rt.allocator = allocator
	}
	if u64(len(pairs)) > u64(max(int)) {
		return strings.clone("LoRA pair count overflows", allocator)
	}
	if max_rank <= 0 {
		return strings.clone("LoRA adapter has no usable tensor pairs", allocator)
	}

	tmp_bytes := u64(max_tokens) * u64(max_rank) * size_of(f32)
	storage, storage_err := vk.create_buffer(
		ctx, total_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
	)
	if storage_err != .None {
		return fmt.aprintf(
			"cannot allocate LoRA GPU weights: %s", vk.vk_error_string(storage_err),
			allocator = allocator,
		)
	}
	new_storage = storage
	tmp, tmp_err := vk.create_buffer(
		ctx, tmp_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
	)
	if tmp_err != .None {
		return fmt.aprintf(
			"cannot allocate LoRA GPU scratch: %s", vk.vk_error_string(tmp_err),
			allocator = allocator,
		)
	}
	new_tmp = tmp
	staging_bytes := min(total_bytes, u64(16 << 20))
	staging, staging_err := vk.create_buffer(
		ctx, staging_bytes, .Staging, {.TRANSFER_SRC},
	)
	if staging_err != .None {
		return fmt.aprintf(
			"cannot allocate LoRA upload staging: %s", vk.vk_error_string(staging_err),
			allocator = allocator,
		)
	}
	defer vk.destroy_buffer(ctx, &staging)
	for key, pair in adapter.pairs {
		meta := pairs[key]
		if err := vk.lora_delta_upload_operand(
			ctx, &new_storage, &staging, u64(meta.a_offset), meta.a_format,
			pair.a_raw, pair.a, pair.rank*pair.cols,
		); err != .None {
			return fmt.aprintf(
				"cannot upload LoRA tensor %q A operand: %s",
				key, vk.vk_error_string(err), allocator = allocator,
			)
		}
		if err := vk.lora_delta_upload_operand(
			ctx, &new_storage, &staging, u64(meta.b_offset), meta.b_format,
			pair.b_raw, pair.b, pair.rows*pair.rank,
		); err != .None {
			return fmt.aprintf(
				"cannot upload LoRA tensor %q B operand: %s",
				key, vk.vk_error_string(err), allocator = allocator,
			)
		}
	}
	old_storage := rt.storage
	old_tmp := rt.tmp
	old_pairs := rt.pairs
	rt.storage = new_storage
	rt.tmp = new_tmp
	rt.pairs = pairs
	rt.tmp_tokens = max_tokens
	rt.tmp_rank = max_rank
	rt.user_scale = adapter.user_scale
	committed = true
	new_storage = {}
	new_tmp = {}
	pairs = nil
	if old_storage.handle != 0 {
		vk.destroy_buffer(ctx, &old_storage)
	}
	if old_tmp.handle != 0 {
		vk.destroy_buffer(ctx, &old_tmp)
	}
	if old_pairs != nil {
		for key in old_pairs {
			delete(key, rt.allocator)
		}
		delete(old_pairs)
	}
	return ""
}

// lora_vk_apply applies one adapter pair to a projection result. `src` is the
// projection input (tokens x cols), `dst` its output (tokens x rows); the
// tensor name follows the GGUF base name. A tensor the adapter does not target
// is a no-op.
lora_vk_apply :: proc(
	rt: ^LoRA_Vk_Runtime,
	command: ^vk.Command,
	name: string,
	src, dst: LoRA_Vk_View,
	tokens: int,
) -> vk.Vk_Error {
	if !lora_vk_active(rt) {
		return .None
	}
	pair, found := rt.pairs[name]
	if !found {
		return .None
	}
	if command == nil || tokens <= 0 || src.buffer == nil || dst.buffer == nil ||
	   src.buffer.handle == 0 || dst.buffer.handle == 0 ||
	   rt.storage.handle == 0 || rt.tmp.handle == 0 ||
	   src.offset_bytes % size_of(f32) != 0 || dst.offset_bytes % size_of(f32) != 0 ||
	   src.row_stride < pair.cols || dst.row_stride < pair.rows ||
	   tokens > rt.tmp_tokens || pair.rank > rt.tmp_rank ||
	   int(pair.a_format) >= vk.LORA_DELTA_FORMAT_COUNT ||
	   int(pair.b_format) >= vk.LORA_DELTA_FORMAT_COUNT ||
	   rt.pipeline_a[int(pair.a_format)].pipeline == 0 ||
	   rt.pipeline_b[int(pair.b_format)].pipeline == 0 {
		return .Invalid_Buffer_Size
	}
	src_stride_bytes := u64(src.row_stride) * size_of(f32)
	dst_stride_bytes := u64(dst.row_stride) * size_of(f32)
	if src.offset_bytes > u64(max(u32)) || dst.offset_bytes > u64(max(u32)) ||
	   src_stride_bytes > u64(max(u32)) || dst_stride_bytes > u64(max(u32)) ||
	   u64(pair.a_stride) > u64(max(u32)) || u64(pair.b_stride) > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}
	src_last := u128(src.offset_bytes) + u128(tokens - 1)*u128(src_stride_bytes) +
		u128(pair.cols)*u128(size_of(f32))
	dst_last := u128(dst.offset_bytes) + u128(tokens - 1)*u128(dst_stride_bytes) +
		u128(pair.rows)*u128(size_of(f32))
	if src_last > u128(src.buffer.size) || dst_last > u128(dst.buffer.size) {
		return .Invalid_Buffer_Size
	}
	a_span := u128(pair.a_offset) + u128(pair.rank)*u128(pair.a_stride)
	b_span := u128(pair.b_offset) + u128(pair.rows)*u128(pair.b_stride)
	tmp_span := u128(tokens)*u128(pair.rank)*u128(size_of(f32))
	if a_span > u128(rt.storage.size) || b_span > u128(rt.storage.size) ||
	   tmp_span > u128(rt.tmp.size) {
		return .Invalid_Buffer_Size
	}
	params := vk.LoRA_Delta_Params{
		tokens     = u32(tokens),
		rows       = u32(pair.rows),
		cols       = u32(pair.cols),
		rank       = u32(pair.rank),
		a_offset   = pair.a_offset,
		b_offset   = pair.b_offset,
		src_offset = u32(src.offset_bytes),
		dst_offset = u32(dst.offset_bytes),
		tmp_offset = 0,
		a_stride   = pair.a_stride,
		b_stride   = pair.b_stride,
		src_stride = u32(src_stride_bytes),
		dst_stride = u32(dst_stride_bytes),
		tmp_stride = u32(pair.rank * size_of(f32)),
		scale      = pair.scale * rt.user_scale,
	}
	ranges := [5]vk.Buffer_Range{
		{buffer = &rt.storage},
		{buffer = &rt.storage},
		{buffer = src.buffer},
		{buffer = dst.buffer},
		{buffer = &rt.tmp},
	}
	return vk.lora_delta_dispatch(
		command,
		&rt.pipeline_a[int(pair.a_format)],
		&rt.pipeline_b[int(pair.b_format)],
		ranges[:],
		params,
	)
}
