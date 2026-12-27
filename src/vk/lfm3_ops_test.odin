package vk

// RX 580 (RADV POLARIS10, Wave64) parity tests for the non-GEMV LFM3 compute
// shaders. Every kernel is dispatched on the real GPU and compared against the
// portable CPU reference in src/cpu and the GGML dequantizer in src/quant.
//
// The imports below exist only in this test file so the src/vk library keeps
// its small acyclic dependency set.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../cpu"
import "../quant"

// Push-constant mirrors of the layout(push_constant) blocks in each shader.
@(private)
Lfm3_RMS_Norm_Params :: struct #packed {
	n:              u32,
	has_residual:   u32,
	write_residual: u32,
	eps:            f32,
}

@(private)
Lfm3_QK_Params :: struct #packed {
	n_tokens:     u32,
	n_head:       u32,
	n_head_kv:    u32,
	head_dim:     u32,
	n_rot:        u32,
	pos_base:     u32,
	has_factors:  u32,
	kv_type_k:    u32,
	kv_type_v:    u32,
	kv_ring_mask: u32,
	freq_base:    f32,
	eps:          f32,
}

@(private)
Lfm3_Attn_Params :: struct #packed {
	n_tokens:     u32,
	n_head:       u32,
	n_head_kv:    u32,
	head_dim:     u32,
	start_pos:    u32,
	swa_window:   u32,
	has_gate:     u32,
	kv_type_k:    u32,
	kv_type_v:    u32,
	kv_ring_mask: u32,
	scale:        f32,
	n_rot:        u32,
	fused:        u32,
	has_factors:  u32,
	freq_base:    f32,
	eps:          f32,
	splits:       u32,
	// attn_gqa AttnExt Bias Table row length; 0 for LFM3.
	rel_rows:     u32,
}

@(private)
Lfm3_Shortconv_Params :: struct #packed {
	n_tokens: u32,
	d_inner:  u32,
	l_cache:  u32,
}

@(private)
Lfm3_Count_Params :: struct #packed {
	count: u32,
}

@(private)
Lfm3_Embed_Params :: struct #packed {
	n_tokens: u32,
	n_embd:   u32,
}

#assert(size_of(Lfm3_RMS_Norm_Params) == 16)
#assert(size_of(Lfm3_QK_Params) == 48)
#assert(size_of(Lfm3_Attn_Params) == 72)
#assert(size_of(Lfm3_Shortconv_Params) == 12)
#assert(size_of(Lfm3_Count_Params) == 4)
#assert(size_of(Lfm3_Embed_Params) == 8)

// LFM3 geometry used by every case below.
LFM3_N_EMBD :: 2048
LFM3_N_FF :: 7680
LFM3_N_HEAD :: 16
LFM3_N_HEAD_KV :: 4
LFM3_HEAD_DIM :: 128
LFM3_ROPE_DIMS :: 128
LFM3_ROPE_BASE_FULL :: f32(1.0e6)
LFM3_ROPE_BASE_SWA :: f32(1.0e4)
LFM3_RMS_EPS :: f32(1.0e-5)

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

// The context that the running test shares between its cases. Opening a device per
// case cost more than all the kernels and their CPU references together.
@(private = "file", thread_local)
lfm3_shared: ^Compute_Context

// lfm3_share_context opens one context for every case of the calling test.
@(private = "file", deferred_none = lfm3_unshare_context)
lfm3_share_context :: proc() {
	ctx := new(Compute_Context)
	if vk_init(ctx) != .None {
		// Each case reports the missing device itself.
		free(ctx)
		return
	}
	lfm3_shared = ctx
}

@(private = "file")
lfm3_unshare_context :: proc() {
	if lfm3_shared != nil {
		vk_destroy(lfm3_shared)
		free(lfm3_shared)
		lfm3_shared = nil
	}
}

@(private)
Lfm3_Gpu :: struct {
	ctx:      ^Compute_Context,
	owned:    bool,
	shader:   Shader_Bytecode,
	pipeline: Compute_Pipeline,
	set:      vulkan.DescriptorSet,
}

@(private)
lfm3_gpu_destroy :: proc(gpu: ^Lfm3_Gpu) {
	destroy_compute_pipeline(gpu.ctx, &gpu.pipeline)
	destroy_shader(&gpu.shader)
	if gpu.owned {
		vk_destroy(gpu.ctx)
		free(gpu.ctx)
	} else {
		vulkan.ResetDescriptorPool(gpu.ctx.device, gpu.ctx.descriptor_pool, {})
	}
}

@(private)
lfm3_gpu_begin :: proc(
	t: ^testing.T,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> (gpu: Lfm3_Gpu, ok: bool) {
	gpu.ctx = lfm3_shared
	if gpu.ctx == nil {
		gpu.ctx = new(Compute_Context)
		gpu.owned = true
		if err := vk_init(gpu.ctx); err != .None {
			fmt.printfln("skipping GPU test: %s", vk_error_string(err))
			free(gpu.ctx)
			return {}, false
		}
	}
	shader, shader_err := load_shader(shader_name, ctx = gpu.ctx)
	if shader_err != .None {
		fmt.printfln(
			"skipping GPU test: %s; run `mise run shaders` first",
			vk_error_string(shader_err),
		)
		lfm3_gpu_destroy(&gpu)
		return gpu, false
	}
	gpu.shader = shader

	pipeline, pipeline_err := create_compute_pipeline(
		gpu.ctx,
		gpu.shader,
		bindings,
		push_size,
	)
	if pipeline_err != .None {
		testing.expectf(t, false, "%s: %s", shader_name, vk_error_string(pipeline_err))
		lfm3_gpu_destroy(&gpu)
		return gpu, false
	}
	gpu.pipeline = pipeline

	set, set_err := allocate_descriptor_set(gpu.ctx, &gpu.pipeline)
	if set_err != .None {
		testing.expectf(t, false, "%s: %s", shader_name, vk_error_string(set_err))
		lfm3_gpu_destroy(&gpu)
		return gpu, false
	}
	gpu.set = set
	return gpu, true
}

@(private)
lfm3_upload_f32 :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	values: []f32,
) -> (Buffer, bool) {
	buffer, create_err := create_buffer(
		ctx,
		u64(len(values))*size_of(f32),
		.Device_Local,
	)
	if create_err != .None {
		testing.expectf(t, false, "create_buffer: %s", vk_error_string(create_err))
		return {}, false
	}
	if upload_err := upload_bytes(ctx, &buffer, slice.to_bytes(values)); upload_err != .None {
		testing.expectf(t, false, "upload_bytes: %s", vk_error_string(upload_err))
		destroy_buffer(ctx, &buffer)
		return {}, false
	}
	return buffer, true
}

@(private)
lfm3_upload_raw :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	bytes: []u8,
) -> (Buffer, bool) {
	buffer, create_err := create_buffer(ctx, u64(len(bytes)), .Device_Local)
	if create_err != .None {
		testing.expectf(t, false, "create_buffer: %s", vk_error_string(create_err))
		return {}, false
	}
	if upload_err := upload_bytes(ctx, &buffer, bytes); upload_err != .None {
		testing.expectf(t, false, "upload_bytes: %s", vk_error_string(upload_err))
		destroy_buffer(ctx, &buffer)
		return {}, false
	}
	return buffer, true
}

@(private)
lfm3_download_f32 :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	count: int,
) -> (values: []f32, ok: bool) {
	values = make([]f32, count)
	if err := download_bytes(ctx, buffer, slice.to_bytes(values)); err != .None {
		testing.expectf(t, false, "download_bytes: %s", vk_error_string(err))
		delete(values)
		return nil, false
	}
	return values, true
}

@(private)
lfm3_download_raw :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	count: int,
) -> (values: []u8, ok: bool) {
	values = make([]u8, count)
	if err := download_bytes(ctx, buffer, values); err != .None {
		testing.expectf(t, false, "download_bytes: %s", vk_error_string(err))
		delete(values)
		return nil, false
	}
	return values, true
}

@(private)
lfm3_dispatch :: proc(
	t: ^testing.T,
	gpu: ^Lfm3_Gpu,
	buffers: []^Buffer,
	push: rawptr,
	push_size: u32,
	groups_x, groups_y, groups_z: u32,
) -> bool {
	return lfm3_dispatch_pipeline(t, gpu.ctx, &gpu.pipeline, gpu.set, buffers, push, push_size, groups_x, groups_y, groups_z)
}

// lfm3_dispatch_pipeline records, submits and waits for one dispatch of `pipeline`.
@(private)
lfm3_dispatch_pipeline :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	set: vulkan.DescriptorSet,
	buffers: []^Buffer,
	push: rawptr,
	push_size: u32,
	groups_x, groups_y, groups_z: u32,
) -> bool {
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	cmd_bind_pipeline(&command, pipeline)
	if bind_err := cmd_bind_buffers(&command, set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "cmd_bind_buffers: %s", vk_error_string(bind_err))
		return false
	}
	cmd_push_constants(&command, pipeline, push, push_size)
	cmd_dispatch(&command, groups_x, groups_y, groups_z)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "submit: %s", vk_error_string(submit_err))
		return false
	}
	return true
}

// ---------------------------------------------------------------------------
// Host-side references
// ---------------------------------------------------------------------------

@(private)
lfm3_rand :: proc(state: ^u32) -> f32 {
	state^ = state^*1664525 + 1013904223
	return f32(state^ >> 8)*(2.0/f32(1 << 24)) - 1.0
}

@(private)
lfm3_rand_u32 :: proc(state: ^u32) -> u32 {
	state^ = state^*1664525 + 1013904223
	return state^
}

@(private)
lfm3_fill_random :: proc(data: []f32, seed: u32) {
	state := seed
	for &value in data {
		value = lfm3_rand(&state)
	}
}

@(private)
lfm3_expect_close :: proc(
	t: ^testing.T,
	got, want: []f32,
	tolerance: f32,
	label: string,
) {
	if len(got) < len(want) {
		testing.expectf(
			t,
			false,
			"%s: got %d elements, want %d",
			label,
			len(got),
			len(want),
		)
		return
	}
	max_error: f32
	worst := 0
	for i in 0 ..< len(want) {
		error := math.abs(got[i]-want[i])
		if error > max_error {
			max_error = error
			worst = i
		}
	}
	testing.expectf(
		t,
		max_error < tolerance,
		"%s: max_abs_err %v at %d (got %v want %v), limit %v",
		label,
		max_error,
		worst,
		got[worst],
		want[worst],
		tolerance,
	)
}

// lfm3_kv_device_rows quantizes rows of `dim` values to the device KV layout of
// `dtype` (quant.kv_device_row_bytes per row), as the typed shaders store them.
@(private)
lfm3_kv_device_rows :: proc(dtype: quant.KV_Cache_Type, values: []f32, dim: int) -> []u8 {
	rows := len(values)/dim
	stride := quant.kv_device_row_bytes(dtype, dim)
	ggml := make([]u8, quant.kv_row_bytes(dtype, dim))
	defer delete(ggml)
	out := make([]u8, rows*stride)
	for row in 0 ..< rows {
		quant.quantize_kv_row(dtype, values[row*dim:][:dim], ggml)
		quant.kv_row_to_device(dtype, ggml, out[row*stride:][:stride])
	}
	return out
}

// lfm3_kv_device_decode expands a device KV image of `dtype` with rows of `dim`
// values into floats.
@(private)
lfm3_kv_device_decode :: proc(dtype: quant.KV_Cache_Type, bytes: []u8, dim: int) -> []f32 {
	stride := quant.kv_device_row_bytes(dtype, dim)
	rows := len(bytes)/stride
	ggml := make([]u8, quant.kv_row_bytes(dtype, dim))
	defer delete(ggml)
	values := make([]f32, rows*dim)
	for row in 0 ..< rows {
		quant.kv_row_from_device(dtype, bytes[row*stride:][:stride], ggml)
		quant.dequantize_kv_row(dtype, ggml, values[row*dim:][:dim])
	}
	return values
}

// LFM3_KV_ERROR bounds the quantization error of one value relative to the
// largest magnitude of its 32-value block (see quant.kv_row_round_trip).
@(private)
LFM3_KV_ERROR := [quant.KV_Cache_Type]f32{
	.Auto = 0, .F32 = 0, .F16 = 0.001, .BF16 = 0.008, .Q8_0 = 0.005,
	.Q4_0 = 0.126, .Q4_1 = 0.068, .Q5_0 = 0.064, .Q5_1 = 0.034, .IQ4_NL = 0.112,
}

// lfm3_expect_kv_store checks a GPU-stored KV image against the exact values
// `want`: every value lies within the format's quantization error, and nearly
// every value decodes to what quant.quantize_kv_row picks (rounding ties and
// f16 scale rounding may move a few codes by one step).
@(private)
lfm3_expect_kv_store :: proc(t: ^testing.T, dtype: quant.KV_Cache_Type, got_bytes: []u8, want: []f32, dim: int, label: string) {
	got := lfm3_kv_device_decode(dtype, got_bytes, dim)
	defer delete(got)
	cpu_bytes := lfm3_kv_device_rows(dtype, want, dim)
	defer delete(cpu_bytes)
	cpu_values := lfm3_kv_device_decode(dtype, cpu_bytes, dim)
	defer delete(cpu_values)
	if !testing.expectf(t, len(got) == len(want), "%s %v: %d values, want %d", label, dtype, len(got), len(want)) {
		return
	}
	differing := 0
	for block := 0; block < len(want); block += 32 {
		peak: f32
		for value in want[block:][:32] {
			peak = max(peak, abs(value))
		}
		for index in block ..< block+32 {
			error := abs(got[index]-want[index])
			if !testing.expectf(t, error <= LFM3_KV_ERROR[dtype]*peak + 1e-4, "%s %v[%d]: got %v want %v", label, dtype, index, got[index], want[index]) {
				return
			}
			if abs(got[index]-cpu_values[index]) > 1e-3*peak + 1e-6 {
				differing += 1
			}
		}
	}
	testing.expectf(t, differing*100 <= len(want), "%s %v: %d of %d values differ from the CPU quantization", label, dtype, differing, len(want))
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

@(private)
lfm3_run_rms_norm :: proc(
	t: ^testing.T,
	n_tokens, n: int,
	has_residual, write_residual: u32,
	seed: u32,
) {
	gpu, ok := lfm3_gpu_begin(
		t,
		"norm_rms.spv",
		4,
		u32(size_of(Lfm3_RMS_Norm_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	count := n_tokens*n
	x := make([]f32, count)
	defer delete(x)
	residual := make([]f32, count)
	defer delete(residual)
	weight := make([]f32, n)
	defer delete(weight)
	lfm3_fill_random(x, seed)
	lfm3_fill_random(residual, seed+1)
	lfm3_fill_random(weight, seed+2)

	x_reference := make([]f32, count)
	defer delete(x_reference)
	copy(x_reference, x)
	y_reference := make([]f32, count)
	defer delete(y_reference)
	row := make([]f32, n)
	defer delete(row)
	for token in 0 ..< n_tokens {
		for i in 0 ..< n {
			value := x_reference[token*n+i]
			if has_residual != 0 {
				value += residual[token*n+i]
			}
			row[i] = value
		}
		cpu.rms_norm(
			y_reference[token*n:(token+1)*n],
			row,
			weight,
			LFM3_RMS_EPS,
		)
		if write_residual != 0 {
			copy(x_reference[token*n:(token+1)*n], row)
		}
	}

	buffer_x, x_ok := lfm3_upload_f32(t, gpu.ctx, x)
	if !x_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_x)
	buffer_residual, residual_ok := lfm3_upload_f32(t, gpu.ctx, residual)
	if !residual_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_residual)
	buffer_weight, weight_ok := lfm3_upload_f32(t, gpu.ctx, weight)
	if !weight_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_weight)
	zeros := make([]f32, count)
	defer delete(zeros)
	buffer_y, y_ok := lfm3_upload_f32(t, gpu.ctx, zeros)
	if !y_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_y)

	params := Lfm3_RMS_Norm_Params {
		n              = u32(n),
		has_residual   = has_residual,
		write_residual = write_residual,
		eps            = LFM3_RMS_EPS,
	}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer{&buffer_x, &buffer_residual, &buffer_weight, &buffer_y},
		&params,
		u32(size_of(params)),
		u32(n_tokens),
		1,
		1,
	)
	if !dispatching {
		return
	}

	y_got, y_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_y, count)
	if !y_got_ok {
		return
	}
	defer delete(y_got)
	lfm3_expect_close(t, y_got, y_reference, 1e-4, "rms_norm y")

	if write_residual != 0 {
		x_got, x_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_x, count)
		if !x_got_ok {
			return
		}
		defer delete(x_got)
		lfm3_expect_close(t, x_got, x_reference, 1e-4, "rms_norm fused residual x")
	}
}

@(test)
lfm3_rms_norm_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_rms_norm(t, 1, LFM3_N_EMBD, 0, 0, 0x1001)
	lfm3_run_rms_norm(t, 5, LFM3_N_EMBD, 0, 0, 0x1002)
	lfm3_run_rms_norm(t, 5, LFM3_N_EMBD, 1, 0, 0x1003)
	lfm3_run_rms_norm(t, 1, LFM3_N_EMBD, 1, 1, 0x1004)
	lfm3_run_rms_norm(t, 5, LFM3_N_EMBD, 1, 1, 0x1005)
}

// ---------------------------------------------------------------------------
// Q/K RMSNorm + NEOX RoPE + KV cache store
// ---------------------------------------------------------------------------

@(private)
lfm3_run_qk_rope_kv :: proc(
	t: ^testing.T,
	n_tokens, position_base: int,
	has_factors: u32,
	key_type, value_type: quant.KV_Cache_Type,
	seed: u32,
	ring_slots := 0,
) {
	typed := key_type != .F16 || value_type != .F16
	gpu, ok := lfm3_gpu_begin(
		t,
		typed ? "qk_norm_rope_typed.spv" : "qk_norm_rope.spv",
		8,
		u32(size_of(Lfm3_QK_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	kv_dim := LFM3_N_HEAD_KV*LFM3_HEAD_DIM
	q_dim := LFM3_N_HEAD*LFM3_HEAD_DIM
	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	q_norm := make([]f32, LFM3_HEAD_DIM)
	defer delete(q_norm)
	k_norm := make([]f32, LFM3_HEAD_DIM)
	defer delete(k_norm)
	factors := make([]f32, LFM3_ROPE_DIMS/2)
	defer delete(factors)
	lfm3_fill_random(q, seed)
	lfm3_fill_random(k, seed+1)
	lfm3_fill_random(v, seed+2)
	lfm3_fill_random(q_norm, seed+3)
	lfm3_fill_random(k_norm, seed+4)
	for &factor, i in factors {
		factor = i < len(factors)/2 ? 1.0 : 1.0e30
	}

	freq_base := has_factors != 0 ? LFM3_ROPE_BASE_FULL : LFM3_ROPE_BASE_SWA
	active_factors: []f32
	if has_factors != 0 {
		active_factors = factors
	}

	q_reference := make([]f32, len(q))
	defer delete(q_reference)
	copy(q_reference, q)

	// The cache rows the shader must store, in exact floats.
	max_seq := position_base+n_tokens
	if ring_slots > 0 {
		max_seq = ring_slots
	}
	k_want := make([]f32, max_seq*kv_dim)
	defer delete(k_want)
	v_want := make([]f32, max_seq*kv_dim)
	defer delete(v_want)
	for token in 0 ..< n_tokens {
		pos := position_base+token
		q_row := q_reference[token*q_dim:(token+1)*q_dim]
		cpu.rms_norm_heads(q_row, q_norm, LFM3_N_HEAD, LFM3_HEAD_DIM, LFM3_RMS_EPS)
		cpu.rope_neox_heads(q_row, pos, LFM3_N_HEAD, LFM3_HEAD_DIM, LFM3_ROPE_DIMS, freq_base, active_factors)

		slot := pos % max_seq
		k_row := k_want[slot*kv_dim:][:kv_dim]
		copy(k_row, k[token*kv_dim:][:kv_dim])
		cpu.rms_norm_heads(k_row, k_norm, LFM3_N_HEAD_KV, LFM3_HEAD_DIM, LFM3_RMS_EPS)
		cpu.rope_neox_heads(k_row, pos, LFM3_N_HEAD_KV, LFM3_HEAD_DIM, LFM3_ROPE_DIMS, freq_base, active_factors)
		copy(v_want[slot*kv_dim:][:kv_dim], v[token*kv_dim:][:kv_dim])
	}

	buffer_q, q_ok := lfm3_upload_f32(t, gpu.ctx, q)
	if !q_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_q)
	buffer_k, k_ok := lfm3_upload_f32(t, gpu.ctx, k)
	if !k_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_k)
	buffer_v, v_ok := lfm3_upload_f32(t, gpu.ctx, v)
	if !v_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_v)
	buffer_q_norm, q_norm_ok := lfm3_upload_f32(t, gpu.ctx, q_norm)
	if !q_norm_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_q_norm)
	buffer_k_norm, k_norm_ok := lfm3_upload_f32(t, gpu.ctx, k_norm)
	if !k_norm_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_k_norm)
	buffer_factors, factors_ok := lfm3_upload_f32(t, gpu.ctx, factors)
	if !factors_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_factors)
	k_cache := make([]u8, max_seq*quant.kv_device_row_bytes(key_type, kv_dim))
	defer delete(k_cache)
	v_cache := make([]u8, max_seq*quant.kv_device_row_bytes(value_type, kv_dim))
	defer delete(v_cache)
	buffer_k_cache, k_cache_ok := lfm3_upload_raw(t, gpu.ctx, k_cache)
	if !k_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_k_cache)
	buffer_v_cache, v_cache_ok := lfm3_upload_raw(t, gpu.ctx, v_cache)
	if !v_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_v_cache)

	params := Lfm3_QK_Params {
		n_tokens     = u32(n_tokens),
		n_head       = LFM3_N_HEAD,
		n_head_kv    = LFM3_N_HEAD_KV,
		head_dim     = LFM3_HEAD_DIM,
		n_rot        = LFM3_ROPE_DIMS,
		pos_base     = u32(position_base),
		kv_ring_mask = ring_slots > 0 ? u32(ring_slots - 1) : 0,
		has_factors  = has_factors,
		kv_type_k    = u32(key_type),
		kv_type_v    = u32(value_type),
		freq_base    = freq_base,
		eps          = LFM3_RMS_EPS,
	}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer {
			&buffer_q,
			&buffer_k,
			&buffer_v,
			&buffer_q_norm,
			&buffer_k_norm,
			&buffer_factors,
			&buffer_k_cache,
			&buffer_v_cache,
		},
		&params,
		u32(size_of(params)),
		u32(n_tokens*(LFM3_N_HEAD+LFM3_N_HEAD_KV)),
		1,
		1,
	)
	if !dispatching {
		return
	}

	q_got, q_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_q, len(q))
	if !q_got_ok {
		return
	}
	defer delete(q_got)
	lfm3_expect_close(t, q_got, q_reference, 1e-4, "qk norm+rope q")

	k_cache_got, k_got_ok := lfm3_download_raw(t, gpu.ctx, &buffer_k_cache, len(k_cache))
	if !k_got_ok {
		return
	}
	defer delete(k_cache_got)
	v_cache_got, v_got_ok := lfm3_download_raw(t, gpu.ctx, &buffer_v_cache, len(v_cache))
	if !v_got_ok {
		return
	}
	defer delete(v_cache_got)
	lfm3_expect_kv_store(t, key_type, k_cache_got, k_want, kv_dim, "qk norm+rope k cache")
	lfm3_expect_kv_store(t, value_type, v_cache_got, v_want, kv_dim, "qk norm+rope v cache")
}

@(test)
lfm3_qk_norm_rope_kv_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_qk_rope_kv(t, 1, 300, 1, .F32, .F32, 0x2001)
	lfm3_run_qk_rope_kv(t, 5, 300, 1, .F32, .F32, 0x2002)
	lfm3_run_qk_rope_kv(t, 5, 300, 0, .F32, .F32, 0x2003)
	lfm3_run_qk_rope_kv(t, 1, 7, 0, .F32, .F32, 0x2004)
	lfm3_run_qk_rope_kv(t, 5, 382, 0, .F32, .F32, 0x2005, 128)
	lfm3_run_qk_rope_kv(t, 5, 300, 1, .F16, .F16, 0x2006)
	lfm3_run_qk_rope_kv(t, 5, 382, 0, .F16, .F16, 0x2007, 128)
}

// Every KV cache type, alone, mixed between K and V, and wrapping a ring.
@(test)
lfm3_qk_norm_rope_kv_types_match_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	for dtype in quant.KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		lfm3_run_qk_rope_kv(t, 5, 300, 1, dtype, dtype, 0x2100 + u32(dtype))
	}
	lfm3_run_qk_rope_kv(t, 5, 300, 0, .Q8_0, .Q4_0, 0x2111)
	lfm3_run_qk_rope_kv(t, 3, 40, 1, .F16, .Q8_0, 0x2112)
	lfm3_run_qk_rope_kv(t, 3, 40, 1, .Q5_1, .IQ4_NL, 0x2113)
	lfm3_run_qk_rope_kv(t, 5, 382, 0, .Q4_1, .Q5_0, 0x2114, 128)
	lfm3_run_qk_rope_kv(t, 5, 382, 0, .BF16, .Q8_0, 0x2115, 128)
}

// ---------------------------------------------------------------------------
// GQA attention
// ---------------------------------------------------------------------------

// Lfm3_Attn_Case holds one attention case's inputs and its CPU reference: the
// device KV images of every row (ring-folded when the window is shorter than
// the sequence) and the output computed from exactly the values they decode to.
@(private)
Lfm3_Attn_Case :: struct {
	q, gate, reference: []f32,
	k_cache, v_cache:   []u8,
	ring_mask:          u32,
	scale:              f32,
}

@(private)
lfm3_attn_case_destroy :: proc(c: ^Lfm3_Attn_Case) {
	delete(c.q)
	delete(c.gate)
	delete(c.reference)
	delete(c.k_cache)
	delete(c.v_cache)
}

@(private)
lfm3_attn_case_make :: proc(
	n_tokens, start_pos, swa_window: int,
	has_gate: u32,
	key_type, value_type: quant.KV_Cache_Type,
	seed: u32,
	head_dim: int,
	n_head := LFM3_N_HEAD,
	n_head_kv := LFM3_N_HEAD_KV,
) -> (c: Lfm3_Attn_Case) {
	kv_dim := n_head_kv*head_dim
	q_dim := n_head*head_dim
	max_seq := start_pos+n_tokens

	// Every key and value row, prior positions first, quantized to the cache
	// types; the CPU reference attends over the values they decode to.
	keys := make([]f32, max_seq*kv_dim)
	defer delete(keys)
	values := make([]f32, max_seq*kv_dim)
	defer delete(values)
	lfm3_fill_random(keys[:start_pos*kv_dim], seed)
	lfm3_fill_random(values[:start_pos*kv_dim], seed+1)
	lfm3_fill_random(keys[start_pos*kv_dim:], seed+2)
	lfm3_fill_random(values[start_pos*kv_dim:], seed+3)
	c.k_cache = lfm3_kv_device_rows(key_type, keys, kv_dim)
	c.v_cache = lfm3_kv_device_rows(value_type, values, kv_dim)
	k_decoded := lfm3_kv_device_decode(key_type, c.k_cache, kv_dim)
	defer delete(k_decoded)
	v_decoded := lfm3_kv_device_decode(value_type, c.v_cache, kv_dim)
	defer delete(v_decoded)

	cache: cpu.KV_Cache
	ensure(cpu.kv_cache_init(&cache, max_seq, n_head_kv, head_dim, .F32) == nil)
	defer cpu.kv_cache_destroy(&cache)
	for pos in 0 ..< start_pos {
		cpu.kv_cache_store(&cache, pos, k_decoded[pos*kv_dim:][:kv_dim], v_decoded[pos*kv_dim:][:kv_dim])
	}

	c.q = make([]f32, n_tokens*q_dim)
	lfm3_fill_random(c.q, seed+4)
	cfg := cpu.attention_config(n_head, n_head_kv, head_dim, swa_window)
	c.scale = cfg.scale
	c.reference = make([]f32, n_tokens*q_dim)
	new_k := k_decoded[start_pos*kv_dim:]
	new_v := v_decoded[start_pos*kv_dim:]
	if n_tokens == 1 {
		cpu.gqa_attention_step(c.reference, c.q, new_k, new_v, &cache, start_pos, cfg)
	} else {
		cpu.gqa_attention_prefill(c.reference, c.q, new_k, new_v, &cache, start_pos, n_tokens, cfg)
	}
	c.gate = make([]f32, n_tokens*n_head)
	lfm3_fill_random(c.gate, seed+5)
	if has_gate != 0 {
		for token in 0 ..< n_tokens {
			cpu.sigmoid_mul_heads(
				c.reference[token*q_dim:(token+1)*q_dim],
				c.gate[token*n_head:(token+1)*n_head],
				n_head,
				head_dim,
			)
		}
	}

	// Fold the rows into a power-of-two ring as the engine does for SWA layers.
	slots := math.next_power_of_two(swa_window + n_tokens)
	if swa_window > 0 && slots < max_seq {
		c.ring_mask = u32(slots - 1)
		caches := [2]^[]u8{&c.k_cache, &c.v_cache}
		for cache_bytes in caches {
			stride := len(cache_bytes^) / max_seq
			ring := make([]u8, slots * stride)
			for pos in max_seq - slots ..< max_seq {
				copy(ring[(pos % slots) * stride:][:stride], cache_bytes[pos * stride:][:stride])
			}
			delete(cache_bytes^)
			cache_bytes^ = ring
		}
	}
	return
}

@(private)
lfm3_run_attention :: proc(
	t: ^testing.T,
	n_tokens, start_pos, swa_window: int,
	has_gate: u32,
	key_type, value_type: quant.KV_Cache_Type,
	seed: u32,
	prefill_shader := "",
	head_dim := LFM3_HEAD_DIM,
	n_head := LFM3_N_HEAD,
	n_head_kv := LFM3_N_HEAD_KV,
) {
	typed := key_type != .F16 || value_type != .F16
	shader_name := typed ? "attn_gqa_decode_typed.spv" : "attn_gqa_decode.spv"
	bindings := 10
	push_size := u32(size_of(Lfm3_Attn_Params))
	groups := u32(n_tokens * n_head)
	if prefill_shader != "" {
		shader_name = prefill_shader
		bindings = 5
		groups = u32(((n_tokens + 31) / 32) * n_head)
		if prefill_shader == "attn_gqa_prefill_dim128.spv" || prefill_shader == "attn_gqa_prefill_dim128_portable.spv" {
			heads, rows := attn_dim128_tile(u32(n_head), u32(n_head_kv), u32(n_tokens))
			groups = u32(n_head) / heads * ((u32(n_tokens) + rows - 1) / rows)
		}
	}
	gpu, ok := lfm3_gpu_begin(t, shader_name, bindings, push_size)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	c := lfm3_attn_case_make(n_tokens, start_pos, swa_window, has_gate, key_type, value_type, seed, head_dim, n_head, n_head_kv)
	defer lfm3_attn_case_destroy(&c)

	buffer_q, q_ok := lfm3_upload_f32(t, gpu.ctx, c.q)
	if !q_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_q)
	out_host := make([]f32, len(c.reference))
	defer delete(out_host)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, out_host)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)
	buffer_k_cache, k_cache_ok := lfm3_upload_raw(t, gpu.ctx, c.k_cache)
	if !k_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_k_cache)
	buffer_v_cache, v_cache_ok := lfm3_upload_raw(t, gpu.ctx, c.v_cache)
	if !v_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_v_cache)
	buffer_gate, gate_ok := lfm3_upload_f32(t, gpu.ctx, c.gate)
	if !gate_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_gate)

	dummy_vals := [1]f32{0}
	buffer_dummy, dummy_ok := lfm3_upload_f32(t, gpu.ctx, dummy_vals[:])
	if !dummy_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_dummy)

	params := Lfm3_Attn_Params {
		n_tokens     = u32(n_tokens),
		n_head       = u32(n_head),
		n_head_kv    = u32(n_head_kv),
		head_dim     = u32(head_dim),
		start_pos    = u32(start_pos),
		swa_window   = u32(swa_window),
		kv_ring_mask = c.ring_mask,
		has_gate     = has_gate,
		kv_type_k    = u32(key_type),
		kv_type_v    = u32(value_type),
		scale        = c.scale,
	}
	buffers := [?]^Buffer{
		&buffer_q, &buffer_out, &buffer_k_cache, &buffer_v_cache, &buffer_gate,
		&buffer_dummy, &buffer_dummy, &buffer_dummy, &buffer_dummy, &buffer_dummy,
	}
	dispatching := lfm3_dispatch(t, &gpu, buffers[:bindings], &params, push_size, groups, 1, 1)
	if !dispatching {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, len(c.reference))
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	label := fmt.tprintf("gqa attention out (%s, K %v, V %v)", shader_name, key_type, value_type)
	for value, index in out_got {
		if math.is_nan(value) {
			testing.expectf(t, false, "%s: NaN at %d", label, index)
			return
		}
	}
	lfm3_expect_close(t, out_got, c.reference, 1e-4, label)
}

@(test)
lfm3_gqa_attention_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	// Decode: one query token against a full 256-key sliding window.
	lfm3_run_attention(t, 1, 300, 256, 0, .F32, .F32, 0x3001)
	// Prefill: five query tokens, sliding window and the attention gate.
	lfm3_run_attention(t, 5, 300, 256, 1, .F32, .F32, 0x3002)
	// Full causal attention, gated decode.
	lfm3_run_attention(t, 1, 17, 0, 1, .F32, .F32, 0x3003)
	// Full causal prefill reading a packed F16 KV cache.
	lfm3_run_attention(t, 5, 64, 0, 0, .F16, .F16, 0x3004)
	lfm3_run_attention(t, 1, 4098, 0, 1, .F16, .F16, 0x3005)
	lfm3_run_attention(t, 1, 1541, 256, 1, .F16, .F16, 0x3006)
	lfm3_run_attention(t, 1, 387, 64, 1, .F16, .F16, 0x3007, "", 64)
}

// The typed decode kernel reads every KV cache type, mixed K and V types, a
// wrapped SWA ring, and the paired-head path of long full-attention decode.
@(test)
lfm3_gqa_attention_types_match_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	for dtype in quant.KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		lfm3_run_attention(t, 1, 300, 0, 1, dtype, dtype, 0x3200 + u32(dtype))
		lfm3_run_attention(t, 1, 1541, 256, 1, dtype, dtype, 0x3210 + u32(dtype))
	}
	lfm3_run_attention(t, 1, 4098, 0, 1, .Q8_0, .Q8_0, 0x3221)
	lfm3_run_attention(t, 1, 4098, 0, 1, .Q8_0, .Q4_0, 0x3222)
	lfm3_run_attention(t, 1, 1541, 256, 0, .F16, .Q8_0, 0x3223)
	lfm3_run_attention(t, 1, 300, 0, 1, .Q5_1, .IQ4_NL, 0x3224)
	lfm3_run_attention(t, 1, 300, 0, 1, .BF16, .Q5_0, 0x3225)
	lfm3_run_attention(t, 1, 387, 64, 1, .Q4_1, .Q8_0, 0x3226, "", 64)
}

@(test)
lfm3_prefill_decode_fallback_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_attention(t, 37, 47, 0, 1, .F16, .F16, 0x3101)
	lfm3_run_attention(t, 37, 47, 17, 1, .F16, .F16, 0x3102)
	lfm3_run_attention(t, 37, 47, 17, 0, .F32, .F32, 0x3103)
	lfm3_run_attention(t, 37, 47, 17, 1, .F16, .F16, 0x3104, "", 64)
	lfm3_run_attention(t, 37, 47, 17, 1, .Q8_0, .Q4_0, 0x3105)
	lfm3_run_attention(t, 37, 47, 0, 1, .IQ4_NL, .Q5_1, 0x3106, "", 64)
}

@(test)
lfm3_prefill_value_prefetch_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	shaders := [?]string{"attn_gqa_prefill_values.spv", "attn_gqa_prefill_dim128.spv"}
	for shader in shaders {
		lfm3_run_attention(t, 37, 47, 0, 1, .F16, .F16, 0x3101, shader)
		lfm3_run_attention(t, 37, 47, 17, 1, .F16, .F16, 0x3102, shader)
		lfm3_run_attention(t, 37, 1519, 256, 1, .F16, .F16, 0x3105, shader)
	}
	lfm3_run_attention(t, 37, 47, 17, 1, .F16, .F16, 0x3104, shaders[0], 64)
	lfm3_run_attention(t, 65, 0, 0, 0, .F16, .F16, 0x3106, shaders[1], 128, 1, 1)
	lfm3_run_attention(t, 65, 247, 17, 1, .F16, .F16, 0x3107, shaders[1], 128, 5, 2)
	lfm3_run_attention(t, 33, 247, 17, 1, .F16, .F16, 0x3108, shaders[1], 128, 4, 2)
	lfm3_run_attention(t, 65, 247, 17, 1, .F16, .F16, 0x3109, shaders[1], 128, 16, 4)
	lfm3_run_attention(t, 33, 247, 17, 1, .F16, .F16, 0x3110, "attn_gqa_prefill_dim128_portable.spv")
	lfm3_run_attention(t, 512, 0, 0, 1, .F16, .F16, 0x3111, shaders[1])
	// Short batches gang four or eight heads of one KV head per workgroup.
	lfm3_run_attention(t, 16, 247, 17, 1, .F16, .F16, 0x3112, shaders[1], 128, 16, 4)
	lfm3_run_attention(t, 9, 47, 0, 1, .F16, .F16, 0x3113, shaders[1], 128, 8, 2)
	lfm3_run_attention(t, 8, 247, 17, 1, .F16, .F16, 0x3114, shaders[1], 128, 16, 2)
	lfm3_run_attention(t, 5, 247, 0, 1, .F16, .F16, 0x3115, "attn_gqa_prefill_dim128_portable.spv", 128, 16, 4)
}

// The typed prefill kernel reads every KV cache type, mixed K and V types and
// a wrapped SWA ring.
@(test)
lfm3_prefill_types_match_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	shader :: "attn_gqa_prefill_typed.spv"
	for dtype in quant.KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		lfm3_run_attention(t, 37, 47, 0, 1, dtype, dtype, 0x3300 + u32(dtype), shader)
		lfm3_run_attention(t, 37, 1519, 256, 1, dtype, dtype, 0x3310 + u32(dtype), shader)
	}
	lfm3_run_attention(t, 37, 47, 17, 0, .Q8_0, .Q4_0, 0x3321, shader)
	lfm3_run_attention(t, 37, 47, 17, 1, .F16, .Q8_0, 0x3322, shader)
	lfm3_run_attention(t, 37, 47, 17, 1, .Q5_0, .BF16, 0x3323, shader, 64)
}

// ---------------------------------------------------------------------------
// Flash-Decoding split attention
// ---------------------------------------------------------------------------

@(private)
lfm3_run_attention_split :: proc(
	t: ^testing.T,
	rows, start_pos, swa_window, splits: int,
	key_type, value_type: quant.KV_Cache_Type,
	seed: u32,
	split_name := "",
	got: ^[]f32 = nil,
) {
	split_name := split_name
	if split_name == "" {
		typed := key_type != .F16 || value_type != .F16
		split_name = typed ? "attn_gqa_split_typed.spv" : "attn_gqa_split.spv"
	}
	push_size := u32(size_of(Lfm3_Attn_Params))
	gpu, ok := lfm3_gpu_begin(t, split_name, 11, push_size)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)
	if gpu.ctx.caps.subgroup_size != 64 {
		// The engine runs split decode only on 64-wide subgroups.
		fmt.printfln("skipping split attention test: subgroup size %d", gpu.ctx.caps.subgroup_size)
		return
	}
	merge, merge_ok := qwen4_pipeline_create(t, gpu.ctx, "attn_gqa_merge.spv", 6, push_size)
	if !merge_ok {
		return
	}
	defer qwen4_pipeline_destroy(gpu.ctx, &merge)

	c := lfm3_attn_case_make(rows, start_pos, swa_window, 1, key_type, value_type, seed, LFM3_HEAD_DIM)
	defer lfm3_attn_case_destroy(&c)

	buffer_q, q_ok := lfm3_upload_f32(t, gpu.ctx, c.q)
	if !q_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_q)
	out_host := make([]f32, len(c.reference))
	defer delete(out_host)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, out_host)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)
	buffer_k_cache, k_cache_ok := lfm3_upload_raw(t, gpu.ctx, c.k_cache)
	if !k_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_k_cache)
	buffer_v_cache, v_cache_ok := lfm3_upload_raw(t, gpu.ctx, c.v_cache)
	if !v_cache_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_v_cache)
	buffer_gate, gate_ok := lfm3_upload_f32(t, gpu.ctx, c.gate)
	if !gate_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_gate)
	partials := make([]f32, rows*LFM3_N_HEAD*splits*(LFM3_HEAD_DIM+2))
	defer delete(partials)
	buffer_partials, partials_ok := lfm3_upload_f32(t, gpu.ctx, partials)
	if !partials_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_partials)

	params := Lfm3_Attn_Params {
		n_head_kv    = LFM3_N_HEAD_KV,
		start_pos    = u32(start_pos),
		swa_window   = u32(swa_window),
		kv_ring_mask = c.ring_mask,
		has_gate     = 1,
		kv_type_k    = u32(key_type),
		kv_type_v    = u32(value_type),
		scale        = c.scale,
		splits       = u32(splits),
	}
	split_buffers := []^Buffer{
		&buffer_q, &buffer_out, &buffer_k_cache, &buffer_v_cache, &buffer_gate, &buffer_partials,
		&buffer_q, &buffer_q, &buffer_q, &buffer_q, &buffer_q,
	}
	merge_buffers := []^Buffer{&buffer_q, &buffer_out, &buffer_k_cache, &buffer_v_cache, &buffer_gate, &buffer_partials}
	if !lfm3_dispatch(t, &gpu, split_buffers, &params, push_size, LFM3_N_HEAD_KV, u32(splits), u32(rows)) {
		return
	}
	if !lfm3_dispatch_pipeline(t, gpu.ctx, &merge.pipeline, merge.set, merge_buffers, &params, push_size, LFM3_N_HEAD, 8, u32(rows)) {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, len(c.reference))
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	label := fmt.tprintf("%s out (%d splits, K %v, V %v)", split_name, splits, key_type, value_type)
	lfm3_expect_close(t, out_got, c.reference, 1e-4, label)
	if got != nil {
		got^ = slice.clone(out_got)
	}
}

// Split decode reads the binary16 and every typed KV cache, for one decode row
// and for a verify window, with mixed K and V types and a wrapped ring.
@(test)
lfm3_split_attention_types_match_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_attention_split(t, 1, 2047, 0, 32, .F16, .F16, 0x3401)
	lfm3_run_attention_split(t, 3, 1541, 256, 16, .F16, .F16, 0x3402)
	for dtype in quant.KV_Cache_Type {
		if dtype == .Auto || dtype == .F16 {
			continue
		}
		lfm3_run_attention_split(t, 1, 2047, 0, 32, dtype, dtype, 0x3410 + u32(dtype))
		lfm3_run_attention_split(t, 1, 1541, 256, 16, dtype, dtype, 0x3420 + u32(dtype))
	}
	lfm3_run_attention_split(t, 1, 4200, 0, 80, .Q8_0, .Q8_0, 0x3431)
	lfm3_run_attention_split(t, 4, 2047, 0, 32, .Q8_0, .Q4_0, 0x3432)
	lfm3_run_attention_split(t, 1, 1541, 256, 16, .F16, .Q8_0, 0x3433)
	lfm3_run_attention_split(t, 2, 1541, 256, 16, .Q5_1, .IQ4_NL, 0x3434)
}

// The Q8_0 split variant matches the CPU and the typed variant on the same
// cache, in paired waves at every split count (32 and 80 splits), for a
// decode row, verify rows and a wrapped SWA ring.
@(test)
lfm3_split_attention_q8_0_matches_typed :: proc(t: ^testing.T) {
	lfm3_share_context()
	Case :: struct {
		rows, start_pos, swa_window, splits: int,
		seed:                                u32,
	}
	cases := []Case {
		{1, 2047, 0, 32, 0x3501},
		{1, 4200, 0, 80, 0x3502},
		{4, 2047, 0, 32, 0x3503},
		{3, 4200, 0, 80, 0x3504},
		{1, 1541, 256, 16, 0x3505},
		{3, 1541, 256, 16, 0x3506},
		{2, 5000, 256, 80, 0x3507},
	}
	for c in cases {
		typed, fast: []f32
		defer delete(typed)
		defer delete(fast)
		lfm3_run_attention_split(t, c.rows, c.start_pos, c.swa_window, c.splits, .Q8_0, .Q8_0, c.seed, "attn_gqa_split_typed.spv", &typed)
		lfm3_run_attention_split(t, c.rows, c.start_pos, c.swa_window, c.splits, .Q8_0, .Q8_0, c.seed, "attn_gqa_split_q8_0.spv", &fast)
		if len(typed) == 0 || len(fast) == 0 {
			// Skipped on this device, or already reported.
			continue
		}
		label := fmt.tprintf("attn_gqa_split_q8_0 vs typed (%d rows, %d splits, window %d)", c.rows, c.splits, c.swa_window)
		lfm3_expect_close(t, fast, typed, 1e-5, label)
	}
	// The subgroup variant runs one key per wave and decodes two Q8_0 values
	// per lane.
	lfm3_run_attention_split(t, 3, 4200, 0, 80, .Q8_0, .Q8_0, 0x3510, "attn_gqa_split_q8_0_subgroup.spv")
	lfm3_run_attention_split(t, 2, 1541, 256, 16, .Q8_0, .Q8_0, 0x3511, "attn_gqa_split_q8_0_subgroup.spv")
}

// ---------------------------------------------------------------------------
// ShortConv
// ---------------------------------------------------------------------------

@(private)
lfm3_run_shortconv :: proc(t: ^testing.T, n_tokens: int, seed: u32) {
	gpu, ok := lfm3_gpu_begin(
		t,
		"shortconv.spv",
		4,
		u32(size_of(Lfm3_Shortconv_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	d_inner :: LFM3_N_EMBD
	l_cache :: 7
	d_conv :: l_cache-1

	channel_major := make([]f32, d_inner*l_cache)
	defer delete(channel_major)
	tap_major := make([]f32, d_inner*l_cache)
	defer delete(tap_major)
	lfm3_fill_random(channel_major, seed)
	cpu.shortconv_transpose_weight(tap_major, channel_major, d_inner, l_cache)

	state := make([]f32, d_conv*d_inner)
	defer delete(state)
	lfm3_fill_random(state, seed+1)
	state_reference := make([]f32, len(state))
	defer delete(state_reference)
	copy(state_reference, state)

	bcx := make([]f32, n_tokens*3*d_inner)
	defer delete(bcx)
	lfm3_fill_random(bcx, seed+2)
	out_reference := make([]f32, n_tokens*d_inner)
	defer delete(out_reference)
	cpu.shortconv_prefill(
		state_reference,
		tap_major,
		bcx,
		out_reference,
		n_tokens,
		d_inner,
		l_cache,
	)

	buffer_bcx, bcx_ok := lfm3_upload_f32(t, gpu.ctx, bcx)
	if !bcx_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_bcx)
	buffer_state, state_ok := lfm3_upload_f32(t, gpu.ctx, state)
	if !state_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_state)
	buffer_weight, weight_ok := lfm3_upload_f32(t, gpu.ctx, tap_major)
	if !weight_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_weight)
	zeros := make([]f32, n_tokens*d_inner)
	defer delete(zeros)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, zeros)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)

	params := Lfm3_Shortconv_Params {
		n_tokens = u32(n_tokens),
		d_inner  = u32(d_inner),
		l_cache  = u32(l_cache),
	}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer{&buffer_bcx, &buffer_state, &buffer_weight, &buffer_out},
		&params,
		u32(size_of(params)),
		u32((d_inner+63)/64),
		1,
		1,
	)
	if !dispatching {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(
		t,
		gpu.ctx,
		&buffer_out,
		n_tokens*d_inner,
	)
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	lfm3_expect_close(t, out_got, out_reference, 1e-4, "shortconv out")

	state_got, state_got_ok := lfm3_download_f32(
		t,
		gpu.ctx,
		&buffer_state,
		len(state),
	)
	if !state_got_ok {
		return
	}
	defer delete(state_got)
	lfm3_expect_close(t, state_got, state_reference, 1e-4, "shortconv state")
}

@(test)
lfm3_shortconv_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_shortconv(t, 1, 0x4001)
	lfm3_run_shortconv(t, 5, 0x4002)
}

@(test)
lfm3_shortconv_tree_and_commit_match_sequential :: proc(t: ^testing.T) {
	lfm3_share_context()
	gpu, ok := lfm3_gpu_begin(
		t,
		SHORTCONV_TREE_SHADER,
		SHORTCONV_TREE_BINDINGS,
		u32(size_of(Shortconv_Tree_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	commit_pipe, commit_err := create_shortconv_commit_pipeline(gpu.ctx)
	if commit_err != .None {
		testing.expectf(t, false, "create_shortconv_commit_pipeline failed: %v", commit_err)
		return
	}
	defer destroy_compute_pipeline(gpu.ctx, &commit_pipe)

	d_inner :: 128
	l_cache :: 5
	taps :: l_cache - 1
	// Tree: 0 -> 1 -> 3 -> 5, 0 -> 2 -> 4, 1 -> 6
	parents := [?]i32{-1, 0, 0, 1, 2, 3, 1}
	n_tokens :: 7
	#assert(len(parents) == n_tokens)

	channel_major := make([]f32, d_inner*l_cache)
	defer delete(channel_major)
	tap_major := make([]f32, d_inner*l_cache)
	defer delete(tap_major)
	lfm3_fill_random(channel_major, 0x5101)
	cpu.shortconv_transpose_weight(tap_major, channel_major, d_inner, l_cache)

	init_state := make([]f32, taps*d_inner)
	defer delete(init_state)
	lfm3_fill_random(init_state, 0x5102)

	bcx := make([]f32, n_tokens*3*d_inner)
	defer delete(bcx)
	lfm3_fill_random(bcx, 0x5103)

	buffer_bcx, bcx_ok := lfm3_upload_f32(t, gpu.ctx, bcx)
	if !bcx_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_bcx)
	buffer_weight, weight_ok := lfm3_upload_f32(t, gpu.ctx, tap_major)
	if !weight_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_weight)
	buffer_state, state_ok := lfm3_upload_f32(t, gpu.ctx, init_state)
	if !state_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_state)
	zeros := make([]f32, n_tokens*d_inner)
	defer delete(zeros)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, zeros)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)
	buffer_parents, parents_ok := lfm3_upload_raw(t, gpu.ctx, slice.to_bytes(parents[:]))
	if !parents_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_parents)

	tree_params := Shortconv_Tree_Params {
		n_tokens = u32(n_tokens),
		d_inner  = u32(d_inner),
		l_cache  = u32(l_cache),
	}
	if !lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer{&buffer_bcx, &buffer_weight, &buffer_state, &buffer_out, &buffer_parents},
		&tree_params,
		u32(size_of(tree_params)),
		u32((d_inner+63)/64),
		u32(n_tokens),
		1,
	) {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, n_tokens*d_inner)
	if !out_got_ok {
		return
	}
	defer delete(out_got)

	// Verify conv_state was not mutated by shortconv_tree.
	state_after_tree, state_after_ok := lfm3_download_f32(t, gpu.ctx, &buffer_state, len(init_state))
	if !state_after_ok {
		return
	}
	defer delete(state_after_tree)
	testing.expect(t, slice.equal(state_after_tree, init_state), "shortconv_tree must not mutate state")

	// Reference: run sequential CPU shortconv along every root-to-node path.
	state_ref := make([]f32, len(init_state))
	defer delete(state_ref)
	path_bcx := make([]f32, n_tokens*3*d_inner)
	defer delete(path_bcx)
	path_out := make([]f32, n_tokens*d_inner)
	defer delete(path_out)
	out_ref := make([]f32, n_tokens*d_inner)
	defer delete(out_ref)
	path_buf: [n_tokens]i32
	for node in 0 ..< n_tokens {
		plen := 0
		for cur := i32(node); cur >= 0; cur = parents[cur] {
			path_buf[plen] = cur
			plen += 1
		}
		for i in 0 ..< plen/2 {
			path_buf[i], path_buf[plen-1-i] = path_buf[plen-1-i], path_buf[i]
		}
		for step in 0 ..< plen {
			src := int(path_buf[step])
			copy(path_bcx[step*3*d_inner:(step+1)*3*d_inner], bcx[src*3*d_inner:(src+1)*3*d_inner])
		}
		copy(state_ref, init_state)
		cpu.shortconv_prefill(state_ref, tap_major, path_bcx[:plen*3*d_inner], path_out[:plen*d_inner], plen, d_inner, l_cache)
		copy(out_ref[node*d_inner:(node+1)*d_inner], path_out[(plen-1)*d_inner:plen*d_inner])
	}
	lfm3_expect_close(t, out_got, out_ref, 1e-4, "shortconv_tree out")

	// Verify shortconv_commit on a short path (shift < taps) then a long path (shift >= taps).
	commit_state_ref := make([]f32, len(init_state))
	defer delete(commit_state_ref)
	copy(commit_state_ref, init_state)
	for path in ([][]i32{[]i32{0, 1}, []i32{0, 1, 3, 5, 6}}) {
		for step in 0 ..< len(path) {
			src := int(path[step])
			copy(path_bcx[step*3*d_inner:(step+1)*3*d_inner], bcx[src*3*d_inner:(src+1)*3*d_inner])
		}
		cpu.shortconv_prefill(commit_state_ref, tap_major, path_bcx[:len(path)*3*d_inner], path_out[:len(path)*d_inner], len(path), d_inner, l_cache)

		path_gpu, path_ok := lfm3_upload_raw(t, gpu.ctx, slice.to_bytes(path))
		if !path_ok {
			return
		}
		commit_set, set_err := allocate_descriptor_set(gpu.ctx, &commit_pipe)
		if set_err != .None {
			destroy_buffer(gpu.ctx, &path_gpu)
			testing.expectf(t, false, "allocate_descriptor_set failed: %v", set_err)
			return
		}
		if upd_err := update_descriptor_buffers(gpu.ctx, commit_set, []^Buffer{&buffer_bcx, &buffer_state, &path_gpu}); upd_err != .None {
			destroy_buffer(gpu.ctx, &path_gpu)
			testing.expectf(t, false, "update_descriptor_buffers failed: %v", upd_err)
			return
		}
		cmd, cmd_err := cmd_begin(gpu.ctx)
		if cmd_err != .None {
			destroy_buffer(gpu.ctx, &path_gpu)
			testing.expectf(t, false, "cmd_begin failed: %v", cmd_err)
			return
		}
		cmd_bind_pipeline(&cmd, &commit_pipe)
		vk_set := commit_set
		vulkan.CmdBindDescriptorSets(cmd.buffer, .COMPUTE, cmd.layout, 0, 1, &vk_set, 0, nil)
		cparams := Shortconv_Commit_Params {
			path_len = u32(len(path)),
			d_inner  = u32(d_inner),
			l_cache  = u32(l_cache),
		}
		cmd_push_constants(&cmd, &commit_pipe, &cparams, u32(size_of(cparams)))
		cmd_dispatch(&cmd, u32((d_inner+63)/64), 1, 1)
		cmd_barrier_host_read(&cmd)
		submit_err := cmd_end_and_submit(&cmd)
		destroy_buffer(gpu.ctx, &path_gpu)
		if submit_err != .None {
			testing.expectf(t, false, "shortconv_commit submit failed: %v", submit_err)
			return
		}

		state_got, got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_state, len(init_state))
		if !got_ok {
			return
		}
		lfm3_expect_close(t, state_got, commit_state_ref, 1e-4, "shortconv_commit state")
		delete(state_got)
	}
}

// ---------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------

@(private)
lfm3_run_swiglu :: proc(t: ^testing.T, n_tokens: int, seed: u32) {
	gpu, ok := lfm3_gpu_begin(
		t,
		"swiglu.spv",
		3,
		u32(size_of(Lfm3_Count_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	count := n_tokens*LFM3_N_FF
	gate := make([]f32, count)
	defer delete(gate)
	up := make([]f32, count)
	defer delete(up)
	lfm3_fill_random(gate, seed)
	lfm3_fill_random(up, seed+1)
	out_reference := make([]f32, count)
	defer delete(out_reference)
	cpu.swiglu(out_reference, gate, up)

	buffer_gate, gate_ok := lfm3_upload_f32(t, gpu.ctx, gate)
	if !gate_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_gate)
	buffer_up, up_ok := lfm3_upload_f32(t, gpu.ctx, up)
	if !up_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_up)
	zeros := make([]f32, count)
	defer delete(zeros)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, zeros)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)

	params := Lfm3_Count_Params{count = u32(count)}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer{&buffer_gate, &buffer_up, &buffer_out},
		&params,
		u32(size_of(params)),
		u32((count+63)/64),
		1,
		1,
	)
	if !dispatching {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, count)
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	lfm3_expect_close(t, out_got, out_reference, 1e-4, "swiglu out")
}

@(test)
lfm3_swiglu_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_swiglu(t, 1, 0x5001)
	lfm3_run_swiglu(t, 5, 0x5002)
}

// ---------------------------------------------------------------------------
// Vector add (including dst aliasing a)
// ---------------------------------------------------------------------------

@(private)
lfm3_run_vec_add :: proc(t: ^testing.T, count: int, alias_a: u32, seed: u32) {
	gpu, ok := lfm3_gpu_begin(
		t,
		"vec_add.spv",
		3,
		u32(size_of(Lfm3_Count_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	a := make([]f32, count)
	defer delete(a)
	b := make([]f32, count)
	defer delete(b)
	lfm3_fill_random(a, seed)
	lfm3_fill_random(b, seed+1)
	expected := make([]f32, count)
	defer delete(expected)
	cpu.vec_add(expected, a, b)

	buffer_a, a_ok := lfm3_upload_f32(t, gpu.ctx, a)
	if !a_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_a)
	buffer_b, b_ok := lfm3_upload_f32(t, gpu.ctx, b)
	if !b_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_b)
	buffer_out := buffer_a
	out_ok := true
	if alias_a == 0 {
		zeros := make([]f32, count)
		defer delete(zeros)
		buffer_out, out_ok = lfm3_upload_f32(t, gpu.ctx, zeros)
	}
	if !out_ok {
		return
	}
	defer {
		// The alias case shares buffer_a, which is destroyed by its own defer.
		if alias_a == 0 {
			destroy_buffer(gpu.ctx, &buffer_out)
		}
	}

	params := Lfm3_Count_Params{count = u32(count)}
	buffers := []^Buffer{&buffer_a, &buffer_b, &buffer_out}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		buffers,
		&params,
		u32(size_of(params)),
		u32((count+63)/64),
		1,
		1,
	)
	if !dispatching {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, count)
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	label := alias_a != 0 ? "vec_add dst=a" : "vec_add distinct dst"
	lfm3_expect_close(t, out_got, expected, 1e-4, label)
}

@(test)
lfm3_vec_add_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_vec_add(t, LFM3_N_EMBD, 0, 0x6001)
	lfm3_run_vec_add(t, LFM3_N_EMBD, 1, 0x6002)
	lfm3_run_vec_add(t, 5*LFM3_N_FF, 0, 0x6003)
}

// ---------------------------------------------------------------------------
// Q6_K embedding lookup
// ---------------------------------------------------------------------------

@(private)
lfm3_fill_q6_k_block :: proc(block: ^quant.Block_Q6_K, state: ^u32) {
	for &value in block.ql {
		value = u8(lfm3_rand_u32(state))
	}
	for &value in block.qh {
		value = u8(lfm3_rand_u32(state))
	}
	for &value in block.scales {
		value = i8(lfm3_rand_u32(state)&0xff)
	}
	// Finite positive binary16 scales keep the dequantized values normal.
	block.d = quant.f32_to_f16(0.01+0.04*math.abs(lfm3_rand(state)))
}

@(private)
lfm3_run_embed_q6_k :: proc(
	t: ^testing.T,
	n_tokens, vocab: int,
	seed: u32,
) {
	gpu, ok := lfm3_gpu_begin(
		t,
		"gather_q6_k.spv",
		3,
		u32(size_of(Lfm3_Embed_Params)),
	)
	if !ok {
		return
	}
	defer lfm3_gpu_destroy(&gpu)

	blocks_per_row := LFM3_N_EMBD/quant.QK_K
	blocks := make([]quant.Block_Q6_K, vocab*blocks_per_row)
	defer delete(blocks)
	state := seed
	for &block in blocks {
		lfm3_fill_q6_k_block(&block, &state)
	}


	token_ids := make([]u32, n_tokens)
	defer delete(token_ids)
	for &token_id in token_ids {
		token_id = lfm3_rand_u32(&state)%u32(vocab)
	}

	expected := make([]f32, n_tokens*LFM3_N_EMBD)
	defer delete(expected)
	for token_id, token in token_ids {
		for block in 0 ..< blocks_per_row {
			values := quant.dequantize_q6_k(
				blocks[int(token_id)*blocks_per_row+block],
			)
			copy(
				expected[token*LFM3_N_EMBD+block*quant.QK_K:],
				values[:],
			)
		}
	}

	buffer_blocks, blocks_ok := lfm3_upload_raw(
		t,
		gpu.ctx,
		slice.to_bytes(blocks),
	)
	if !blocks_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_blocks)
	buffer_ids, ids_ok := lfm3_upload_raw(
		t,
		gpu.ctx,
		slice.to_bytes(token_ids),
	)
	if !ids_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_ids)
	zeros := make([]f32, len(expected))
	defer delete(zeros)
	buffer_out, out_ok := lfm3_upload_f32(t, gpu.ctx, zeros)
	if !out_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &buffer_out)

	params := Lfm3_Embed_Params {
		n_tokens = u32(n_tokens),
		n_embd   = LFM3_N_EMBD,
	}
	dispatching := lfm3_dispatch(
		t,
		&gpu,
		[]^Buffer{&buffer_blocks, &buffer_ids, &buffer_out},
		&params,
		u32(size_of(params)),
		u32(n_tokens*blocks_per_row),
		1,
		1,
	)
	if !dispatching {
		return
	}

	out_got, out_got_ok := lfm3_download_f32(
		t,
		gpu.ctx,
		&buffer_out,
		len(expected),
	)
	if !out_got_ok {
		return
	}
	defer delete(out_got)
	lfm3_expect_close(t, out_got, expected, 1e-4, "embed q6_k out")

	indirect := "gather_q6_k_indirect.spv"
	indirect_params := [4]u32{LFM3_N_EMBD, 2, 1, 0}
	pipeline, pipeline_ok := qwen4_pipeline_create(t, gpu.ctx, indirect, 4, size_of(indirect_params))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(gpu.ctx, &pipeline)
	candidates := [2][2]u32{{1, u32(vocab)}, {2, token_ids[0]}}
	partials, partials_ok := lfm3_upload_raw(t, gpu.ctx, slice.to_bytes(candidates[:]))
	if !partials_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &partials)
	slots := [2]u32{u32(vocab), u32(vocab)}
	tokens, tokens_ok := lfm3_upload_raw(t, gpu.ctx, slice.to_bytes(slots[:]))
	if !tokens_ok {
		return
	}
	defer destroy_buffer(gpu.ctx, &tokens)
	if !testing.expect_value(t, upload_bytes(gpu.ctx, &buffer_out, slice.to_bytes(zeros)), Vk_Error.None) ||
	   !qwen4_dispatch_single(t, gpu.ctx, &pipeline, {&buffer_blocks, &partials, &buffer_out, &tokens},
		&indirect_params, size_of(indirect_params), u32(blocks_per_row)) {
		return
	}
	indirect_row, indirect_ok := lfm3_download_f32(t, gpu.ctx, &buffer_out, LFM3_N_EMBD)
	if !indirect_ok {
		return
	}
	defer delete(indirect_row)
	testing.expect(t, slice.equal(slice.to_bytes(indirect_row), slice.to_bytes(out_got[:LFM3_N_EMBD])))
	if testing.expect_value(t, download_bytes(gpu.ctx, &tokens, slice.to_bytes(slots[:])), Vk_Error.None) {
		testing.expect_value(t, slots, [2]u32{u32(vocab), token_ids[0]})
	}
}

@(test)
lfm3_embed_q6_k_matches_cpu :: proc(t: ^testing.T) {
	lfm3_share_context()
	lfm3_run_embed_q6_k(t, 1, 128, 0x7001)
	lfm3_run_embed_q6_k(t, 5, 128, 0x7002)
}
