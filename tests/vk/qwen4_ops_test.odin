package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../cpu"
import "../quant"

// Push-constant layouts mirror the Qwen4 shader interfaces.
Qwen4_HC_Params :: struct #packed {
	operation: u32,
	streams:   u32,
	width:     u32,
	low_rank:  u32,
	eps:       f32,
}

Qwen4_MoE_Params :: struct #packed {
	experts:      u32,
	top_k:        u32,
	renorm_floor: f32,
}

#assert(size_of(Qwen4_HC_Params) == 20)
#assert(size_of(Qwen4_MoE_Params) == 12)

Qwen4_Test_Pipeline :: struct {
	pipeline: Compute_Pipeline,
	set:      vulkan.DescriptorSet,
}

qwen4_pipeline_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
	bindings: int,
	push_size: u32,
	features: []Bento_Feature = nil,
) -> (result: Qwen4_Test_Pipeline, ok: bool) {
	shader, shader_err := load_shader(shader_name, ctx = ctx, extra_features = features)
	if shader_err != .None {
		testing.expectf(t, false, "%s: %s; run `mise run shaders` first", shader_name, vk_error_string(shader_err))
		return {}, false
	}
	defer destroy_shader(&shader)

	pipeline, pipeline_err := create_compute_pipeline(ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		testing.expectf(t, false, "%s pipeline: %s", shader_name, vk_error_string(pipeline_err))
		return {}, false
	}
	set, set_err := allocate_descriptor_set(ctx, &pipeline)
	if set_err != .None {
		testing.expectf(t, false, "%s descriptor set: %s", shader_name, vk_error_string(set_err))
		destroy_compute_pipeline(ctx, &pipeline)
		return {}, false
	}
	return Qwen4_Test_Pipeline{pipeline = pipeline, set = set}, true
}

qwen4_pipeline_destroy :: proc(ctx: ^Compute_Context, pipeline: ^Qwen4_Test_Pipeline) {
	destroy_compute_pipeline(ctx, &pipeline.pipeline)
	pipeline^ = {}
}

qwen4_buffer_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	size: u64,
	kind: Buffer_Kind,
) -> (buffer: Buffer, ok: bool) {
	created, err := create_buffer(ctx, size, kind)
	if err != .None {
		testing.expectf(t, false, "create_buffer (%d bytes): %s", size, vk_error_string(err))
		return {}, false
	}
	return created, true
}

qwen4_upload_raw :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	bytes: []u8,
	extra_bytes: int = 0,
) -> (buffer: Buffer, ok: bool) {
	buffer, ok = qwen4_buffer_create(t, ctx, u64(len(bytes) + extra_bytes), .Device_Local)
	if !ok {
		return {}, false
	}
	if err := upload_bytes(ctx, &buffer, bytes); err != .None {
		testing.expectf(t, false, "upload_bytes: %s", vk_error_string(err))
		destroy_buffer(ctx, &buffer)
		return {}, false
	}
	return buffer, true
}

qwen4_upload_f32 :: proc(t: ^testing.T, ctx: ^Compute_Context, values: []f32) -> (buffer: Buffer, ok: bool) {
	return qwen4_upload_raw(t, ctx, slice.to_bytes(values))
}

qwen4_download_f32 :: proc(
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

qwen4_dispatch_single :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	buffers: []^Buffer,
	push: rawptr,
	push_size: u32,
	groups_x: u32,
	groups_y: u32 = 1,
	groups_z: u32 = 1,
) -> bool {
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "cmd_bind_buffers: %s", vk_error_string(bind_err))
		return false
	}
	cmd_push_constants(&command, &pipeline.pipeline, push, push_size)
	cmd_dispatch(&command, groups_x, groups_y, groups_z)
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "compute dispatch: %s", vk_error_string(err))
		return false
	}
	return true
}

qwen4_expect_close :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	max_abs_error: f32
	max_rel_error: f32
	worst := 0
	for i in 0..<len(want) {
		abs_error := math.abs(got[i] - want[i])
		rel_scale := math.max(math.abs(want[i]), 1e-3)
		rel_error := abs_error / rel_scale
		if abs_error > max_abs_error {
			max_abs_error = abs_error
			worst = i
		}
		max_rel_error = math.max(max_rel_error, rel_error)
	}
	fmt.printfln("%s: max_abs_err=%v max_rel_err=%v at %d", label, max_abs_error, max_rel_error, worst)
	testing.expectf(
		t,
		max_abs_error < 1e-4 && max_rel_error < 1e-4,
		"%s mismatch at %d: got %v want %v; max_abs_err=%v max_rel_err=%v",
		label,
		worst,
		got[worst],
		want[worst],
		max_abs_error,
		max_rel_error,
	)
}

qwen4_rand :: proc(state: ^u32) -> f32 {
	state^ = state^ * u32(1664525) + u32(1013904223)
	return f32(state^ >> 8) * (2.0 / f32(1 << 24)) - 1.0
}

qwen4_fill_random :: proc(values: []f32, seed: u32, scale: f32 = 1.0) {
	state := seed
	for &value in values {
		value = qwen4_rand(&state) * scale
	}
}

// ---------------------------------------------------------------------------
// Wave64 GEMV kernels and steady-state bandwidth
// ---------------------------------------------------------------------------

qwen4_fill_activations :: proc(x: []f32) {
	for &value, i in x {
		value = 0.2 + f32(i % 11) * 0.00390625
	}
}

Qwen4_Test_Expert_Entry :: struct {
	gate:      u32,
	up:        u32,
	down:      u32,
	slot:      u32,
	input_row: u32,
}

Qwen4_Test_Down_Params :: struct {
	n:                  u32,
	k:                  u32,
	table_base:         u32,
	act_stride:         u32,
	lanes_per_row_log2: u32,
	out_stride:         u32,
}

@(test)
qwen4_expert_down_q4_k_q5_k_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("Skipping expert down test. Vulkan initialization failed (%s).", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	n :: 7
	k :: 768
	act_stride :: k + 4
	out_stride :: n + 5
	table_base :: 1
	slots :: [?]int{2, 0, 1}
	blocks_per_expert :: n * (k / quant.QK_K)
	slab_offset :: 48
	sentinel :: -12345.0
	params := Qwen4_Test_Down_Params{
		n = n, k = k, table_base = table_base, act_stride = act_stride,
		lanes_per_row_log2 = 3, out_stride = out_stride,
	}
	activations: [len(slots) * act_stride]f32
	qwen4_fill_random(activations[:], 0x4375, 0.5)
	input_buf, input_ok := qwen4_upload_f32(t, &ctx, activations[:])
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input_buf)

	formats :: [?]string{"q4_k", "q5_k"}
	suffixes :: [?]string{"", "_portable"}
	for format in formats {
		block_bytes := format == "q4_k" ? size_of(quant.Block_Q4_K) : size_of(quant.Block_Q5_K)
		expert_bytes := blocks_per_expert * block_bytes
		slab := make([]u8, slab_offset + len(slots) * expert_bytes)
		defer delete(slab)
		weights := slab[slab_offset:]
		if format == "q4_k" {
			fill_gemv_q4(slice.reinterpret([]quant.Block_Q4_K, weights))
		} else {
			fill_gemv_q5(slice.reinterpret([]quant.Block_Q5_K, weights))
		}
		entries: [table_base + len(slots)]Qwen4_Test_Expert_Entry
		initial: [len(slots) * out_stride]f32
		slice.fill(initial[:], f32(sentinel))
		want := initial
		for slot, expert in slots {
			offset := slab_offset + expert * expert_bytes
			entries[table_base + expert] = {down = u32(offset / 16), slot = u32(slot)}
			raw := slab[offset:offset + expert_bytes]
			input := activations[slot * act_stride:][:k]
			output := want[slot * out_stride:][:n]
			if format == "q4_k" {
				reference_gemv_q4(slice.reinterpret([]quant.Block_Q4_K, raw), input, n, k, output)
			} else {
				reference_gemv_q5(slice.reinterpret([]quant.Block_Q5_K, raw), input, n, k, output)
			}
		}
		weight_buf, weight_ok := qwen4_upload_raw(t, &ctx, slab, GEMV_WEIGHT_TAIL_BYTES)
		if !weight_ok {
			return
		}
		defer destroy_buffer(&ctx, &weight_buf)
		table_buf, table_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(entries[:]))
		if !table_ok {
			return
		}
		defer destroy_buffer(&ctx, &table_buf)

		for suffix in suffixes {
			name := fmt.tprintf("gemv_expert_%s_down%s.spv", format, suffix)
			pipeline, ok := qwen4_pipeline_create(t, &ctx, name, 4, size_of(params))
			if !ok {
				continue
			}
			defer qwen4_pipeline_destroy(&ctx, &pipeline)
			out_buf, out_ok := qwen4_upload_f32(t, &ctx, initial[:])
			if !out_ok {
				return
			}
			defer destroy_buffer(&ctx, &out_buf)
			buffers := []^Buffer{&weight_buf, &input_buf, &out_buf, &table_buf}
			if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, size_of(params), 1, len(slots)) {
				continue
			}
			got, downloaded := qwen4_download_f32(t, &ctx, &out_buf, len(want))
			defer delete(got)
			if !downloaded {
				continue
			}
			for expected, index in want {
				tolerance := index % out_stride < n ? 1e-4 * max(1.0, math.abs(expected)) : 0
				testing.expectf(t, math.abs(got[index] - expected) <= tolerance,
					"%s output[%d] got %v, expected %v", name, index, got[index], expected)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Four-stream Hyper-Connections
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Gated DeltaNet recurrent step
// ---------------------------------------------------------------------------

@(test)
qwen4_gdn_convolution_recurrence_and_gate_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GDN GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	n_qk_heads :: 16
	n_v_heads :: 32
	head_dim :: 128
	kernel_size :: 4
	channels := 2*n_qk_heads*head_dim + 2*n_v_heads*head_dim
	eps :: f32(1e-5)
	conv_input := make([]f32, channels)
	defer delete(conv_input)
	qwen4_fill_random(conv_input, 0x8201, 0.15)
	conv_state_initial := make([]f32, (kernel_size-1)*channels)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, 0x8202, 0.05)
	conv_state_expected := make([]f32, len(conv_state_initial))
	defer delete(conv_state_expected)
	copy(conv_state_expected, conv_state_initial)
	conv_weight := make([]f32, channels*kernel_size)
	defer delete(conv_weight)
	qwen4_fill_random(conv_weight, 0x8203, 0.08)
	conv_output := make([]f32, channels)
	defer delete(conv_output)
	cpu.qwen4_gdn_conv_step(conv_output, conv_state_expected, conv_weight, conv_input, channels, kernel_size)

	q := make([]f32, n_qk_heads*head_dim)
	defer delete(q)
	k := make([]f32, n_qk_heads*head_dim)
	defer delete(k)
	v := make([]f32, n_v_heads*head_dim)
	defer delete(v)
	gate := make([]f32, n_v_heads*head_dim)
	defer delete(gate)
	cpu.qwen4_gdn_split_qkv_gate(q, k, v, gate, conv_output, n_qk_heads, n_v_heads, head_dim)
	cpu.qwen4_gdn_l2_norm_heads(q, n_qk_heads, head_dim, eps)
	cpu.qwen4_gdn_l2_norm_heads(k, n_qk_heads, head_dim, eps)
	beta_alpha := make([]f32, 2*n_v_heads)
	defer delete(beta_alpha)
	qwen4_fill_random(beta_alpha, 0x8204, 0.4)
	ssm_a := make([]f32, n_v_heads)
	defer delete(ssm_a)
	dt_bias := make([]f32, n_v_heads)
	defer delete(dt_bias)
	for i in 0..<n_v_heads {
		ssm_a[i] = -0.3 - f32(i%5)*0.05
		dt_bias[i] = f32(i%7-3) * 0.02
	}
	beta := make([]f32, n_v_heads)
	defer delete(beta)
	decay := make([]f32, n_v_heads)
	defer delete(decay)
	cpu.qwen4_gdn_compute_gates(beta, decay, beta_alpha, ssm_a, dt_bias)
	recurrent_state_initial := make([]f32, n_v_heads*head_dim*head_dim)
	defer delete(recurrent_state_initial)
	qwen4_fill_random(recurrent_state_initial, 0x8205, 0.012)
	recurrent_state_expected := make([]f32, len(recurrent_state_initial))
	defer delete(recurrent_state_expected)
	copy(recurrent_state_expected, recurrent_state_initial)
	recurrent_output := make([]f32, n_v_heads*head_dim)
	defer delete(recurrent_output)
	cpu.qwen4_gdn_recurrent_step(
		recurrent_output,
		recurrent_state_expected,
		q,
		k,
		v,
		decay,
		beta,
		n_qk_heads,
		n_v_heads,
		head_dim,
	)
	norm_weight := make([]f32, head_dim)
	defer delete(norm_weight)
	for &value, i in norm_weight {
		value = 0.9 + f32(i%11)*0.02
	}
	expected := make([]f32, n_v_heads*head_dim)
	defer delete(expected)
	cpu.qwen4_gdn_norm_gate(expected, recurrent_output, gate, norm_weight, n_v_heads, head_dim, eps)

	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "gdn_reference.spv", 10, u32(size_of(Qwen4_GDN_Trunk_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	conv_input_buffer, input_ok := qwen4_upload_f32(t, &ctx, conv_input)
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_input_buffer)
	conv_state_buffer, conv_state_ok := qwen4_upload_f32(t, &ctx, conv_state_initial)
	if !conv_state_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_state_buffer)
	conv_weight_buffer, conv_weight_ok := qwen4_upload_f32(t, &ctx, conv_weight)
	if !conv_weight_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_weight_buffer)
	beta_alpha_buffer, beta_alpha_ok := qwen4_upload_f32(t, &ctx, beta_alpha)
	if !beta_alpha_ok {
		return
	}
	defer destroy_buffer(&ctx, &beta_alpha_buffer)
	ssm_a_buffer, ssm_a_ok := qwen4_upload_f32(t, &ctx, ssm_a)
	if !ssm_a_ok {
		return
	}
	defer destroy_buffer(&ctx, &ssm_a_buffer)
	dt_bias_buffer, dt_bias_ok := qwen4_upload_f32(t, &ctx, dt_bias)
	if !dt_bias_ok {
		return
	}
	defer destroy_buffer(&ctx, &dt_bias_buffer)
	recurrent_state_buffer, recurrent_state_ok := qwen4_upload_f32(t, &ctx, recurrent_state_initial)
	if !recurrent_state_ok {
		return
	}
	defer destroy_buffer(&ctx, &recurrent_state_buffer)
	norm_weight_buffer, norm_weight_ok := qwen4_upload_f32(t, &ctx, norm_weight)
	if !norm_weight_ok {
		return
	}
	defer destroy_buffer(&ctx, &norm_weight_buffer)
	zeros := make([]f32, n_v_heads*head_dim)
	defer delete(zeros)
	output_buffer, output_ok := qwen4_upload_f32(t, &ctx, zeros)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output_buffer)
	buffers := []^Buffer{
		&conv_input_buffer,
		&conv_state_buffer,
		&conv_weight_buffer,
		&beta_alpha_buffer,
		&ssm_a_buffer,
		&dt_bias_buffer,
		&recurrent_state_buffer,
		&norm_weight_buffer,
		&output_buffer,
		&output_buffer,
	}
	params := Qwen4_GDN_Trunk_Params{
		n_qk_heads = n_qk_heads,
		n_v_heads = n_v_heads,
		head_dim = head_dim,
		kernel_size = kernel_size,
		n_tokens = 1,
		eps = eps,
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, u32(size_of(params)), n_qk_heads) {
		return
	}
	got, got_ok := qwen4_download_f32(t, &ctx, &output_buffer, len(expected))
	if !got_ok {
		return
	}
	defer delete(got)
	qwen4_expect_close(t, got, expected, "GDN recurrent output, norm and Z gate")
	conv_state_got, conv_state_got_ok := qwen4_download_f32(t, &ctx, &conv_state_buffer, len(conv_state_expected))
	if !conv_state_got_ok {
		return
	}
	defer delete(conv_state_got)
	qwen4_expect_close(t, conv_state_got, conv_state_expected, "GDN convolution history shift")
	recurrent_state_got, recurrent_state_got_ok := qwen4_download_f32(
		t,
		&ctx,
		&recurrent_state_buffer,
		len(recurrent_state_expected),
	)
	if !recurrent_state_got_ok {
		return
	}
	defer delete(recurrent_state_got)
	qwen4_expect_close(t, recurrent_state_got, recurrent_state_expected, "GDN recurrent state update")
}

// ---------------------------------------------------------------------------
// PLE signed-sqrt gating and dilated convolution
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Full-softmax top-8 MoE routing
// ---------------------------------------------------------------------------

// The fused HC inject and reset passes must write all streams for each channel,
// including the unrolled four-stream path and an arbitrary stream count.
// The fused HC inject and reset passes must write all streams for each channel,
// including the unrolled four-stream path and an arbitrary stream count.
@(test)
qwen4_hc_fused_inject_and_reset_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping HC fused test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	TOKENS :: 3
	WIDTH :: 320
	LOW_RANK :: 16
	for streams in ([2]int{4, 3}) {
		residual := make([]f32, TOKENS*streams*WIDTH)
		residual_initial := make([]f32, len(residual))
		hc_state := make([]f32, TOKENS*streams)
		input_data := make([]f32, TOKENS*WIDTH)
		defer delete(residual)
		defer delete(residual_initial)
		defer delete(hc_state)
		defer delete(input_data)
		qwen4_fill_random(residual_initial, 0x9100+u32(streams), 0.5)
		qwen4_fill_random(hc_state, 0x9600, 1.0)
		qwen4_fill_random(input_data, 0x9700, 0.5)

		buffers: [9]Buffer
		defer for &buffer in buffers { destroy_buffer(&ctx, &buffer) }
		values := [9][]f32{
			residual, nil, nil, nil, nil, nil, nil, hc_state, input_data,
		}
		for &buffer, index in buffers {
			size := len(values[index])*size_of(f32)
			if size == 0 { size = size_of(f32) }
			ok: bool
			buffer, ok = qwen4_buffer_create(t, &ctx, u64(size), .Device_Local)
			if !ok { return }
			if len(values[index]) > 0 {
				if err := upload_bytes(&ctx, &buffer, slice.to_bytes(values[index])); err != .None { return }
			}
		}
		ptrs: [9]^Buffer
		for &buffer, index in buffers { ptrs[index] = &buffer }
		pipeline, p_ok := qwen4_pipeline_create(t, &ctx, "hc_fused.spv", 9, size_of(Qwen4_HC_Params))
		if !p_ok { return }
		defer qwen4_pipeline_destroy(&ctx, &pipeline)

		for mode in ([2]u32{1, 2}) {
			copy(residual, residual_initial)
			if err := upload_bytes(&ctx, &buffers[0], slice.to_bytes(residual)); err != .None { return }
			params := Qwen4_HC_Params{
				operation = mode, streams = u32(streams), width = WIDTH,
				low_rank = LOW_RANK, eps = 1e-5,
			}
			groups_y := (WIDTH + 255) / 256
			if !qwen4_dispatch_single(t, &ctx, &pipeline, ptrs[:], &params, u32(size_of(params)), TOKENS, u32(groups_y)) {
				return
			}
			got, got_ok := qwen4_download_f32(t, &ctx, &buffers[0], len(residual))
			if !got_ok { return }
			defer delete(got)
			want := make([]f32, len(residual))
			defer delete(want)
			copy(want, residual_initial)
			for token in 0..<TOKENS {
				for stream in 0..<streams {
					injection := 2.0 / (1.0 + math.exp(-f64(hc_state[token*streams+stream])))
					for ch in 0..<WIDTH {
						index := (token*streams+stream)*WIDTH + ch
						if mode == 1 {
							want[index] = f32(f64(want[index]) + f64(input_data[token*WIDTH+ch])*injection)
						} else {
							want[index] = input_data[token*WIDTH+ch]
						}
					}
				}
			}
			qwen4_expect_close(t, got, want, fmt.tprintf("hc_fused mode %d streams %d", mode, streams))
		}
	}
}
