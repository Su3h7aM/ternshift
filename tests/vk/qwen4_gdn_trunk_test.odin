package vk

import "core:fmt"
import "core:slice"
import "core:testing"

import "../cpu"

// The fused trunk shader folds the causal convolution, the beta/decay gates, the
// delta-rule recurrence, the head RMSNorm and the sigmoid Z gate into one
// dispatch for a causal window of `M` tokens. These tests drive the checkpoint
// dimensions (16 Q/K heads, 32 value heads, head width 128, kernel 4) and check
// that a window matches both the CPU reference and `M` sequential decodes.
QWEN4_GDN_TRUNK_QK_HEADS :: 16
QWEN4_GDN_TRUNK_V_HEADS :: 32
QWEN4_GDN_TRUNK_HEAD_DIM :: 128
QWEN4_GDN_TRUNK_KERNEL :: 4
QWEN4_GDN_TRUNK_EPS :: f32(1e-5)
QWEN4_GDN_TRUNK_BINDINGS :: 10

// Mirrors the `qwen4_gdn_trunk.comp` push constants.
Qwen4_GDN_Trunk_Params :: struct #packed {
	n_qk_heads:       u32,
	n_v_heads:        u32,
	head_dim:         u32,
	kernel_size:      u32,
	n_tokens:         u32,
	snapshot_enabled: u32,
	state_offset:     u32,
	eps:              f32,
	window_start:     u32,
	state_only:       u32,
}

#assert(size_of(Qwen4_GDN_Trunk_Params) == 40)

Qwen4_GDN_Trunk_Case :: struct {
	pipeline:    Qwen4_Test_Pipeline,
	conv_input:  Buffer,
	conv_state:  Buffer,
	conv_weight: Buffer,
	beta_alpha:  Buffer,
	ssm_a:       Buffer,
	dt_bias:     Buffer,
	recurrent:   Buffer,
	norm_weight: Buffer,
	output:      Buffer,
	snapshot:    Buffer,
}

// Bindings in shader order. Returned by value because a slice literal would
// dangle once this frame unwinds.
qwen4_gdn_trunk_buffers :: proc(test_case: ^Qwen4_GDN_Trunk_Case) -> [QWEN4_GDN_TRUNK_BINDINGS]^Buffer {
	return {
		&test_case.conv_input,
		&test_case.conv_state,
		&test_case.conv_weight,
		&test_case.beta_alpha,
		&test_case.ssm_a,
		&test_case.dt_bias,
		&test_case.recurrent,
		&test_case.norm_weight,
		&test_case.output,
		&test_case.snapshot,
	}
}

qwen4_gdn_trunk_case_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	windows, layers: int,
	shader_name := "gdn_verify.spv",
) -> (test_case: Qwen4_GDN_Trunk_Case, ok: bool) {
	pipeline, pipeline_ok := qwen4_pipeline_create(
		t,
		ctx,
		shader_name,
		QWEN4_GDN_TRUNK_BINDINGS,
		u32(size_of(Qwen4_GDN_Trunk_Params)),
	)
	if !pipeline_ok {
		return {}, false
	}
	test_case.pipeline = pipeline

	dim := QWEN4_GDN_TRUNK_HEAD_DIM
	conv_channels := 2*QWEN4_GDN_TRUNK_QK_HEADS*dim + QWEN4_GDN_TRUNK_V_HEADS*dim
	channels := conv_channels + QWEN4_GDN_TRUNK_V_HEADS*dim
	state_per_layer := QWEN4_GDN_TRUNK_V_HEADS*dim*dim
	// conv_input, conv_state, conv_weight, beta_alpha, ssm_a, dt_bias,
	// recurrent, norm_weight, output, snapshot.
	sizes := [QWEN4_GDN_TRUNK_BINDINGS]u64 {
		u64(windows*channels*size_of(f32)),
		u64((QWEN4_GDN_TRUNK_KERNEL-1)*channels*size_of(f32)),
		u64(conv_channels*QWEN4_GDN_TRUNK_KERNEL*size_of(f32)),
		u64(windows*2*QWEN4_GDN_TRUNK_V_HEADS*size_of(f32)),
		u64(QWEN4_GDN_TRUNK_V_HEADS*size_of(f32)),
		u64(QWEN4_GDN_TRUNK_V_HEADS*size_of(f32)),
		u64(layers*state_per_layer*size_of(f32)),
		u64(dim*size_of(f32)),
		u64(windows*QWEN4_GDN_TRUNK_V_HEADS*dim*size_of(f32)),
		// One layer is enough: rollback only ever restores the live window.
		u64(state_per_layer*size_of(f32)),
	}
	targets := qwen4_gdn_trunk_buffers(&test_case)
	for target, index in targets {
		buffer, buffer_ok := qwen4_buffer_create(t, ctx, sizes[index], .Device_Local)
		if !buffer_ok {
			qwen4_gdn_trunk_case_destroy(ctx, &test_case)
			return {}, false
		}
		target^ = buffer
	}
	return test_case, true
}

qwen4_gdn_trunk_case_destroy :: proc(ctx: ^Compute_Context, test_case: ^Qwen4_GDN_Trunk_Case) {
	for target in qwen4_gdn_trunk_buffers(test_case) {
		if target.handle != 0 {
			destroy_buffer(ctx, target)
		}
	}
	qwen4_pipeline_destroy(ctx, &test_case.pipeline)
}

qwen4_gdn_trunk_upload :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	values: []f32,
) -> bool {
	if err := upload_bytes(ctx, buffer, slice.to_bytes(values)); err != .None {
		testing.expectf(t, false, "upload_bytes: %s", vk_error_string(err))
		return false
	}
	return true
}

@(test)
qwen4_gdn_odd_verify_norm_gate :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GDN verification norm gate: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	TOKENS :: 3
	DIM :: QWEN4_GDN_TRUNK_HEAD_DIM
	HEADS :: QWEN4_GDN_TRUNK_V_HEADS
	WIDTH :: HEADS * DIM
	CHANNELS :: 2 * QWEN4_GDN_TRUNK_QK_HEADS * DIM + 2 * WIDTH
	input := make([]f32, TOKENS*CHANNELS)
	defer delete(input)
	output := make([]f32, (TOKENS+1)*WIDTH)
	defer delete(output)
	want := make([]f32, TOKENS*WIDTH)
	defer delete(want)
	weight: [DIM]f32
	seed := u32(0x6d31)
	for &value in weight {
		value = 1 + qwen4_rand(&seed)*0.5
	}
	for &value in output {
		value = qwen4_rand(&seed)
	}
	for token in 0..<TOKENS {
		end := (token+1)*CHANNELS
		gate := input[end-WIDTH:end]
		for &value in gate {
			value = qwen4_rand(&seed)
		}
		start := token*WIDTH
		cpu.qwen4_gdn_norm_gate(
			want[start:][:WIDTH], output[start:][:WIDTH], gate, weight[:], HEADS, DIM, QWEN4_GDN_TRUNK_EPS,
		)
	}

	params := struct #packed {
		n_qk_heads, n_v_heads, head_dim, kernel_size: u32,
		n_tokens, snapshot_enabled, state_offset: u32,
		eps: f32,
		operation, window_start: u32,
	}{
		n_qk_heads = QWEN4_GDN_TRUNK_QK_HEADS, n_v_heads = HEADS, head_dim = DIM,
		kernel_size = QWEN4_GDN_TRUNK_KERNEL, n_tokens = TOKENS, eps = QWEN4_GDN_TRUNK_EPS,
		operation = 2,
	}
	for name in ([]string{"gdn_prefill_portable.spv", "gdn_prefill.spv", "gdn_prefill_wg256.spv"}) {
		if name == "gdn_prefill_wg256.spv" && ctx.caps.subgroup_size != 64 {
			continue
		}
		test_case, ok := qwen4_gdn_trunk_case_create(t, &ctx, TOKENS+1, 1, name)
		if !ok {
			return
		}
		defer qwen4_gdn_trunk_case_destroy(&ctx, &test_case)
		buffers := qwen4_gdn_trunk_buffers(&test_case)
		groups_y := u32((TOKENS+1)/2)
		if name == "gdn_prefill_wg256.spv" {
			groups_y = u32((TOKENS+1+3)/4)
		}
		if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_input, input) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &test_case.norm_weight, weight[:]) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &test_case.output, output) ||
		   !qwen4_dispatch_single(
			t, &ctx, &test_case.pipeline, buffers[:], &params, u32(size_of(params)), HEADS, groups_y,
		) {
			return
		}
		got, downloaded := qwen4_download_f32(t, &ctx, &test_case.output, len(output))
		if !downloaded {
			return
		}
		defer delete(got)
		qwen4_expect_close(t, got[:len(want)], want, name)
		testing.expectf(t, slice.equal(got[len(want):], output[len(want):]), "%s wrote the inactive row", name)
	}
}
