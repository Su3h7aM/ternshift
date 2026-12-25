package vk

import "core:fmt"
import "core:math"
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

qwen4_gdn_trunk_params :: proc(tokens, state_offset: int) -> Qwen4_GDN_Trunk_Params {
	return {
		n_qk_heads = QWEN4_GDN_TRUNK_QK_HEADS,
		n_v_heads = QWEN4_GDN_TRUNK_V_HEADS,
		head_dim = QWEN4_GDN_TRUNK_HEAD_DIM,
		kernel_size = QWEN4_GDN_TRUNK_KERNEL,
		n_tokens = u32(tokens),
		snapshot_enabled = 0,
		state_offset = u32(state_offset),
		eps = QWEN4_GDN_TRUNK_EPS,
	}
}

qwen4_gdn_trunk_dispatch :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	test_case: ^Qwen4_GDN_Trunk_Case,
	params: Qwen4_GDN_Trunk_Params,
) -> bool {
	buffers := qwen4_gdn_trunk_buffers(test_case)
	copy := params
	return qwen4_dispatch_single(
		t,
		ctx,
		&test_case.pipeline,
		buffers[:],
		&copy,
		u32(size_of(copy)),
		QWEN4_GDN_TRUNK_QK_HEADS,
	)
}

// CPU scratch and weights for one causal window of the fused trunk step.
Qwen4_GDN_Trunk_Ref :: struct {
	qk_heads:      int,
	v_heads:       int,
	head_dim:      int,
	kernel:        int,
	channels:      int,
	conv_channels: int,
	eps:           f32,

	conv_state:  []f32,
	conv_weight: []f32,
	ssm_a:       []f32,
	dt_bias:     []f32,
	norm_weight: []f32,
	state:       []f32,

	merged:    []f32,
	q:         []f32,
	k:         []f32,
	v:         []f32,
	z:         []f32,
	beta:      []f32,
	decay:     []f32,
	recurrent: []f32,
	out:       []f32,
}

// Applies one recurrent GDN token to a value-head major state matrix.
//
// The Qwen4exp checkpoint repeats a narrower Q/K projection instead of expanding
// it, so value head `h` reads Q/K head `h % n_qk_heads`; that is the pairing
// `src/model/qwen4_forward.odin` reproduces. `cpu.qwen4_gdn_recurrent_step`
// implements the repeat-interleave pairing used by expanded checkpoints, so the
// recurrence is spelled out here to keep the parity check on checkpoint
// semantics.
qwen4_gdn_trunk_ref_recurrent :: proc(
	out, state, q, k, v, decay, beta: []f32,
	n_qk_heads, n_v_heads, state_dim: int,
) {
	inv_sqrt_dim := 1.0/math.sqrt_f32(f32(state_dim))
	for head in 0..<n_v_heads {
		qk_base := (head%n_qk_heads)*state_dim
		head_base := head*state_dim*state_dim
		v_base := head*state_dim
		decay_scale := math.exp_f32(decay[head])
		for i in 0..<state_dim {
			for j in 0..<state_dim {
				state[head_base+i*state_dim+j] *= decay_scale
			}
		}
		for j in 0..<state_dim {
			prediction := f32(0)
			for i in 0..<state_dim {
				prediction += state[head_base+i*state_dim+j]*k[qk_base+i]
			}
			delta := (v[v_base+j]-prediction)*beta[head]
			for i in 0..<state_dim {
				state[head_base+i*state_dim+j] += k[qk_base+i]*delta
			}
		}
		for j in 0..<state_dim {
			value := f32(0)
			for i in 0..<state_dim {
				value += state[head_base+i*state_dim+j]*q[qk_base+i]
			}
			out[v_base+j] = value*inv_sqrt_dim
		}
	}
}

// Runs one token of the fused trunk step on the CPU: convolution and history
// shift, Q/K split plus L2 norm, gates, recurrence, RMSNorm and sigmoid Z gate.
qwen4_gdn_trunk_ref_step :: proc(ref: ^Qwen4_GDN_Trunk_Ref, conv_input, beta_alpha, dst: []f32) {
	cpu.qwen4_gdn_conv_step(
		ref.merged[:ref.conv_channels],
		ref.conv_state,
		ref.conv_weight,
		conv_input[:ref.conv_channels],
		ref.conv_channels,
		ref.kernel,
	)
	// Z keeps its raw projection, so the convolved prefix is spliced with it.
	copy(ref.merged[ref.conv_channels:], conv_input[ref.conv_channels:ref.channels])
	cpu.qwen4_gdn_split_qkv_gate(
		ref.q,
		ref.k,
		ref.v,
		ref.z,
		ref.merged,
		ref.qk_heads,
		ref.v_heads,
		ref.head_dim,
	)
	cpu.qwen4_gdn_l2_norm_heads(ref.q, ref.qk_heads, ref.head_dim, ref.eps)
	cpu.qwen4_gdn_l2_norm_heads(ref.k, ref.qk_heads, ref.head_dim, ref.eps)
	cpu.qwen4_gdn_compute_gates(ref.beta, ref.decay, beta_alpha, ref.ssm_a, ref.dt_bias)
	qwen4_gdn_trunk_ref_recurrent(
		ref.out,
		ref.state,
		ref.q,
		ref.k,
		ref.v,
		ref.decay,
		ref.beta,
		ref.qk_heads,
		ref.v_heads,
		ref.head_dim,
	)
	cpu.qwen4_gdn_norm_gate(dst, ref.out, ref.z, ref.norm_weight, ref.v_heads, ref.head_dim, ref.eps)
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
	for name in ([]string{"gdn_prefill_portable.spv", "gdn_prefill.spv"}) {
		test_case, ok := qwen4_gdn_trunk_case_create(t, &ctx, TOKENS+1, 1, name)
		if !ok {
			return
		}
		defer qwen4_gdn_trunk_case_destroy(&ctx, &test_case)
		buffers := qwen4_gdn_trunk_buffers(&test_case)
		if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_input, input) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &test_case.norm_weight, weight[:]) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &test_case.output, output) ||
		   !qwen4_dispatch_single(
			t, &ctx, &test_case.pipeline, buffers[:], &params, u32(size_of(params)), HEADS, (TOKENS+1)/2,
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

@(test)
qwen4_gdn_trunk_fused_window_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GDN trunk GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	qk_heads := QWEN4_GDN_TRUNK_QK_HEADS
	v_heads := QWEN4_GDN_TRUNK_V_HEADS
	dim := QWEN4_GDN_TRUNK_HEAD_DIM
	kernel := QWEN4_GDN_TRUNK_KERNEL
	eps := QWEN4_GDN_TRUNK_EPS
	windows := 4
	conv_channels := 2*qk_heads*dim + v_heads*dim
	channels := 2*qk_heads*dim + 2*v_heads*dim
	state_count := v_heads*dim*dim
	head_count := v_heads*dim
	history_count := (kernel-1)*channels

	conv_input := make([]f32, windows*channels)
	defer delete(conv_input)
	qwen4_fill_random(conv_input, 0x8a01, 0.15)
	conv_weight := make([]f32, conv_channels*kernel)
	defer delete(conv_weight)
	qwen4_fill_random(conv_weight, 0x8a02, 0.08)
	conv_state_initial := make([]f32, history_count)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, 0x8a03, 0.05)
	beta_alpha := make([]f32, windows*2*v_heads)
	defer delete(beta_alpha)
	qwen4_fill_random(beta_alpha, 0x8a04, 0.4)
	ssm_a := make([]f32, v_heads)
	defer delete(ssm_a)
	dt_bias := make([]f32, v_heads)
	defer delete(dt_bias)
	for i in 0..<v_heads {
		ssm_a[i] = -0.3 - f32(i%5)*0.05
		dt_bias[i] = f32(i%7-3)*0.02
	}
	state_initial := make([]f32, state_count)
	defer delete(state_initial)
	qwen4_fill_random(state_initial, 0x8a05, 0.012)
	norm_weight := make([]f32, dim)
	defer delete(norm_weight)
	for &value, i in norm_weight {
		value = 0.9 + f32(i%11)*0.02
	}

	// CPU reference: the window applied token by token.
	cpu_state := make([]f32, state_count)
	defer delete(cpu_state)
	copy(cpu_state, state_initial)
	cpu_history := make([]f32, history_count)
	defer delete(cpu_history)
	copy(cpu_history, conv_state_initial)
	cpu_outputs := make([]f32, windows*head_count)
	defer delete(cpu_outputs)
	ref := Qwen4_GDN_Trunk_Ref {
		qk_heads      = qk_heads,
		v_heads       = v_heads,
		head_dim      = dim,
		kernel        = kernel,
		channels      = channels,
		conv_channels = conv_channels,
		eps           = eps,
		conv_state    = cpu_history,
		conv_weight   = conv_weight,
		ssm_a         = ssm_a,
		dt_bias       = dt_bias,
		norm_weight   = norm_weight,
		state         = cpu_state,
		merged        = make([]f32, channels),
		q             = make([]f32, qk_heads*dim),
		k             = make([]f32, qk_heads*dim),
		v             = make([]f32, head_count),
		z             = make([]f32, head_count),
		beta          = make([]f32, v_heads),
		decay         = make([]f32, v_heads),
		recurrent     = make([]f32, head_count),
		out           = make([]f32, head_count),
	}
	defer delete(ref.merged)
	defer delete(ref.q)
	defer delete(ref.k)
	defer delete(ref.v)
	defer delete(ref.z)
	defer delete(ref.beta)
	defer delete(ref.decay)
	defer delete(ref.recurrent)
	defer delete(ref.out)
	for window in 0..<windows {
		qwen4_gdn_trunk_ref_step(
			&ref,
			conv_input[window*channels:(window+1)*channels],
			beta_alpha[window*2*v_heads:(window+1)*2*v_heads],
			cpu_outputs[window*head_count:(window+1)*head_count],
		)
	}

	test_case, case_ok := qwen4_gdn_trunk_case_create(t, &ctx, windows, 1)
	if !case_ok {
		return
	}
	defer qwen4_gdn_trunk_case_destroy(&ctx, &test_case)
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_weight, conv_weight) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.ssm_a, ssm_a) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.dt_bias, dt_bias) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.norm_weight, norm_weight) {
		return
	}

	// `M = 1` decode, four times: the reference schedule the fusion replaces.
	chain_outputs := make([]f32, windows*head_count)
	defer delete(chain_outputs)
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.recurrent, state_initial) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_state, conv_state_initial) {
		return
	}
	for window in 0..<windows {
		if !qwen4_gdn_trunk_upload(
			t,
			&ctx,
			&test_case.conv_input,
			conv_input[window*channels:(window+1)*channels],
		) {
			return
		}
		if !qwen4_gdn_trunk_upload(
			t,
			&ctx,
			&test_case.beta_alpha,
			beta_alpha[window*2*v_heads:(window+1)*2*v_heads],
		) {
			return
		}
		if !qwen4_gdn_trunk_dispatch(t, &ctx, &test_case, qwen4_gdn_trunk_params(1, 0)) {
			return
		}
		got, got_ok := qwen4_download_f32(t, &ctx, &test_case.output, head_count)
		if !got_ok {
			return
		}
		copy(chain_outputs[window*head_count:(window+1)*head_count], got)
		delete(got)
	}
	chain_state, chain_state_ok := qwen4_download_f32(t, &ctx, &test_case.recurrent, state_count)
	if !chain_state_ok {
		return
	}
	defer delete(chain_state)
	chain_history, chain_history_ok := qwen4_download_f32(
		t,
		&ctx,
		&test_case.conv_state,
		history_count,
	)
	if !chain_history_ok {
		return
	}
	defer delete(chain_history)

	// `M = 4` in one dispatch, from the same initial state.
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.recurrent, state_initial) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_state, conv_state_initial) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.conv_input, conv_input) {
		return
	}
	if !qwen4_gdn_trunk_upload(t, &ctx, &test_case.beta_alpha, beta_alpha) {
		return
	}
	window_params := qwen4_gdn_trunk_params(windows, 0)
	window_params.snapshot_enabled = 1
	if !qwen4_gdn_trunk_dispatch(t, &ctx, &test_case, window_params) {
		return
	}
	window_outputs, window_outputs_ok := qwen4_download_f32(
		t,
		&ctx,
		&test_case.output,
		windows*head_count,
	)
	if !window_outputs_ok {
		return
	}
	defer delete(window_outputs)
	window_state, window_state_ok := qwen4_download_f32(t, &ctx, &test_case.recurrent, state_count)
	if !window_state_ok {
		return
	}
	defer delete(window_state)
	window_history, window_history_ok := qwen4_download_f32(
		t,
		&ctx,
		&test_case.conv_state,
		history_count,
	)
	if !window_history_ok {
		return
	}
	defer delete(window_history)
	snapshot, snapshot_ok := qwen4_download_f32(t, &ctx, &test_case.snapshot, state_count)
	if !snapshot_ok {
		return
	}
	defer delete(snapshot)

	qwen4_expect_close(t, chain_outputs, cpu_outputs, "M=1 x4 head outputs")
	qwen4_expect_close(t, chain_state, cpu_state, "M=1 x4 recurrent state")
	qwen4_expect_close(t, chain_history, cpu_history, "M=1 x4 conv history")
	qwen4_expect_close(t, window_outputs, cpu_outputs, "M=4 head outputs")
	qwen4_expect_close(t, window_outputs, chain_outputs, "M=4 outputs vs M=1 x4")
	qwen4_expect_close(t, window_state, cpu_state, "M=4 recurrent state")
	qwen4_expect_close(t, window_state, chain_state, "M=4 state vs M=1 x4")
	qwen4_expect_close(t, window_history, cpu_history, "M=4 conv history")
	qwen4_expect_close(t, window_history, chain_history, "M=4 history vs M=1 x4")
	qwen4_expect_close(t, snapshot, state_initial, "M=4 rollback snapshot")
}
