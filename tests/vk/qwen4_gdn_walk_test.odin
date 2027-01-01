package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"

// The prefill walk of the recurrent state must follow `gdn_prefill` operation 1: the
// outputs of each token and the state, for batches that do not fill the last block, a
// second batch that starts from the state of the first, and decays near zero.
@(test)
qwen4_gdn_walk_matches_token_steps :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GDN walk test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if ctx.caps.subgroup_size != 64 {
		fmt.println("skipping GDN walk test: the kernel needs subgroups of 64")
		return
	}
	DIM :: QWEN4_GDN_TRUNK_HEAD_DIM
	QK :: QWEN4_GDN_TRUNK_QK_HEADS
	HEADS :: QWEN4_GDN_TRUNK_V_HEADS
	CHANNELS :: 2*(QK+HEADS)*DIM
	BATCHES := [?]int{37, 6, 64, 1}
	MAX :: 64
	STATE :: HEADS*DIM*DIM
	Params :: struct #packed {
		n_qk_heads, n_v_heads, head_dim, kernel_size: u32,
		n_tokens, snapshot_enabled, state_offset: u32,
		eps: f32,
		operation, window_start: u32,
	}
	names := [3]string{"gdn_prefill.spv", "gdn_walk.spv", "gdn_prefill_wg256.spv"}
	cases: [3]Qwen4_GDN_Trunk_Case
	defer for &entry in cases { qwen4_gdn_trunk_case_destroy(&ctx, &entry) }
	seed := u32(0x51c3)
	state := make([]f32, 2*STATE, context.temp_allocator)
	qwen4_fill_random(state, 0x51c4, 0.1)
	a, bias: [HEADS]f32
	for head in 0 ..< HEADS {
		a[head], bias[head] = -(0.5 + f32(head%16)), 0.1*qwen4_rand(&seed)
	}
	for name, index in names {
		ok: bool
		if cases[index], ok = qwen4_gdn_trunk_case_create(t, &ctx, MAX+1, 2, name); !ok {
			return
		}
		if index == 2 && ctx.caps.subgroup_size != 64 {
			continue
		}
		if !qwen4_gdn_trunk_upload(t, &ctx, &cases[index].recurrent, state) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &cases[index].ssm_a, a[:]) ||
		   !qwen4_gdn_trunk_upload(t, &ctx, &cases[index].dt_bias, bias[:]) {
			return
		}
	}
	input := make([]f32, (MAX+1)*CHANNELS, context.temp_allocator)
	gates := make([]f32, (MAX+1)*2*HEADS, context.temp_allocator)
	sentinel := make([]f32, (MAX+1)*HEADS*DIM, context.temp_allocator)
	slice.fill(sentinel, -7.25)
	for tokens, batch in BATCHES {
		qwen4_fill_random(input, 0x6000+u32(batch), 1)
		for token in 0 ..= MAX {
			for head in 0 ..< 2*QK {
				row := input[token*CHANNELS+head*DIM:][:DIM]
				squares: f32
				for value in row { squares += value*value }
				for &value in row { value /= math.sqrt(squares) }
			}
			for head in 0 ..< HEADS {
				gates[token*2*HEADS+head] = 2*qwen4_rand(&seed)
				// Some tokens clear the state of a head.
				gates[token*2*HEADS+HEADS+head] = 60 if (token+head)%23 == 5 else -5+2*qwen4_rand(&seed)
			}
		}
		params := Params{
			n_qk_heads = QK, n_v_heads = HEADS, head_dim = DIM, kernel_size = QWEN4_GDN_TRUNK_KERNEL,
			n_tokens = u32(tokens), state_offset = STATE, eps = QWEN4_GDN_TRUNK_EPS, operation = 1,
		}
		outputs, states: [3][]f32
		defer for index in 0 ..< 3 { delete(outputs[index]); delete(states[index]) }
		for &entry, index in cases {
			buffers := qwen4_gdn_trunk_buffers(&entry)
			ok: bool
			if !qwen4_gdn_trunk_upload(t, &ctx, &entry.conv_input, input) ||
			   !qwen4_gdn_trunk_upload(t, &ctx, &entry.beta_alpha, gates) ||
			   !qwen4_gdn_trunk_upload(t, &ctx, &entry.output, sentinel) ||
			   !qwen4_dispatch_single(t, &ctx, &entry.pipeline, buffers[:], &params, u32(size_of(params)), 4 if index != 1 else 2, HEADS) {
				return
			}
			if outputs[index], ok = qwen4_download_f32(t, &ctx, &entry.output, len(sentinel)); !ok { return }
			if states[index], ok = qwen4_download_f32(t, &ctx, &entry.recurrent, 2*STATE); !ok { return }
		}
		for pair, what in ([2][3][]f32{outputs, states}) {
			live := what == 0 ? pair[0][:tokens*HEADS*DIM] : pair[0][STATE:]
			peak, worst: f32
			for value in live { peak = max(peak, abs(value)) }
			for value, index in pair[0] { worst = max(worst, abs(value-pair[1][index])) }
			testing.expectf(t, peak > 0.01 && worst <= 2e-6*max(peak, 1), "batch %d, %s: difference %v of %v", batch, "outputs" if what == 0 else "state", worst, peak)
		}
		if ctx.caps.subgroup_size == 64 {
			for what in 0 ..< 2 {
				base_values := what == 0 ? outputs[0] : states[0]
				wide_values := what == 0 ? outputs[2] : states[2]
				live := what == 0 ? base_values[:tokens*HEADS*DIM] : base_values[STATE:]
				peak, worst: f32
				for value in live { peak = max(peak, abs(value)) }
				for value, index in base_values { worst = max(worst, abs(value-wide_values[index])) }
				testing.expectf(t, peak > 0.01 && worst <= 2e-6*max(peak, 1), "batch %d wide, %s: difference %v of %v", batch, "outputs" if what == 0 else "state", worst, peak)
			}
		}

		testing.expect(t, slice.equal(outputs[1][tokens*HEADS*DIM:], sentinel[tokens*HEADS*DIM:]))
		testing.expect(t, slice.equal(states[1][:STATE], state[:STATE]))
	}
}
