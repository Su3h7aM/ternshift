package cpu

import "core:math"
import "core:mem"
import "core:testing"
import "../quant"
import "../tensor"

@(private)
qwen4_expect_close :: proc(t: ^testing.T, got, want: []f32, tol: f32, label: string) {
	if len(got) < len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	for i in 0..<len(want) {
		diff := math.abs(got[i]-want[i])
		if diff > tol*(1.0+math.abs(want[i])) {
			testing.expectf(t, false, "%s[%d]: got %v, want %v", label, i, got[i], want[i])
			return
		}
	}
}

@(private)
qwen4_test_silu :: proc(x: f32) -> f32 {
	return x/(1.0+math.exp_f32(-x))
}

@(private)
qwen4_test_sigmoid :: proc(x: f32) -> f32 {
	return 1.0/(1.0+math.exp_f32(-x))
}

@(private)
qwen4_test_mat_weight :: proc(values: []f32, rows, cols: int) -> Mat_Weight {
	return Mat_Weight{data = pack_bytes(values), dtype = .F32, rows = rows, cols = cols}
}

@(private)
qwen4_test_softplus :: proc(x: f32) -> f32 {
	if x > 20 {
		return x
	}
	if x < -20 {
		return math.exp_f32(x)
	}
	return math.ln_f32(1.0+math.exp_f32(x))
}

@(test)
qwen4_hc_merged_projection_matches_scalar_reference :: proc(t: ^testing.T) {
	width :: 2
	streams :: 4
	flat_width :: width*streams
	low_rank :: 256

	residual := make([]f32, flat_width)
	defer delete(residual)
	for i in 0..<flat_width {
		residual[i] = f32(i-3)*0.2
	}
	norm := make([]f32, flat_width)
	defer delete(norm)
	for &value in norm {
		value = 1.0
	}
	down_inject_values := make([]f32, (low_rank+streams)*flat_width)
	defer delete(down_inject_values)
	for row in 0..<low_rank {
		for col in 0..<flat_width {
			down_inject_values[row*flat_width+col] = f32((row*3+col*5)%13-6)*0.002
		}
	}
	for stream in 0..<streams {
		for col in 0..<flat_width {
			down_inject_values[(low_rank+stream)*flat_width+col] = f32((stream+1)*(col+2))*0.01
		}
	}
	up_values := make([]f32, flat_width*low_rank)
	defer delete(up_values)
	for row in 0..<flat_width {
		for col in 0..<low_rank {
			up_values[row*low_rank+col] = f32((row+col*7)%17-8)*0.0008
		}
	}
	down_inject := qwen4_test_mat_weight(down_inject_values, low_rank+streams, flat_width)
	defer delete(down_inject.data)
	up := qwen4_test_mat_weight(up_values, flat_width, low_rank)
	defer delete(up.data)

	mat_scratch: Scratch
	err := scratch_init(&mat_scratch, low_rank)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&mat_scratch)

	normed := make([]f32, flat_width)
	defer delete(normed)
	projection := make([]f32, low_rank+streams)
	defer delete(projection)
	gate := make([]f32, flat_width)
	defer delete(gate)
	mixed := make([]f32, width)
	defer delete(mixed)
	inject_logits := make([]f32, streams)
	defer delete(inject_logits)
	weights := Qwen4_HC_Weights{
		norm = norm,
		down_inject = down_inject,
		up = up,
		width = width,
		streams = streams,
		low_rank = low_rank,
		eps = 1e-5,
	}
	work := Qwen4_HC_Scratch{normed = normed, projection = projection, gate = gate}
	qwen4_hc_mix(mixed, inject_logits, residual, weights, work, &mat_scratch)

	// Scalar oracle retains the 260 projection rows, scales the complete result
	// by 1/hc before both the down activation and injection split.
	normed_ref := make([]f32, flat_width)
	defer delete(normed_ref)
	for stream in 0..<streams {
		base := stream*width
		sum := f32(0)
		for d in 0..<width {
			sum += residual[base+d]*residual[base+d]
		}
		inv := 1.0/math.sqrt_f32(sum/f32(width)+1e-5)
		for d in 0..<width {
			normed_ref[base+d] = residual[base+d]*inv*norm[base+d]
		}
	}
	projection_ref := make([]f32, low_rank+streams)
	defer delete(projection_ref)
	for row in 0..<low_rank+streams {
		for col in 0..<flat_width {
			projection_ref[row] += down_inject_values[row*flat_width+col]*normed_ref[col]
		}
		projection_ref[row] /= f32(streams)
	}
	for i in 0..<low_rank {
		projection_ref[i] = qwen4_test_silu(projection_ref[i])
	}
	gate_ref := make([]f32, flat_width)
	defer delete(gate_ref)
	for row in 0..<flat_width {
		for col in 0..<low_rank {
			gate_ref[row] += up_values[row*low_rank+col]*projection_ref[col]
		}
	}
	mixed_ref := make([]f32, width)
	defer delete(mixed_ref)
	inject_ref := make([]f32, streams)
	defer delete(inject_ref)
	for stream in 0..<streams {
		inject_ref[stream] = projection_ref[low_rank+stream]
	}
	for channel in 0..<width {
		for stream in 0..<streams {
			index := stream*width+channel
			mixed_ref[channel] += normed_ref[index]*qwen4_test_sigmoid(gate_ref[index])/f32(streams)
		}
	}
	qwen4_expect_close(t, mixed, mixed_ref, 3e-5, "HC mixed")
	qwen4_expect_close(t, inject_logits, inject_ref, 3e-5, "HC 260-column injection split")

	// Separate checkpoints use one down projection and one inject projection.
	down := qwen4_test_mat_weight(down_inject_values[:low_rank*flat_width], low_rank, flat_width)
	defer delete(down.data)
	inject := qwen4_test_mat_weight(down_inject_values[low_rank*flat_width:], streams, flat_width)
	defer delete(inject.data)
	separate_weights := weights
	separate_weights.down_inject = Mat_Weight{}
	separate_weights.down = down
	separate_weights.inject = inject
	mixed_separate := make([]f32, width)
	defer delete(mixed_separate)
	inject_separate := make([]f32, streams)
	defer delete(inject_separate)
	qwen4_hc_mix(mixed_separate, inject_separate, residual, separate_weights, work, &mat_scratch)
	qwen4_expect_close(t, mixed_separate, mixed_ref, 3e-5, "HC separate down/inject mixer")
	qwen4_expect_close(t, inject_separate, inject_ref, 3e-5, "HC separate injection projection")

	// The output head has down/up weights only and skips injection.
	head_down := Mat_Weight{
		data = down_inject.data[:low_rank*flat_width*size_of(f32)],
		dtype = .F32,
		rows = low_rank,
		cols = flat_width,
	}
	head_weights := weights
	head_weights.down_inject = head_down
	mixed_head := make([]f32, width)
	defer delete(mixed_head)
	qwen4_hc_mix(mixed_head, inject_logits[:0], residual, head_weights, work, &mat_scratch)
	qwen4_expect_close(t, mixed_head, mixed_ref, 3e-5, "HC output-head mixer without injection")

	updated := make([]f32, flat_width)
	defer delete(updated)
	copy(updated, residual)
	qwen4_hc_inject(updated, mixed, inject_logits, streams, width)
	updated_ref := make([]f32, flat_width)
	defer delete(updated_ref)
	copy(updated_ref, residual)
	for stream in 0..<streams {
		w := 2.0*qwen4_test_sigmoid(inject_ref[stream])
		for channel in 0..<width {
			updated_ref[stream*width+channel] += mixed_ref[channel]*w
		}
	}
	qwen4_expect_close(t, updated, updated_ref, 1e-6, "HC inject")
	collapsed := make([]f32, width)
	defer delete(collapsed)
	qwen4_hc_collapse(collapsed, updated, streams, width)
	qwen4_expect_close(t, collapsed, []f32{(updated_ref[0]+updated_ref[2]+updated_ref[4]+updated_ref[6])/4, (updated_ref[1]+updated_ref[3]+updated_ref[5]+updated_ref[7])/4}, 1e-6, "HC collapse")
}

@(test)
qwen4_gdn_split_conv_gates_and_l2_norm :: proc(t: ^testing.T) {
	projected := []f32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	q: [2]f32
	k: [2]f32
	v: [4]f32
	z: [4]f32
	qwen4_gdn_split_qkv_gate(q[:], k[:], v[:], z[:], projected, 1, 2, 2)
	qwen4_expect_close(t, q[:], []f32{0, 1}, 0, "GDN Q split")
	qwen4_expect_close(t, k[:], []f32{2, 3}, 0, "GDN K split")
	qwen4_expect_close(t, v[:], []f32{4, 5, 6, 7}, 0, "GDN V split")
	qwen4_expect_close(t, z[:], []f32{8, 9, 10, 11}, 0, "GDN Z split")

	channels :: 3
	kernel :: 4
	state := []f32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	state_ref := make([]f32, len(state))
	defer delete(state_ref)
	copy(state_ref, state)
	weight := make([]f32, channels*kernel)
	defer delete(weight)
	for i in 0..<len(weight) {
		weight[i] = f32(i-4)*0.1
	}
	input := []f32{0.25, -0.5, 1.0}
	out := make([]f32, channels)
	defer delete(out)
	out_ref := make([]f32, channels)
	defer delete(out_ref)
	for channel in 0..<channels {
		acc := f32(0)
		for tap in 0..<kernel-1 {
			acc += state_ref[tap*channels+channel]*weight[channel*kernel+tap]
		}
		acc += input[channel]*weight[channel*kernel+kernel-1]
		out_ref[channel] = qwen4_test_silu(acc)
	}
	for tap in 0..<kernel-2 {
		for channel in 0..<channels {
			state_ref[tap*channels+channel] = state_ref[(tap+1)*channels+channel]
		}
	}
	for channel in 0..<channels {
		state_ref[(kernel-2)*channels+channel] = input[channel]
	}
	qwen4_gdn_conv_step(out, state, weight, input, channels, kernel)
	qwen4_expect_close(t, out, out_ref, 1e-6, "GDN causal conv SiLU")
	qwen4_expect_close(t, state, state_ref, 0, "GDN three-column cache")

	beta_alpha := []f32{-100, 2, -3, 0.7}
	a_log := []f32{-80, 0.3}
	ssm_a := make([]f32, 2)
	defer delete(ssm_a)
	qwen4_gdn_a_from_log(ssm_a, a_log)
	dt_bias := []f32{0.2, -0.7}
	beta := make([]f32, 2)
	defer delete(beta)
	decay := make([]f32, 2)
	defer delete(decay)
	qwen4_gdn_compute_gates(beta, decay, beta_alpha, ssm_a, dt_bias)
	for head in 0..<2 {
		want_beta := qwen4_test_sigmoid(beta_alpha[head])
		want_decay := ssm_a[head]*qwen4_test_softplus(beta_alpha[2+head]+dt_bias[head])
		testing.expectf(t, math.abs(beta[head]-want_beta) < 1e-6, "GDN beta %d", head)
		testing.expectf(t, math.abs(decay[head]-want_decay) < 1e-6*(1+math.abs(want_decay)), "GDN decay %d", head)
	}

	large := []f32{1e20, -1e20, 0, 0, 0, 0}
	qwen4_gdn_l2_norm_heads(large, 2, 3, 1e-6)
	testing.expectf(t, math.abs(large[0]-0.70710677) < 1e-5, "large GDN L2 input did not remain finite: %v", large[0])
	testing.expectf(t, math.abs(large[1]+0.70710677) < 1e-5, "large GDN L2 input sign mismatch: %v", large[1])
	testing.expect_value(t, large[3], f32(0))
	testing.expect_value(t, large[4], f32(0))
	testing.expect_value(t, large[5], f32(0))
}

@(private)
qwen4_gdn_recurrent_ref :: proc(
	out, state, q, k, v, decay, beta: []f32,
	n_qk_heads, n_v_heads, dim: int,
	layout := Qwen4_GDN_Head_Layout.Grouped,
) {
	group_size := n_v_heads/n_qk_heads
	for head in 0..<n_v_heads {
		qk_head := layout == .Interleaved ? head%n_qk_heads : head/group_size
		q_base := qk_head*dim
		state_base := head*dim*dim
		v_base := head*dim
		for i in 0..<dim*dim {
			state[state_base+i] *= math.exp_f32(decay[head])
		}
		for j in 0..<dim {
			pred := f32(0)
			for i in 0..<dim {
				pred += state[state_base+i*dim+j]*k[q_base+i]
			}
			delta := (v[v_base+j]-pred)*beta[head]
			for i in 0..<dim {
				state[state_base+i*dim+j] += k[q_base+i]*delta
			}
		}
		for j in 0..<dim {
			for i in 0..<dim {
				out[v_base+j] += state[state_base+i*dim+j]*q[q_base+i]
			}
			out[v_base+j] /= math.sqrt_f32(f32(dim))
		}
	}
}

@(test)
qwen4_gdn_parallel_head_layouts_match_reference :: proc(t: ^testing.T) {
	dim :: 17
	qk_heads :: 2
	value_heads :: 4
	query, key: [qk_heads*dim]f32
	value: [value_heads*dim]f32
	initial_state: [value_heads*dim*dim]f32
	fill_random(query[:], 11)
	fill_random(key[:], 17)
	fill_random(value[:], 23)
	fill_random(initial_state[:], 29)
	decay := []f32{-0.3, -1.2, -0.5, -2}
	beta := []f32{0.7, 0.2, 0.4, 0.6}
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 3), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	for layout in Qwen4_GDN_Head_Layout {
		state := initial_state
		state_ref := initial_state
		out: [value_heads*dim]f32
		for _ in 0..<2 {
			want: [value_heads*dim]f32
			qwen4_gdn_recurrent_ref(want[:], state_ref[:], query[:], key[:], value[:], decay, beta, qk_heads, value_heads, dim, layout)
			qwen4_gdn_recurrent_step(out[:], state[:], query[:], key[:], value[:], decay, beta, qk_heads, value_heads, dim, &pool, layout)
			qwen4_expect_close(t, out[:], want[:], 2e-6, "parallel GDN readout")
			qwen4_expect_close(t, state[:], state_ref[:], 2e-6, "parallel GDN state")
		}
	}
}

@(test)
qwen4_gdn_batch_matches_steps :: proc(t: ^testing.T) {
	tokens :: 5
	dim :: 7
	qk_heads :: 2
	value_heads :: 4
	query, key: [tokens*qk_heads*dim]f32
	value, want: [tokens*value_heads*dim]f32
	decay, beta: [tokens*value_heads]f32
	initial: [value_heads*dim*dim]f32
	fill_random(query[:], 11)
	fill_random(key[:], 17)
	fill_random(value[:], 23)
	fill_random(initial[:], 29)
	fill_random(beta[:], 31)
	fill_random(decay[:], 37)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 3), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	for layout in Qwen4_GDN_Head_Layout {
		expected := initial
		for token in 0..<tokens {
			qk_offset := token*qk_heads*dim
			gate := token*value_heads
			qwen4_gdn_recurrent_step(
				want[gate*dim:], expected[:], query[qk_offset:], key[qk_offset:],
				value[gate*dim:], decay[gate:], beta[gate:], qk_heads, value_heads, dim, nil, layout,
			)
		}
		for workers in ([]^tensor.Thread_Pool{nil, &pool}) {
			state := initial
			out: [tokens*value_heads*dim]f32
			qwen4_gdn_recurrent_batch(
				out[:], state[:], query[:], key[:], value[:], decay[:], beta[:],
				qk_heads, value_heads, dim, tokens, workers, layout,
			)
			qwen4_expect_close(t, out[:], want[:], 0, "batched GDN readout")
			qwen4_expect_close(t, state[:], expected[:], 0, "batched GDN state")
		}
	}
}

@(test)
qwen4_gdn_recurrent_update_and_norm_gate_match_reference :: proc(t: ^testing.T) {
	dim :: 3
	n_qk_heads :: 1
	n_v_heads :: 2
	q := []f32{0.5, -0.25, 1.0}
	k := []f32{0.2, 0.8, -0.4}
	v := []f32{1, -2, 0.5, 0.25, 0.75, -1}
	decay := []f32{-0.3, -1.2}
	beta := []f32{0.7, 0.2}
	state := make([]f32, n_v_heads*dim*dim)
	defer delete(state)
	for i in 0..<len(state) {
		state[i] = f32(i-7)*0.025
	}
	state_ref := make([]f32, len(state))
	defer delete(state_ref)
	copy(state_ref, state)
	out := make([]f32, n_v_heads*dim)
	defer delete(out)
	out_ref := make([]f32, len(out))
	defer delete(out_ref)
	qwen4_gdn_recurrent_ref(out_ref, state_ref, q, k, v, decay, beta, n_qk_heads, n_v_heads, dim)
	qwen4_gdn_recurrent_step(out, state, q, k, v, decay, beta, n_qk_heads, n_v_heads, dim)
	qwen4_expect_close(t, out, out_ref, 2e-6, "GDN recurrent readout")
	qwen4_expect_close(t, state, state_ref, 2e-6, "GDN recurrent state")

	norm_weight := []f32{1, 0.5, 1.5}
	z := []f32{0, 1, -1, 2, -2, 0.5}
	gated := make([]f32, len(out))
	defer delete(gated)
	qwen4_gdn_norm_gate(gated, out, z, norm_weight, n_v_heads, dim, 1e-5)
	for head in 0..<n_v_heads {
		base := head*dim
		sum := f32(0)
		for d in 0..<dim {
			sum += out[base+d]*out[base+d]
		}
		scale := 1.0/math.sqrt_f32(sum/f32(dim)+1e-5)
		for d in 0..<dim {
			want := out[base+d]*scale*norm_weight[d]*qwen4_test_sigmoid(z[base+d])
			testing.expectf(t, math.abs(gated[base+d]-want) < 1e-6, "GDN norm gate %d", base+d)
		}
	}
	prepared := make([]f32, len(out))
	defer delete(prepared)
	qwen4_gdn_prepare_ssm_out(prepared, gated, n_v_heads, dim)
	qwen4_expect_close(t, prepared, gated, 0, "GDN ssm_out preparation")
}

@(test)
qwen4_imrope_section_limits :: proc(t: ^testing.T) {
	// ggml IMROPE with sections {4,1,1,0}: sectors 0 and 3 are time, 1 height,
	// 2 width, and 4 and 5 fall past the height/width limits to the extra axis.
	values := [12]f32{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0}
	qwen4_rope_imrope(values[:], {2, 5, 9, 7}, 1, 12, 12, {4, 1, 1, 0}, 1)
	for angle, pair in ([6]f32{2, 5, 9, 2, 7, 7}) {
		testing.expect_value(t, values[pair], math.cos_f32(angle))
		testing.expect_value(t, values[pair+6], math.sin_f32(angle))
	}

	// Sections {1,2,2,1} total 6, so pairs 6 and 7 wrap to sectors 0 and 1, and
	// sector 3 is past the time limit 3*1 and takes the extra axis.
	wrapped: [16]f32
	for i in 0..<8 {
		wrapped[i] = 1
	}
	qwen4_rope_imrope(wrapped[:], {2, 5, 9, 7}, 1, 16, 16, {1, 2, 2, 1}, 1)
	for angle, pair in ([8]f32{2, 5, 9, 7, 5, 9, 2, 5}) {
		testing.expect_value(t, wrapped[pair], math.cos_f32(angle))
		testing.expect_value(t, wrapped[pair+8], math.sin_f32(angle))
	}

	axes := [8]int{0, 1, 2, 3, 1, 2, 0, 1}
	for want, pair in axes {
		testing.expect_value(t, qwen4_imrope_axis(pair, {1, 2, 2, 1}), want)
	}
	// Text positions are equal on every axis and reduce to NEOX; an extra-axis
	// position that some pair reads breaks the reduction.
	testing.expect(t, qwen4_imrope_is_neox({4, 4, 4, 4}, 16, {1, 2, 2, 1}))
	testing.expect(t, !qwen4_imrope_is_neox({4, 4, 4, 0}, 16, {1, 2, 2, 1}))
	testing.expect(t, qwen4_imrope_is_neox({4, 4, 4, 0}, 64, {11, 11, 10, 0}))
}

@(test)
qwen4_partial_imrope_and_full_attention_gating :: proc(t: ^testing.T) {
	original := make([]f32, 2*256)
	defer delete(original)
	for i in 0..<len(original) {
		original[i] = f32(i%31-15)*0.03
	}
	imrope := make([]f32, len(original))
	defer delete(imrope)
	copy(imrope, original)
	neox := make([]f32, len(original))
	defer delete(neox)
	copy(neox, original)
	sections := [4]int{11, 11, 10, 0}
	qwen4_rope_imrope(imrope, {7, 7, 7, 0}, 2, 256, 64, sections, 1e7)
	rope_neox_heads(neox, 7, 2, 256, 64, 1e7)
	qwen4_expect_close(t, imrope, neox, 0, "Qwen4 text IMRoPE vs partial NEOX")
	for head in 0..<2 {
		for d in 64..<256 {
			testing.expect_value(t, imrope[head*256+d], original[head*256+d])
		}
	}

	// Non-text positions follow the [11,11,10,0] coordinate assignment.
	axis_input := make([]f32, 256)
	defer delete(axis_input)
	for i in 0..<256 {
		axis_input[i] = f32(i+1)*0.01
	}
	axis_got := make([]f32, 256)
	defer delete(axis_got)
	copy(axis_got, axis_input)
	qwen4_rope_imrope(axis_got, {2, 5, 9, 0}, 1, 256, 64, sections, 1e7)
	axis_positions := [3]f32{2, 5, 9}
	for pair in 0..<32 {
		axis := pair%3
		position := axis_positions[axis]
		theta := position*math.pow_f32(1e7, -2.0*f32(pair)/64.0)
		want0 := axis_input[pair]*math.cos_f32(theta)-axis_input[32+pair]*math.sin_f32(theta)
		want1 := axis_input[pair]*math.sin_f32(theta)+axis_input[32+pair]*math.cos_f32(theta)
		testing.expectf(t, math.abs(axis_got[pair]-want0) < 1e-6, "IMRoPE axis pair %d first value", pair)
		testing.expectf(t, math.abs(axis_got[32+pair]-want1) < 1e-6, "IMRoPE axis pair %d second value", pair)
	}

	packed := []f32{1, 2, -1, -2, 3, 4, 0.5, -0.5}
	q := make([]f32, 4)
	defer delete(q)
	gate := make([]f32, 4)
	defer delete(gate)
	qwen4_full_attention_split_q_gate(q, gate, packed, 2, 2)
	qwen4_expect_close(t, q, []f32{1, 2, 3, 4}, 0, "full attention Q split")
	qwen4_expect_close(t, gate, []f32{-1, -2, 0.5, -0.5}, 0, "full attention gate split")
	qwen4_full_attention_apply_gate(q, gate, 2, 2)
	q_expected := [4]f32{1, 2, 3, 4}
	for i in 0..<4 {
		testing.expectf(t, math.abs(q[i]-q_expected[i]*qwen4_test_sigmoid(gate[i])) < 1e-6, "full attention sigmoid gate %d", i)
	}
}

@(test)
qwen4_qsa_projection_pool_score_topk_and_mask :: proc(t: ^testing.T) {
	query_weight_values := []f32{
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
		1, 1, 1,
	}
	query_weight := qwen4_test_mat_weight(query_weight_values, 4, 3)
	defer delete(query_weight.data)
	key_weight_values := []f32{1, 0, 0, 0, 1, 0}
	key_weight := qwen4_test_mat_weight(key_weight_values, 2, 3)
	defer delete(key_weight.data)
	mat_scratch: Scratch
	err := scratch_init(&mat_scratch, 3)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&mat_scratch)
	input := []f32{1, 2, 3}
	query := make([]f32, 4)
	defer delete(query)
	query_norm := []f32{1, 1, 1, 1}
	qwen4_qsa_project_query(query, input, query_norm, query_weight, {3, 3, 3, 0}, 1, 4, 4, {1, 1, 0, 0}, 1e7, 1e-5, &mat_scratch)
	query_ref := []f32{1, 2, 3, 6}
	sum := f32(0)
	for value in query_ref {
		sum += value*value
	}
	scale := 1.0/math.sqrt_f32(sum/4+1e-5)
	for &value in query_ref {
		value *= scale
	}
	rope_neox_heads(query_ref, 3, 1, 4, 4, 1e7)
	qwen4_expect_close(t, query, query_ref, 2e-6, "QSA projected normalized query")
	key := make([]f32, 2)
	defer delete(key)
	qwen4_qsa_project_key(key, input, key_weight, &mat_scratch)
	qwen4_expect_close(t, key, []f32{1, 2}, 0, "QSA projected key")

	kpool :: 4
	head_dim :: 2
	raw_keys := make([]f32, 2*kpool*head_dim)
	defer delete(raw_keys)
	for member in 0..<kpool {
		raw_keys[member*head_dim] = 1
		raw_keys[member*head_dim+1] = 0
		raw_keys[kpool*head_dim+member*head_dim] = 0
		raw_keys[kpool*head_dim+member*head_dim+1] = 1
	}
	positions := []int{2, 2, 2, 2, 5, 5, 5, 5}
	pooled := make([]f32, 2*head_dim)
	defer delete(pooled)
	qwen4_qsa_pool_keys(pooled, raw_keys, []f32{1, 1}, positions, 2, kpool, head_dim, 2, {1, 0, 0, 0}, 1e7, 1e-5)
	for pool in 0..<2 {
		position := f32(positions[pool*kpool])
		theta := position
		cos_theta := math.cos_f32(theta)
		sin_theta := math.sin_f32(theta)
		want0 := pool == 0 ? 1.4142135*cos_theta : -1.4142135*sin_theta
		want1 := pool == 0 ? 1.4142135*sin_theta : 1.4142135*cos_theta
		testing.expectf(t, math.abs(pooled[pool*head_dim]-want0) < 2e-3, "QSA pool first coordinate %d", pool)
		testing.expectf(t, math.abs(pooled[pool*head_dim+1]-want1) < 2e-3, "QSA pool second coordinate %d", pool)
	}

	queries := []f32{1, 0, 0, 1}
	pool_keys := []f32{0.2, 0, 0.5, 0.5, -1, 0, 0, 2}
	visible_mask := []bool{true, true, false, true}
	scores := make([]f32, 4)
	defer delete(scores)
	qwen4_qsa_scores(scores, queries, pool_keys, visible_mask, 4, 2, 2)
	scale_score := 1.0/math.sqrt_f32(2)
	want_scores := []f32{0.2*scale_score, scale_score, -math.INF_F32, 2*scale_score}
	qwen4_expect_close(t, scores, want_scores, 1e-6, "QSA rectified pool scores")
	selected := make([]int, 4)
	defer delete(selected)
	working_scores := make([]f32, 4)
	defer delete(working_scores)
	count := qwen4_qsa_select_pools(selected, scores, working_scores, visible_mask, 4, 8, kpool)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, selected[0], 3)
	testing.expect_value(t, selected[1], 1)
	members := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	tail := []int{16, 17, 18, 99}
	mask := make([]bool, 19)
	defer delete(mask)
	qwen4_qsa_build_mask(mask, selected[:count], members, tail, len(mask), kpool)
	for i in 0..<19 {
		want := (i >= 4 && i < 8) || (i >= 12 && i < 16) || (i >= 16 && i < 19)
		testing.expectf(t, mask[i] == want, "QSA mask cell %d got %v want %v", i, mask[i], want)
	}
}

@(private)
qwen4_test_hash_rows :: proc(
	rows: []u32,
	current: i64,
	history: []i64,
	multipliers: []u64,
	offsets, vocabs: []u32,
	heads_per_ngram: int,
	eos, image: i64,
) {
	ctx: [3]u64
	ctx[0] = u64(current)
	cut := false
	for back in 1..=2 {
		token := history[2-back]
		if cut || token < 0 || token == eos || token == image {
			cut = true
			ctx[back] = u64(eos)
		} else {
			ctx[back] = u64(token)
		}
	}
	for order in 2..=3 {
		mixed := ctx[0]*multipliers[0]
		for j in 1..<order {
			mixed ~= ctx[j]*multipliers[j]
		}
		for g in 0..<heads_per_ngram {
			h := (order-2)*heads_per_ngram+g
			rows[h] = u32(mixed%u64(vocabs[h]))+offsets[h]
		}
	}
}

@(test)
qwen4_ple_hash_resets_boundaries_and_iq4_rows :: proc(t: ^testing.T) {
	multipliers := []u64{1, 10, 100}
	offsets := []u32{0, 100, 200, 300}
	vocabs := []u32{100, 7, 50, 9}
	rows := make([]u32, 4)
	defer delete(rows)
	history := []i64{3, 5}
	qwen4_ple_hash_token(rows, 7, history, multipliers, offsets, vocabs, 2, 248044, 248056)
	testing.expect_value(t, rows[0], u32(53))
	testing.expect_value(t, rows[1], u32(104))
	testing.expect_value(t, rows[2], u32(231))
	testing.expect_value(t, rows[3], u32(302))

	want := make([]u32, 4)
	defer delete(want)
	qwen4_test_hash_rows(want, 7, history, multipliers, offsets, vocabs, 2, 248044, 248056)
	for i in 0..<4 {
		testing.expect_value(t, rows[i], want[i])
	}
	qwen4_ple_hash_token(rows, 7, []i64{123, 248044}, multipliers, offsets, vocabs, 2, 248044, 248056)
	qwen4_ple_hash_token(want, 7, []i64{456, 248044}, multipliers, offsets, vocabs, 2, 248044, 248056)
	for i in 0..<4 {
		testing.expect_value(t, rows[i], want[i])
	}
	qwen4_ple_hash_token(rows, 7, []i64{123, 248056}, multipliers, offsets, vocabs, 2, 248044, 248056)
	qwen4_ple_hash_token(want, 7, []i64{456, 248056}, multipliers, offsets, vocabs, 2, 248044, 248056)
	for i in 0..<4 {
		testing.expect_value(t, rows[i], want[i])
	}

	blocks: [2]quant.Block_IQ4_NL
	blocks[0].d = quant.f32_to_f16(0.5)
	blocks[1].d = quant.f32_to_f16(0.25)
	for i in 0..<quant.QK4_NL/2 {
		blocks[0].qs[i] = 0x88
		blocks[1].qs[i] = 0x99
	}
	payload := pack_bytes(blocks[:])
	defer delete(payload)
	embeddings := make([]f32, 2*quant.QK4_NL)
	defer delete(embeddings)
	qwen4_ple_embed_rows_iq4_nl(embeddings, payload, []u32{0, 1}, 2, quant.QK4_NL)
	for i in 0..<quant.QK4_NL {
		testing.expect_value(t, embeddings[i], 0.5)
		testing.expect_value(t, embeddings[quant.QK4_NL+i], 3.25)
	}
}

@(test)
qwen4_ple_signed_sqrt_gate_dilated_conv_and_residual :: proc(t: ^testing.T) {
	streams :: 4
	width :: 2
	flat_width :: streams*width
	key := []f32{1, -1, 0.5, 1, -0.5, 1.5, 2, 0.25}
	query := []f32{0.5, -0.5, -1, 0.5, 0.25, -0.5, -2, 1}
	value := []f32{2, -3}
	weight := []f32{1, 1, 1, 1, 1, 1, 1, 1}
	key_norm := make([]f32, flat_width)
	defer delete(key_norm)
	query_norm := make([]f32, flat_width)
	defer delete(query_norm)
	gated := make([]f32, flat_width)
	defer delete(gated)
	gates := make([]f32, streams)
	defer delete(gates)
	qwen4_ple_gate_values(gated, gates, key, query, value, weight, weight, key_norm, query_norm, streams, width, 1e-5)
	for stream in 0..<streams {
		base := stream*width
		key_sum := key[base]*key[base]+key[base+1]*key[base+1]
		query_sum := query[base]*query[base]+query[base+1]*query[base+1]
		similarity := (key[base]*query[base]/math.sqrt_f32(key_sum/2+1e-5)/math.sqrt_f32(query_sum/2+1e-5) +
			key[base+1]*query[base+1]/math.sqrt_f32(key_sum/2+1e-5)/math.sqrt_f32(query_sum/2+1e-5))/math.sqrt_f32(2)
		signed_root := f32(0)
		if similarity != 0 {
			signed_root = math.sqrt_f32(max(math.abs(similarity), 1e-6))
			if similarity < 0 {
				signed_root = -signed_root
			}
		}
		gate := qwen4_test_sigmoid(signed_root)
		testing.expectf(t, math.abs(gates[stream]-gate) < 1e-6, "PLE gate %d", stream)
		for d in 0..<width {
			testing.expectf(t, math.abs(gated[base+d]-value[d]*gate) < 1e-6, "PLE gated value %d", base+d)
		}
	}

	kernel :: 4
	dilation :: 3
	history := make([]f32, (kernel-1)*dilation*flat_width)
	defer delete(history)
	for i in 0..<len(history) {
		history[i] = f32(i%13-6)*0.01
	}
	history_ref := make([]f32, len(history))
	defer delete(history_ref)
	copy(history_ref, history)
	conv_weight := make([]f32, flat_width*kernel)
	defer delete(conv_weight)
	for i in 0..<len(conv_weight) {
		conv_weight[i] = f32(i%7-3)*0.02
	}
	hidden := []f32{0.1, 0.2, -0.1, -0.2, 0.3, 0.4, -0.3, -0.4}
	norm_weight := []f32{1, 1, 1, 1, 1, 1, 1, 1}
	norm_scratch := make([]f32, flat_width)
	defer delete(norm_scratch)
	conv_scratch := make([]f32, flat_width)
	defer delete(conv_scratch)
	out := make([]f32, flat_width)
	defer delete(out)
	qwen4_ple_finish(out, hidden, gated, history, conv_weight, norm_weight, norm_scratch, conv_scratch, streams, width, kernel, dilation, 1e-5)

	norm_ref := make([]f32, flat_width)
	defer delete(norm_ref)
	for stream in 0..<streams {
		base := stream*width
		sum := gated[base]*gated[base]+gated[base+1]*gated[base+1]
		inv := 1.0/math.sqrt_f32(sum/2+1e-5)
		norm_ref[base] = gated[base]*inv
		norm_ref[base+1] = gated[base+1]*inv
	}
	out_ref := make([]f32, flat_width)
	defer delete(out_ref)
	for channel in 0..<flat_width {
		acc := norm_ref[channel]*conv_weight[channel*kernel+kernel-1]
		for tap in 0..<kernel-1 {
			acc += history_ref[tap*dilation*flat_width+channel]*conv_weight[channel*kernel+tap]
		}
		out_ref[channel] = hidden[channel]+gated[channel]+qwen4_test_silu(acc)
	}
	for tap in 0..<len(history)/flat_width-1 {
		for channel in 0..<flat_width {
			history_ref[tap*flat_width+channel] = history_ref[(tap+1)*flat_width+channel]
		}
	}
	last := len(history)/flat_width-1
	for channel in 0..<flat_width {
		history_ref[last*flat_width+channel] = norm_ref[channel]
	}
	qwen4_expect_close(t, out, out_ref, 2e-6, "PLE triple residual")
	qwen4_expect_close(t, history, history_ref, 0, "PLE dilation-3 nine-column history")
}

@(test)
qwen4_moe_softmax_topk_accumulation_and_shared_gate :: proc(t: ^testing.T) {
	logits := []f32{-30, -1, 0.5, 1.2, 0}
	selected := make([]int, 2)
	defer delete(selected)
	selected_weights := make([]f32, 2)
	defer delete(selected_weights)
	probabilities := make([]f32, len(logits))
	defer delete(probabilities)
	count := qwen4_moe_route(selected, selected_weights, logits, probabilities)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, selected[0], 3)
	testing.expect_value(t, selected[1], 2)
	max_logit := f32(1.2)
	all_sum := f32(0)
	for value in logits {
		all_sum += math.exp_f32(value-max_logit)
	}
	p3 := math.exp_f32(logits[3]-max_logit)/all_sum
	p2 := math.exp_f32(logits[2]-max_logit)/all_sum
	selected_sum := p3+p2
	testing.expectf(t, math.abs(selected_weights[0]-p3/selected_sum) < 1e-6, "MoE top expert weight")
	testing.expectf(t, math.abs(selected_weights[1]-p2/selected_sum) < 1e-6, "MoE second expert weight")

	floor_weights := []f32{1e-7, 2e-7}
	qwen4_moe_renormalize_selected(floor_weights)
	testing.expectf(t, math.abs(floor_weights[0]-1e-7/QWEN4_MOE_RENORM_FLOOR) < 1e-7, "MoE clamp renormalization first weight")
	testing.expectf(t, math.abs(floor_weights[1]-2e-7/QWEN4_MOE_RENORM_FLOOR) < 1e-7, "MoE clamp renormalization second weight")

	expert_outputs := []f32{1, 2, 3, 4, -1, 0.5}
	weights := []f32{0.25, 0.75}
	routed := make([]f32, 3)
	defer delete(routed)
	qwen4_moe_accumulate(routed, expert_outputs, weights, 2, 3)
	qwen4_expect_close(t, routed, []f32{3.25, -0.25, 1.125}, 1e-6, "MoE weighted experts")
	shared := []f32{2, -1, 0.5}
	gate_weight := []f32{0.5, 1, -2}
	input := []f32{1, 2, -1}
	shared_gate := qwen4_test_sigmoid(0.5+2+2)
	qwen4_moe_add_shared(routed, shared, gate_weight, input)
	qwen4_expect_close(t, routed, []f32{3.25+2*shared_gate, -0.25-shared_gate, 1.125+0.5*shared_gate}, 1e-6, "MoE sigmoid shared expert")
}

// qsa_select_reference is the original O(n*k) selection loop, kept verbatim as
// the oracle that the scan and radix paths must reproduce exactly.
@(private)
qsa_select_reference :: proc(
	selected: []int,
	scores, visible: []f32,
	visible_mask: []bool,
	n_pool, top_k, kpool: int,
) -> int {
	count := min(len(selected), min(n_pool, top_k/kpool))
	copy(visible[:n_pool], scores[:n_pool])
	for i in 0..<count {
		best_index := -1
		best_score := -math.INF_F32
		for pool in 0..<n_pool {
			if visible_mask != nil && !visible_mask[pool] {
				continue
			}
			if visible[pool] > best_score {
				best_score = visible[pool]
				best_index = pool
			}
		}
		if best_index < 0 || best_score == -math.INF_F32 {
			return i
		}
		selected[i] = best_index
		visible[best_index] = -math.INF_F32
	}
	return count
}

@(private)
qsa_select_next :: proc(state: ^u64) -> u64 {
	value := state^
	value ~= value << 13
	value ~= value >> 7
	value ~= value << 17
	state^ = value
	return value
}

// Fills scores from one of four families: uniform random values, ties around
// both zeros and small magnitudes, +-Inf and NaN only, and ties mixed with specials.
@(private)
qsa_select_fill_scores :: proc(scores: []f32, state: ^u64, family: int) {
	palette := [?]f32{
		0,
		transmute(f32)u32(0x8000_0000),
		1,
		-1,
		0.5,
		transmute(f32)u32(0x0000_0001),
		transmute(f32)u32(0x8000_0001),
		math.INF_F32,
		-math.INF_F32,
		transmute(f32)u32(0x7fc0_0000),
	}
	for &score in scores {
		next := qsa_select_next(state)
		switch family {
		case 0:
			score = f32(next>>40)/f32(1<<24)*2 - 1
		case 1:
			score = palette[next%7]
		case 2:
			score = palette[7+next%3]
		case:
			score = palette[next%u64(len(palette))]
		}
	}
}

// Visible masks: family 1 hides one pool in five, family 2 keeps one in sixteen.
@(private)
qsa_select_fill_mask :: proc(mask: []bool, state: ^u64, family: int) {
	for &visible in mask {
		next := qsa_select_next(state)
		if family == 1 {
			visible = next%5 != 0
		} else {
			visible = next%16 == 0
		}
	}
}

@(private)
qsa_select_check_case :: proc(t: ^testing.T, n_pool, family, mask_family, want_pools: int, seed: u64) {
	state := seed
	scores := make([]f32, n_pool)
	defer delete(scores)
	qsa_select_fill_scores(scores, &state, family)

	mask_storage := make([]bool, n_pool)
	defer delete(mask_storage)
	mask: []bool
	if mask_family != 0 {
		qsa_select_fill_mask(mask_storage, &state, mask_family)
		mask = mask_storage
	}

	top_k := want_pools*QWEN4_QSA_KPOOL
	want_selected := make([]int, want_pools)
	defer delete(want_selected)
	want_visible := make([]f32, n_pool)
	defer delete(want_visible)
	want_count := qsa_select_reference(want_selected, scores, want_visible, mask, n_pool, top_k, QWEN4_QSA_KPOOL)

	got_selected := make([]int, want_pools)
	defer delete(got_selected)
	got_visible := make([]f32, n_pool)
	defer delete(got_visible)
	got_count := qwen4_qsa_select_pools(got_selected, scores, got_visible, mask, n_pool, top_k, QWEN4_QSA_KPOOL)

	if !testing.expectf(t, got_count == want_count, "n_pool=%d family=%d mask=%d pools=%d: count %d, want %d", n_pool, family, mask_family, want_pools, got_count, want_count) {
		return
	}
	for i in 0 ..< want_count {
		if got_selected[i] != want_selected[i] {
			testing.expectf(t, false, "n_pool=%d family=%d mask=%d pools=%d: selected[%d] = %d, want %d", n_pool, family, mask_family, want_pools, i, got_selected[i], want_selected[i])
			return
		}
	}
	for i in 0 ..< n_pool {
		if transmute(u32)got_visible[i] != transmute(u32)want_visible[i] {
			testing.expectf(t, false, "n_pool=%d family=%d mask=%d pools=%d: visible[%d] bits differ", n_pool, family, mask_family, want_pools, i)
			return
		}
	}
}

@(test)
qwen4_qsa_select_pools_matches_reference_bit_for_bit :: proc(t: ^testing.T) {
	pool_counts := [?]int{0, 1, 63, 64, 65, 512, 4096, 8192}
	selection_pools := [?]int{1, 5, 32, 512}
	for n_pool, size_index in pool_counts {
		for family in 0 ..< 4 {
			for mask_family in 0 ..< 3 {
				for want_pools, want_index in selection_pools {
					seed := u64(0x2545_f491_4f6c_dd1d) + u64(size_index)*1009 + u64(family)*101 + u64(mask_family)*11 + u64(want_index)*3
					qsa_select_check_case(t, n_pool, family, mask_family, want_pools, seed)
				}
			}
		}
	}
}

@(test)
qwen4_qsa_select_pools_radix_order_ties_and_exclusions :: proc(t: ^testing.T) {
	n_pool :: 70
	scores := make([]f32, n_pool)
	defer delete(scores)
	for &score in scores {
		score = -math.INF_F32
	}
	scores[3] = 5
	scores[10] = 5
	scores[20] = transmute(f32)u32(0x8000_0000)
	scores[21] = 0
	scores[30] = -math.INF_F32
	scores[40] = transmute(f32)u32(0x7fc0_0000)
	scores[50] = 7
	mask := make([]bool, n_pool)
	defer delete(mask)
	for &visible in mask {
		visible = true
	}
	mask[50] = false

	selected := make([]int, 8)
	defer delete(selected)
	visible := make([]f32, n_pool)
	defer delete(visible)
	count := qwen4_qsa_select_pools(selected, scores, visible, mask, n_pool, 8*QWEN4_QSA_KPOOL, QWEN4_QSA_KPOOL)
	testing.expect_value(t, count, 4)
	testing.expect_value(t, selected[0], 3)
	testing.expect_value(t, selected[1], 10)
	testing.expect_value(t, selected[2], 20)
	testing.expect_value(t, selected[3], 21)
	testing.expect_value(t, visible[50], 7)
}

@(test)
qwen4_qsa_descending_key_orders_scores :: proc(t: ^testing.T) {
	ordered := [?]f32{
		math.INF_F32,
		2,
		1,
		0.5,
		transmute(f32)u32(0x0000_0001),
		0,
		transmute(f32)u32(0x8000_0000),
		transmute(f32)u32(0x8000_0001),
		-1,
		-2,
		-math.INF_F32,
	}
	keys: [len(ordered)]u32
	for value, index in ordered {
		keys[index] = qwen4_qsa_descending_key(value)
	}
	for index in 1 ..< len(keys) {
		testing.expectf(t, keys[index-1] <= keys[index], "key %d must not exceed the key of the smaller score", index)
	}
	testing.expect_value(t, keys[5], keys[6])
	testing.expect(t, keys[4] < keys[5])
	testing.expect(t, keys[6] < keys[7])
}

@(test)
qwen4_ops_allocate_nothing :: proc(t: ^testing.T) {
	width :: 2
	streams :: 2
	flat_width :: width*streams
	low_rank :: 2
	norm := []f32{1, 1, 1, 1}
	residual := []f32{0.5, -0.5, 1, 0.25}
	down_values := []f32{0.1, 0.2, 0.3, 0.4, -0.1, 0.1, 0.2, -0.2, 0.5, 0.25, -0.25, 0.5, 0.1, -0.2, 0.3, 0.1}
	up_values := []f32{0.1, 0.2, -0.2, 0.3, 0.4, 0.1, -0.3, 0.2}
	down_inject := qwen4_test_mat_weight(down_values, low_rank+streams, flat_width)
	defer delete(down_inject.data)
	up := qwen4_test_mat_weight(up_values, flat_width, low_rank)
	defer delete(up.data)
	mat_scratch: Scratch
	err := scratch_init(&mat_scratch, flat_width)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&mat_scratch)
	normed := make([]f32, flat_width)
	defer delete(normed)
	projection := make([]f32, low_rank+streams)
	defer delete(projection)
	gate := make([]f32, flat_width)
	defer delete(gate)
	mixed := make([]f32, width)
	defer delete(mixed)
	inject_logits := make([]f32, streams)
	defer delete(inject_logits)
	hc_weights := Qwen4_HC_Weights{norm = norm, down_inject = down_inject, up = up, width = width, streams = streams, low_rank = low_rank, eps = 1e-5}
	hc_work := Qwen4_HC_Scratch{normed = normed, projection = projection, gate = gate}

	conv_state := make([]f32, 3*2)
	defer delete(conv_state)
	conv_weight := []f32{0.1, 0.2, 0.3, 0.4, -0.2, -0.1, 0.25, 0.5}
	conv_input := []f32{1, 2}
	conv_out := make([]f32, 2)
	defer delete(conv_out)
	beta_alpha := []f32{0, 1}
	a_log := []f32{-1}
	ssm_a := make([]f32, 1)
	defer delete(ssm_a)
	qwen4_gdn_a_from_log(ssm_a, a_log)
	dt_bias := []f32{0.5}
	beta := make([]f32, 1)
	defer delete(beta)
	decay := make([]f32, 1)
	defer delete(decay)
	normed_gdn := []f32{1, 2, 3, 4}
	qwen4_gdn_l2_norm_heads(normed_gdn, 2, 2, 1e-6)
	state := make([]f32, 4)
	defer delete(state)
	q_gdn := []f32{1, 0}
	k := []f32{0, 1}
	v := []f32{1, 2}
	gdn_out := make([]f32, 2)
	defer delete(gdn_out)
	qwen4_gdn_compute_gates(beta, decay, beta_alpha, ssm_a, dt_bias)
	qwen4_gdn_recurrent_step(gdn_out, state, q_gdn, k, v, decay, beta, 1, 1, 2)

	rope := make([]f32, 256)
	defer delete(rope)
	for i in 0..<len(rope) {
		rope[i] = f32(i)*0.001
	}
	qwen4_rope_imrope(rope, {1, 1, 1, 0}, 1, 256, 64, {11, 11, 10, 0}, 1e7)
	q_attn := make([]f32, 4)
	defer delete(q_attn)
	gate_logits := make([]f32, 4)
	defer delete(gate_logits)
	packed_attn := [8]f32{1, 2, 3, 4, 5, 6, 7, 8}
	qwen4_full_attention_split_q_gate(q_attn, gate_logits, packed_attn[:], 2, 2)
	qwen4_full_attention_apply_gate(q_attn, gate_logits, 2, 2)

	qsa_query := make([]f32, 4)
	defer delete(qsa_query)
	qsa_scores := make([]f32, 2)
	defer delete(qsa_scores)
	qwen4_qsa_scores(qsa_scores, []f32{1, 0}, []f32{1, 0, 0, 1}, nil, 2, 1, 2)
	qsa_selected := make([]int, 1)
	defer delete(qsa_selected)
	qsa_work := make([]f32, 2)
	defer delete(qsa_work)
	qsa_visible := []bool{true, true}
	qwen4_qsa_select_pools(qsa_selected, qsa_scores, qsa_work, qsa_visible, 2, 4, 4)
	qsa_mask := make([]bool, 4)
	defer delete(qsa_mask)
	qwen4_qsa_build_mask(qsa_mask, qsa_selected, []int{0, 1, 2, 3}, nil, 4, 4)

	index_weight_values := [6]f32{1, 0, 0, 0, 1, 0}
	index_weight := qwen4_test_mat_weight(index_weight_values[:], 2, 3)
	defer delete(index_weight.data)
	index_input := [3]f32{1, 2, 3}
	index_norm := [2]f32{1, 1}
	index_position := [4]int{2, 2, 2, 0}
	index_sections := [4]int{1, 0, 0, 0}
	index_query := [2]f32{1, 0}
	index_keys := [4]f32{1, 0, 0, 1}
	index_raw_keys := [4]f32{1, 0, 0, 1}
	index_positions := [2]int{0, 1}
	index_projected := make([]f32, 2)
	defer delete(index_projected)
	index_key := make([]f32, 2)
	defer delete(index_key)
	index_pooled := make([]f32, 2)
	defer delete(index_pooled)

	ple_history := []i64{1, 2}
	ple_rows := make([]u32, 4)
	defer delete(ple_rows)
	qwen4_ple_hash_token(ple_rows, 3, ple_history, []u64{1, 3, 7}, []u32{0, 0, 0, 0}, []u32{31, 31, 31, 31}, 2, 248044, 248056)
	key := []f32{1, 0, 0, 1}
	query := []f32{0, 1, 1, 0}
	value := []f32{0.5, -0.5}
	ple_weight := []f32{1, 1, 1, 1}
	ple_norm := make([]f32, flat_width)
	defer delete(ple_norm)
	ple_gated := make([]f32, flat_width)
	defer delete(ple_gated)
	ple_gates := make([]f32, streams)
	defer delete(ple_gates)
	qwen4_ple_gate_values(ple_gated, ple_gates, key, query, value, ple_weight, ple_weight, ple_norm, ple_norm, streams, width, 1e-5)
	ple_state := make([]f32, 9*flat_width)
	defer delete(ple_state)
	ple_conv_weight := make([]f32, 4*flat_width)
	defer delete(ple_conv_weight)
	ple_norm_scratch := make([]f32, flat_width)
	defer delete(ple_norm_scratch)
	ple_conv_scratch := make([]f32, flat_width)
	defer delete(ple_conv_scratch)
	ple_hidden := []f32{0, 1, 2, 3}
	ple_out := make([]f32, flat_width)
	defer delete(ple_out)
	ple_blocks: [1]quant.Block_IQ4_NL
	ple_blocks[0].d = quant.f32_to_f16(1)
	for i in 0..<quant.QK4_NL/2 {
		ple_blocks[0].qs[i] = 0x88
	}
	ple_table_bytes := pack_bytes(ple_blocks[:])
	defer delete(ple_table_bytes)
	ple_row_indices := [1]u32{0}
	ple_embeddings := make([]f32, quant.QK4_NL)
	defer delete(ple_embeddings)

	logits := []f32{0, 1, 2, 3}
	selected_experts := make([]int, 2)
	defer delete(selected_experts)
	moe_weights := make([]f32, 2)
	defer delete(moe_weights)
	moe_probs := make([]f32, 4)
	defer delete(moe_probs)
	moe_experts := []f32{1, 2, 3, 4}
	moe_out := make([]f32, 2)
	defer delete(moe_out)
	shared_out := []f32{1, 1}
	shared_gate_weight := []f32{0.5, -0.5}
	moe_input := []f32{1, 2}

	qwen4_hc_mix(mixed, inject_logits, residual, hc_weights, hc_work, &mat_scratch)
	qwen4_gdn_conv_step(conv_out, conv_state, conv_weight, conv_input, 2, 4)
	qwen4_gdn_split_qkv_gate(q_gdn, gate_logits, v, gdn_out, packed_attn[:], 1, 1, 2)
	qwen4_gdn_norm_gate(gdn_out, v, gate_logits, []f32{1, 1}, 1, 2, 1e-5)
	qwen4_gdn_prepare_ssm_out(gdn_out, gdn_out, 1, 2)
	qwen4_full_attention_prepare_qk(q_attn, k, []f32{1, 1, 1, 1}, []f32{1, 1}, 1, 2, 1, 2, 2, 1e7, 1e-5)
	qwen4_ple_finish(ple_out, ple_hidden, ple_gated, ple_state, ple_conv_weight, ple_weight, ple_norm_scratch, ple_conv_scratch, streams, width, 4, 3, 1e-5)
	qwen4_moe_route(selected_experts, moe_weights, logits, moe_probs)
	qwen4_moe_accumulate(moe_out, moe_experts, moe_weights, 2, 2)
	qwen4_moe_add_shared(moe_out, shared_out, shared_gate_weight, moe_input)

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&track)

	qwen4_hc_mix(mixed, inject_logits, residual, hc_weights, hc_work, &mat_scratch)
	qwen4_hc_inject(residual, mixed, inject_logits, streams, width)
	qwen4_hc_collapse(mixed, residual, streams, width)
	qwen4_gdn_conv_step(conv_out, conv_state, conv_weight, conv_input, 2, 4)
	qwen4_gdn_a_from_log(ssm_a, a_log)
	qwen4_gdn_compute_gates(beta, decay, beta_alpha, ssm_a, dt_bias)
	qwen4_gdn_l2_norm_heads(normed_gdn, 2, 2, 1e-6)
	qwen4_gdn_recurrent_step(gdn_out, state, q_gdn, k, v, decay, beta, 1, 1, 2)
	qwen4_gdn_norm_gate(gdn_out, v, gate_logits, []f32{1, 1}, 1, 2, 1e-5)
	qwen4_rope_imrope(rope, {1, 1, 1, 0}, 1, 256, 64, {11, 11, 10, 0}, 1e7)
	qwen4_full_attention_split_q_gate(q_attn, gate_logits, packed_attn[:], 2, 2)
	qwen4_full_attention_apply_gate(q_attn, gate_logits, 2, 2)
	qwen4_full_attention_prepare_qk(q_attn, k, []f32{1, 1, 1, 1}, []f32{1, 1}, 1, 2, 1, 2, 2, 1e7, 1e-5)
	qwen4_qsa_scores(qsa_scores, index_query[:], index_keys[:], nil, 2, 1, 2)
	qwen4_qsa_project_query(index_projected, index_input[:], index_norm[:], index_weight, index_position, 1, 2, 2, index_sections, 1e7, 1e-5, &mat_scratch)
	qwen4_qsa_project_key(index_key, index_input[:], index_weight, &mat_scratch)
	qwen4_qsa_pool_keys(index_pooled, index_raw_keys[:], index_norm[:], index_positions[:], 1, 2, 2, 2, index_sections, 1e7, 1e-5)
	qwen4_qsa_select_pools(qsa_selected, qsa_scores, qsa_work, qsa_visible, 2, 4, 4)
	qwen4_qsa_build_mask(qsa_mask, qsa_selected, []int{0, 1, 2, 3}, nil, 4, 4)
	qwen4_ple_hash_token(ple_rows, 3, ple_history, []u64{1, 3, 7}, []u32{0, 0, 0, 0}, []u32{31, 31, 31, 31}, 2, 248044, 248056)
	qwen4_ple_gate_values(ple_gated, ple_gates, key, query, value, ple_weight, ple_weight, ple_norm, ple_norm, streams, width, 1e-5)
	qwen4_ple_finish(ple_out, ple_hidden, ple_gated, ple_state, ple_conv_weight, ple_weight, ple_norm_scratch, ple_conv_scratch, streams, width, 4, 3, 1e-5)
	qwen4_ple_embed_rows_iq4_nl(ple_embeddings, ple_table_bytes, ple_row_indices[:], 1, quant.QK4_NL)
	qwen4_moe_route(selected_experts, moe_weights, logits, moe_probs)
	qwen4_moe_accumulate(moe_out, moe_experts, moe_weights, 2, 2)
	qwen4_moe_add_shared(moe_out, shared_out, shared_gate_weight, moe_input)

	context.allocator = previous_allocator
	testing.expect_value(t, track.total_allocation_count, 0)
}
