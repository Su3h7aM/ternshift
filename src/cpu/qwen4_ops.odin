package cpu

import "core:math"
import "core:slice"
import "../tensor"
import "../tracy"

// Qwen4exp constants from the observed checkpoint configuration.
QWEN4_QSA_HEAD_DIM :: 128
QWEN4_QSA_KPOOL :: 4
QWEN4_QSA_TOP_K :: 2048
QWEN4_QSA_POOL_TOP_K :: 512
QWEN4_MOE_RENORM_FLOOR :: 6.103515625e-5

Qwen4_HC_Delta_Stage :: enum u8 {
	Down,
	Inject,
	Down_Inject,
	Up,
}

Qwen4_HC_Delta_Proc :: #type proc(ctx: rawptr, stage: Qwen4_HC_Delta_Stage, dst, src: []f32)

Qwen4_HC_Weights :: struct {
	norm:        []f32,
	down_inject: Mat_Weight,
	down:        Mat_Weight,
	inject:      Mat_Weight,
	up:          Mat_Weight,
	width:       int,
	streams:     int,
	low_rank:    int,
	eps:         f32,
	delta:       Qwen4_HC_Delta_Proc,
	delta_ctx:   rawptr,
}

Qwen4_HC_Scratch :: struct {
	normed:     []f32,
	projection: []f32,
	gate:       []f32,
}

// RMS-normalizes each contiguous residual stream independently. `weight` is
// stream-major, matching the checkpoint's [width, streams] gamma layout.
qwen4_rms_norm_streams :: proc(dst, src, weight: []f32, streams, width: int, eps: f32) {
	assert(streams >= 0 && width >= 0, "invalid stream normalization shape")
	assert(len(src) >= streams*width, "src is too short for stream normalization")
	assert(len(dst) >= streams*width, "dst is too short for stream normalization")
	assert(len(weight) >= streams*width, "weight is too short for stream normalization")
	for stream in 0..<streams {
		base := stream*width
		rms_norm(dst[base:base+width], src[base:base+width], weight[base:base+width], eps)
	}
}

// Computes the HC pre-mixer. `down_inject` is row-major [low_rank+streams,
// streams*width] for regular mixers, or [low_rank, streams*width] for the
// output head. The fallback accepts separate down and optional inject
// projections. Returned injection values already include the 1/streams scale.
qwen4_hc_mix :: proc(
	mixed, inject_logits, residual: []f32,
	weights: Qwen4_HC_Weights,
	work: Qwen4_HC_Scratch,
	mat_scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	width := weights.width
	streams := weights.streams
	low_rank := weights.low_rank
	flat_width := streams*width
	assert(width > 0 && streams > 1 && low_rank > 0, "invalid HC dimensions")
	assert(len(mixed) >= width, "mixed output is too short")
	assert(len(inject_logits) == 0 || len(inject_logits) >= streams, "injection output is too short")
	assert(len(residual) >= flat_width, "residual is too short")
	assert(len(work.normed) >= flat_width, "HC norm scratch is too short")
	assert(len(work.projection) >= low_rank+streams, "HC projection scratch is too short")
	assert(len(work.gate) >= flat_width, "HC gate scratch is too short")
	assert(mat_scratch != nil, "mat_scratch must not be nil")

	qwen4_rms_norm_streams(work.normed, residual, weights.norm, streams, width, weights.eps)
	if weights.down_inject.rows > 0 {
		rows := weights.down_inject.rows
		assert(rows == low_rank || rows == low_rank+streams, "merged HC projection must have low_rank or low_rank+streams rows")
		assert(weights.down_inject.cols == flat_width, "merged HC projection input width mismatch")
		mat_vec(work.projection[:rows], weights.down_inject, work.normed[:flat_width], mat_scratch, pool)
		if weights.delta != nil {
			weights.delta(weights.delta_ctx, .Down_Inject, work.projection[:rows], work.normed[:flat_width])
		}
		for i in 0..<rows {
			work.projection[i] /= f32(streams)
		}
		for i in 0..<low_rank {
			work.projection[i] = silu(work.projection[i])
		}
		if len(inject_logits) > 0 {
			assert(rows == low_rank+streams, "HC injection output requested without projection rows")
			for stream in 0..<streams {
				inject_logits[stream] = work.projection[low_rank+stream]
			}
		}
	} else {
		assert(weights.down.rows == low_rank && weights.down.cols == flat_width, "HC down projection shape mismatch")
		mat_vec(work.projection[:low_rank], weights.down, work.normed[:flat_width], mat_scratch, pool)
		if weights.delta != nil {
			weights.delta(weights.delta_ctx, .Down, work.projection[:low_rank], work.normed[:flat_width])
		}
		for i in 0..<low_rank {
			work.projection[i] /= f32(streams)
			work.projection[i] = silu(work.projection[i])
		}
		if weights.inject.rows > 0 {
			assert(len(inject_logits) >= streams, "HC inject projection requires injection outputs")
			assert(weights.inject.rows == streams && weights.inject.cols == flat_width, "HC inject projection shape mismatch")
			mat_vec(inject_logits[:streams], weights.inject, work.normed[:flat_width], mat_scratch, pool)
			if weights.delta != nil {
				weights.delta(weights.delta_ctx, .Inject, inject_logits[:streams], work.normed[:flat_width])
			}
			for stream in 0..<streams {
				inject_logits[stream] /= f32(streams)
			}
		} else {
			assert(len(inject_logits) == 0, "HC injection outputs requested without an injection projection")
		}
	}

	assert(weights.up.rows == flat_width && weights.up.cols == low_rank, "HC up projection shape mismatch")
	mat_vec(work.gate[:flat_width], weights.up, work.projection[:low_rank], mat_scratch, pool)
	if weights.delta != nil {
		weights.delta(weights.delta_ctx, .Up, work.gate[:flat_width], work.projection[:low_rank])
	}
	for channel in 0..<width {
		acc := f32(0)
		for stream in 0..<streams {
			index := stream*width + channel
			acc += work.normed[index]*sigmoid(work.gate[index])
		}
		mixed[channel] = acc/f32(streams)
	}
}

// Adds one mixer output to each residual stream with its centered HC scatter
// weight, `2*sigmoid(inject_logits)`.
qwen4_hc_inject :: proc(residual, mixer_output, inject_logits: []f32, streams, width: int) {
	assert(streams > 0 && width >= 0, "invalid HC dimensions")
	assert(len(residual) >= streams*width, "residual is too short")
	assert(len(mixer_output) >= width, "mixer output is too short")
	assert(len(inject_logits) >= streams, "injection logits are too short")
	for stream in 0..<streams {
		weight := 2.0*sigmoid(inject_logits[stream])
		base := stream*width
		for channel in 0..<width {
			residual[base+channel] += mixer_output[channel]*weight
		}
	}
}

// Collapses HC streams by their arithmetic mean, used for layer inputs and the
// final head's stream reduction.
qwen4_hc_collapse :: proc(dst, residual: []f32, streams, width: int) {
	assert(streams > 0 && width >= 0, "invalid HC dimensions")
	assert(len(dst) >= width, "collapse output is too short")
	assert(len(residual) >= streams*width, "residual is too short")
	for channel in 0..<width {
		acc := f32(0)
		for stream in 0..<streams {
			acc += residual[stream*width+channel]
		}
		dst[channel] = acc/f32(streams)
	}
}

// Splits the recurrent merged projection into Q, K, V, and the output gate.
// The checkpoint order is Q | K | V | Z; Q/K use key heads and V/Z use value
// heads, each with `head_dim` channels.
qwen4_gdn_split_qkv_gate :: proc(
	q, k, v, z, projected: []f32,
	n_qk_heads, n_v_heads, head_dim: int,
) {
	assert(n_qk_heads > 0 && n_v_heads > 0 && head_dim > 0, "invalid GDN projection dimensions")
	qk_size := n_qk_heads*head_dim
	v_size := n_v_heads*head_dim
	assert(len(projected) >= 2*qk_size+2*v_size, "merged GDN projection is too short")
	assert(len(q) >= qk_size && len(k) >= qk_size, "GDN Q/K output is too short")
	assert(len(v) >= v_size && len(z) >= v_size, "GDN V/Z output is too short")
	copy(q, projected[:qk_size])
	copy(k, projected[qk_size:2*qk_size])
	copy(v, projected[2*qk_size:2*qk_size+v_size])
	copy(z, projected[2*qk_size+v_size:2*qk_size+2*v_size])
}

// Runs the causal depthwise GDN convolution, applies SiLU, and advances the
// [kernel_size-1, channels] history. `weight` is channel-major, as in GGML
// [kernel_size, channels].
qwen4_gdn_conv_step :: proc(
	out, state, weight, input: []f32,
	channels, kernel_size: int,
) {
	assert(channels >= 0 && kernel_size > 0, "invalid GDN convolution dimensions")
	history := kernel_size-1
	assert(len(state) >= history*channels, "GDN convolution state is too short")
	assert(len(weight) >= kernel_size*channels, "GDN convolution weights are too short")
	assert(len(input) >= channels && len(out) >= channels, "GDN convolution input/output is too short")
	for channel in 0..<channels {
		acc := f32(0)
		for tap in 0..<history {
			acc += state[tap*channels+channel]*weight[channel*kernel_size+tap]
		}
		acc += input[channel]*weight[channel*kernel_size+history]
		out[channel] = silu(acc)
	}
	if history > 1 {
		for tap in 0..<history-1 {
			copy(state[tap*channels:(tap+1)*channels], state[(tap+1)*channels:(tap+2)*channels])
		}
	}
	if history > 0 {
		copy(state[(history-1)*channels:history*channels], input[:channels])
	}
}

@(private)
qwen4_softplus :: proc "contextless" (x: f32) -> f32 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return math.exp_f32(x)
	}
	return math.ln_f32(1.0 + math.exp_f32(x))
}

// Converts the trainable log parameter to the checkpoint's stored
// `ssm_a = -exp(A_log)` values.
qwen4_gdn_a_from_log :: proc(ssm_a, a_log: []f32) {
	assert(len(ssm_a) >= len(a_log), "ssm_a output is too short")
	for value, i in a_log {
		ssm_a[i] = -math.exp_f32(value)
	}
}

// Converts the concatenated beta|alpha projection to sigmoid beta and the
// GDN log-decay input. `ssm_a` already contains `-exp(A_log)`, as stored by the
// checkpoint loader; softplus(alpha+dt_bias) supplies the per-token scale.
qwen4_gdn_compute_gates :: proc(beta, decay, beta_alpha, ssm_a, dt_bias: []f32) {
	n_heads := len(ssm_a)
	assert(len(beta_alpha) >= 2*n_heads, "beta_alpha must contain beta then alpha")
	assert(len(beta) >= n_heads && len(decay) >= n_heads, "GDN gate output is too short")
	assert(len(dt_bias) >= n_heads, "dt bias is too short")
	for head in 0..<n_heads {
		beta[head] = sigmoid(beta_alpha[head])
		dt := qwen4_softplus(beta_alpha[n_heads+head] + dt_bias[head])
		decay[head] = ssm_a[head]*dt
	}
}

// L2-normalizes each contiguous head in place using x/sqrt(sum(x^2)+eps).
qwen4_gdn_l2_norm_heads :: proc(x: []f32, n_heads, head_dim: int, eps: f32) {
	assert(n_heads >= 0 && head_dim > 0, "invalid head normalization dimensions")
	assert(len(x) >= n_heads*head_dim, "GDN tensor is too short")
	for head in 0..<n_heads {
		base := head*head_dim
		max_abs := f32(0)
		for d in 0..<head_dim {
			max_abs = max(max_abs, math.abs(x[base+d]))
		}
		if max_abs == 0 {
			continue
		}
		inv_norm := f32(0)
		if max_abs <= 1e10 {
			sum := f32(0)
			for d in 0..<head_dim {
				sum += x[base+d]*x[base+d]
			}
			inv_norm = 1.0/math.sqrt_f32(sum+eps)
		} else {
			scaled_sum := f32(0)
			for d in 0..<head_dim {
				scaled := x[base+d]/max_abs
				scaled_sum += scaled*scaled
			}
			eps_scaled := (eps/max_abs)/max_abs
			inv_norm = (1.0/max_abs)/math.sqrt_f32(scaled_sum+eps_scaled)
		}
		for d in 0..<head_dim {
			x[base+d] *= inv_norm
		}
	}
}

Qwen4_GDN_Head_Layout :: enum {
	Grouped,
	Interleaved,
}

// Applies one recurrent GDN token to row-major [value_head, key_dim,
// value_dim] state. Decay is the exponent input g.
qwen4_gdn_recurrent_step :: proc(
	out, state, q, k, v, decay, beta: []f32,
	n_qk_heads, n_v_heads, state_dim: int,
	pool: ^tensor.Thread_Pool = nil,
	layout := Qwen4_GDN_Head_Layout.Grouped,
) {
	qwen4_gdn_recurrent_batch(out, state, q, k, v, decay, beta, n_qk_heads, n_v_heads, state_dim, 1, pool, layout)
}

qwen4_gdn_recurrent_batch :: proc(
	out, state, q, k, v, decay, beta: []f32,
	n_qk_heads, n_v_heads, state_dim, n_tokens: int,
	pool: ^tensor.Thread_Pool = nil,
	layout := Qwen4_GDN_Head_Layout.Grouped,
) {
	tracy.zone("cpu.gdn_recurrent")
	ensure(n_tokens >= 0, "invalid GDN token count")
	if n_tokens == 0 {
		return
	}
	ensure(n_qk_heads > 0 && n_v_heads >= n_qk_heads, "invalid GDN head layout")
	ensure(layout == .Interleaved || n_v_heads%n_qk_heads == 0, "invalid GDN head grouping")
	ensure(state_dim > 0, "GDN state dimension must be positive")
	ensure(min(len(q), len(k)) >= n_tokens*n_qk_heads*state_dim, "GDN Q/K data is too short")
	ensure(min(len(v), len(out)) >= n_tokens*n_v_heads*state_dim, "GDN V/output data is too short")
	ensure(len(state) >= n_v_heads*state_dim*state_dim, "GDN recurrent state is too short")
	ensure(min(len(decay), len(beta)) >= n_tokens*n_v_heads, "GDN gates are too short")
	job := Qwen4_GDN_Job {
		out = out, state = state, q = q, k = k, v = v, decay = decay, beta = beta,
		dim = state_dim, n_qk_heads = n_qk_heads, group_size = n_v_heads/n_qk_heads,
		n_tokens = n_tokens, n_v_heads = n_v_heads,
		layout = layout, scale = 1.0/math.sqrt_f32(f32(state_dim)),
	}
	tensor.parallel_for(pool, n_v_heads, rawptr(&job), qwen4_gdn_heads_body)
}

@(private)
Qwen4_GDN_Job :: struct {
	out, state, q, k, v, decay, beta: []f32,
	dim, n_qk_heads, group_size: int,
	n_tokens, n_v_heads: int,
	layout: Qwen4_GDN_Head_Layout,
	scale: f32,
}

@(private)
qwen4_gdn_heads_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_GDN_Job)(user_data)
	dim := job.dim
	for head in start..<end {
		qk_head := job.layout == .Interleaved ? head%job.n_qk_heads : head/job.group_size
		state := job.state[head*dim*dim:][:dim*dim]
		qwen4_gdn_head_tokens(job, state, qk_head, head)
	}
}

@(private)
qwen4_gdn_head_tokens :: #force_inline proc(job: ^Qwen4_GDN_Job, state: []f32, qk_head, head: int) {
	dim := job.dim
	for token in 0..<job.n_tokens {
		qk_offset := (token*job.n_qk_heads + qk_head)*dim
		gate := token*job.n_v_heads + head
		query := job.q[qk_offset:][:dim]
		key := job.k[qk_offset:][:dim]
		value := job.v[gate*dim:][:dim]
		out := job.out[gate*dim:][:dim]
		decay_scale := math.exp_f32(job.decay[gate])
		beta := job.beta[gate]

		slice.zero(out)
		for row_index in 0..<dim {
			row := state[row_index*dim:][:dim]
			key_scalar := key[row_index]
			for col in 0..<dim {
				decayed := row[col]*decay_scale
				row[col] = decayed
				out[col] += decayed*key_scalar
			}
		}
		for col in 0..<dim {
			out[col] = (value[col]-out[col])*beta
		}
		for row_index in 0..<dim {
			row := state[row_index*dim:][:dim]
			key_scalar := key[row_index]
			for col in 0..<dim {
				row[col] += key_scalar*out[col]
			}
		}
		slice.zero(out)
		for row_index in 0..<dim {
			row := state[row_index*dim:][:dim]
			query_scalar := query[row_index]
			for col in 0..<dim {
				out[col] += row[col]*query_scalar
			}
		}
		for &element in out {
			element *= job.scale
		}
	}
}

// RMS-normalizes each value head and applies the model's sigmoid Z gate.
qwen4_gdn_norm_gate :: proc(out, x, z, norm_weight: []f32, n_heads, head_dim: int, eps: f32) {
	assert(len(z) >= n_heads*head_dim, "GDN Z gate is too short")
	copy(out[:n_heads*head_dim], x[:n_heads*head_dim])
	rms_norm_heads(out, norm_weight, n_heads, head_dim, eps)
	for i in 0..<n_heads*head_dim {
		out[i] *= sigmoid(z[i])
	}
}

// Copies head-major recurrent outputs into the contiguous [value_heads*state]
// matrix input expected by ssm_out.
qwen4_gdn_prepare_ssm_out :: proc(dst, recurrent_output: []f32, n_v_heads, state_dim: int) {
	n := n_v_heads*state_dim
	assert(n_v_heads >= 0 && state_dim >= 0, "invalid SSM output dimensions")
	assert(len(dst) >= n && len(recurrent_output) >= n, "SSM output buffer is too short")
	copy(dst[:n], recurrent_output[:n])
}

// qwen4_imrope_axis returns the position axis (0 time, 1 height, 2 width,
// 3 extra) that rotates `pair` under ggml's IMROPE: the pair's sector is
// `pair % sum(sections)`, and a sector goes to height when `s%3 == 1 &&
// s < 3*sections[1]`, width when `s%3 == 2 && s < 3*sections[2]`, time when
// `s%3 == 0 && s < 3*sections[0]`, and to the extra axis otherwise.
qwen4_imrope_axis :: proc(pair: int, sections: [4]int) -> int {
	total := sections[0]+sections[1]+sections[2]+sections[3]
	sector := total > 0 ? pair%total : pair
	switch {
	case sector%3 == 1 && sector < 3*sections[1]:
		return 1
	case sector%3 == 2 && sector < 3*sections[2]:
		return 2
	case sector%3 == 0 && sector < 3*sections[0]:
		return 0
	}
	return 3
}

// qwen4_imrope_is_neox reports whether every rotated pair reads the same
// position as the time axis, so IMROPE reduces exactly to NEOX at positions[0].
// Text tokens carry the same position on all four axes, as in ggml.
qwen4_imrope_is_neox :: proc(positions: [4]int, n_rot: int, sections: [4]int) -> bool {
	if positions[0] == positions[1] && positions[0] == positions[2] && positions[0] == positions[3] {
		return true
	}
	for pair in 0..<n_rot/2 {
		if positions[qwen4_imrope_axis(pair, sections)] != positions[0] {
			return false
		}
	}
	return true
}

// Applies partial IMRoPE (ggml `GGML_ROPE_TYPE_IMROPE`) with the model's
// sections. Positions are time/height/width/extra; text positions are equal
// on every axis and therefore reduce exactly to NEOX over the rotated channels.
qwen4_rope_imrope :: proc(
	x: []f32,
	positions: [4]int,
	n_heads, head_dim, n_rot: int,
	sections: [4]int,
	freq_base: f32,
) {
	assert(n_heads >= 0 && n_rot >= 0 && n_rot <= head_dim && n_rot%2 == 0, "invalid IMRoPE dimensions")
	assert(len(x) >= n_heads*head_dim, "IMRoPE tensor is too short")
	section_total := sections[0]+sections[1]+sections[2]+sections[3]
	assert(section_total > 0 && section_total <= n_rot/2, "invalid IMRoPE section sizes")
	if qwen4_imrope_is_neox(positions, n_rot, sections) {
		rope_neox_heads(x, positions[0], n_heads, head_dim, n_rot, freq_base)
		return
	}
	half := n_rot/2
	for pair in 0..<half {
		axis := qwen4_imrope_axis(pair, sections)
		theta := f32(positions[axis])*math.pow_f32(freq_base, -2.0*f32(pair)/f32(n_rot))
		cos_theta := math.cos_f32(theta)
		sin_theta := math.sin_f32(theta)
		for head in 0..<n_heads {
			base := head*head_dim
			x0 := x[base+pair]
			x1 := x[base+half+pair]
			x[base+pair] = x0*cos_theta-x1*sin_theta
			x[base+half+pair] = x0*sin_theta+x1*cos_theta
		}
	}
}

// Splits Q and gate from the interleaved [head][Q:head_dim][gate:head_dim]
// full-attention projection.
qwen4_full_attention_split_q_gate :: proc(q, gate, packed: []f32, n_heads, head_dim: int) {
	assert(n_heads >= 0 && head_dim > 0, "invalid attention dimensions")
	row := 2*head_dim
	assert(len(packed) >= n_heads*row, "packed attention projection is too short")
	assert(len(q) >= n_heads*head_dim && len(gate) >= n_heads*head_dim, "Q/gate output is too short")
	for head in 0..<n_heads {
		copy(q[head*head_dim:(head+1)*head_dim], packed[head*row:head*row+head_dim])
		copy(gate[head*head_dim:(head+1)*head_dim], packed[head*row+head_dim:(head+1)*row])
	}
}

// Applies Q/K per-head RMSNorm and partial rotary position encoding.
qwen4_full_attention_prepare_qk :: proc(
	q, k, q_weight, k_weight: []f32,
	position, n_heads, n_kv_heads, head_dim, n_rot: int,
	freq_base, eps: f32,
	coords: [4]int = {}, sections: [4]int = {},
) {
	rms_norm_heads(q, q_weight, n_heads, head_dim, eps)
	rms_norm_heads(k, k_weight, n_kv_heads, head_dim, eps)
	if !qwen4_imrope_is_neox(coords, n_rot, sections) {
		qwen4_rope_imrope(q, coords, n_heads, head_dim, n_rot, sections, freq_base)
		qwen4_rope_imrope(k, coords, n_kv_heads, head_dim, n_rot, sections, freq_base)
		return
	}
	rope_neox_heads(q, position, n_heads, head_dim, n_rot, freq_base)
	rope_neox_heads(k, position, n_kv_heads, head_dim, n_rot, freq_base)
}

// Multiplies full-attention outputs by sigmoid of the per-channel Q gate.
qwen4_full_attention_apply_gate :: proc(out, gate_logits: []f32, n_heads, head_dim: int) {
	assert(len(out) >= n_heads*head_dim && len(gate_logits) >= n_heads*head_dim, "attention gate buffers are too short")
	for i in 0..<n_heads*head_dim {
		out[i] *= sigmoid(gate_logits[i])
	}
}

// Projects and normalizes one QSA query, then applies partial IMRoPE. The
// matrix is row-major [n_heads*head_dim, model_width].
qwen4_qsa_project_query :: proc(
	dst, input, norm_weight: []f32,
	weight: Mat_Weight,
	position: [4]int,
	n_heads, head_dim, n_rot: int,
	sections: [4]int,
	freq_base, eps: f32,
	mat_scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	assert(weight.rows == n_heads*head_dim, "QSA query projection row count mismatch")
	mat_vec(dst, weight, input, mat_scratch, pool)
	rms_norm_heads(dst, norm_weight, n_heads, head_dim, eps)
	qwen4_rope_imrope(dst, position, n_heads, head_dim, n_rot, sections, freq_base)
}

// Projects one raw QSA key. Pooling, RMSNorm, and RoPE are applied later to the
// mean of each complete key pool.
qwen4_qsa_project_key :: proc(dst, input: []f32, weight: Mat_Weight, mat_scratch: ^Scratch, pool: ^tensor.Thread_Pool = nil) {
	mat_vec(dst, weight, input, mat_scratch, pool)
}

// Averages complete consecutive QSA key pools, then normalizes and rotates
// each pooled key at the first token position in that pool.
qwen4_qsa_pool_keys :: proc(
	pooled, raw_keys, norm_weight: []f32,
	positions: []int,
	n_pool, kpool, head_dim, n_rot: int,
	sections: [4]int,
	freq_base, eps: f32,
	pool_coords: [][4]int = nil,
) {
	assert(n_pool >= 0 && kpool > 0 && head_dim > 0, "invalid QSA pool dimensions")
	assert(len(raw_keys) >= n_pool*kpool*head_dim, "raw QSA keys are too short")
	assert(len(pooled) >= n_pool*head_dim, "pooled QSA keys are too short")
	assert(len(norm_weight) >= head_dim && len(positions) >= n_pool*kpool, "QSA pool metadata is too short")
	for pool in 0..<n_pool {
		base := pool*kpool*head_dim
		out_base := pool*head_dim
		for d in 0..<head_dim {
			acc := f32(0)
			for member in 0..<kpool {
				acc += raw_keys[base+member*head_dim+d]
			}
			pooled[out_base+d] = acc/f32(kpool)
		}
		rms_norm(pooled[out_base:out_base+head_dim], pooled[out_base:out_base+head_dim], norm_weight[:head_dim], eps)
		first := positions[pool*kpool]
		coords := [4]int{first, first, first, first}
		if len(pool_coords) > 0 {
			coords = pool_coords[pool]
		}
		qwen4_rope_imrope(
			pooled[out_base:out_base+head_dim],
			coords,
			1,
			head_dim,
			n_rot,
			sections,
			freq_base,
		)
	}
}

// Computes QSA pool scores: sum over heads of relu(dot(q_h,k)/sqrt(head_dim)).
// A false `visible` entry represents an indexer cache cell outside this token's
// sequence and receives -infinity before top-k selection.
qwen4_qsa_scores :: proc(
	scores: []f32,
	query, pooled_keys: []f32,
	visible: []bool,
	n_pool, n_heads, head_dim: int,
) {
	assert(n_pool >= 0 && n_heads > 0 && head_dim > 0, "invalid QSA score dimensions")
	assert(len(query) >= n_heads*head_dim, "QSA query is too short")
	assert(len(pooled_keys) >= n_pool*head_dim && len(scores) >= n_pool, "QSA key or score buffer is too short")
	assert(visible == nil || len(visible) >= n_pool, "QSA visibility mask is too short")
	scale := 1.0/math.sqrt_f32(f32(head_dim))
	for pool in 0..<n_pool {
		if visible != nil && !visible[pool] {
			scores[pool] = -math.INF_F32
			continue
		}
		score := f32(0)
		for head in 0..<n_heads {
			dot := f32(0)
			q_base := head*head_dim
			k_base := pool*head_dim
			for d in 0..<head_dim {
				dot += query[q_base+d]*pooled_keys[k_base+d]
			}
			score += max(dot*scale, 0.0)
		}
		scores[pool] = score
	}
}

// Pools up to this count use the direct scan, whose working set stays in L1.
QWEN4_QSA_SCAN_MAX_POOLS :: 64

// Pools up to this count keep radix scratch on the stack; larger pools
// allocate it once per call.
QWEN4_QSA_STACK_MAX_POOLS :: 4096

// A visible pool queued for the radix sort. `key` ascends with descending score
// (see qwen4_qsa_descending_key), and `pool` is the index to report.
@(private)
Qwen4_QSA_Candidate :: struct {
	key:  u32,
	pool: u32,
}

// Selects the highest-scoring visible QSA pools, in descending score order.
// `top_k` is a token budget, so its pool count is floor(top_k/kpool). Equal
// scores keep the lowest pool index, and -Inf or NaN scores are never selected.
// `visible` receives a copy of `scores`, with each selected pool set to -Inf.
qwen4_qsa_select_pools :: proc(
	selected: []int,
	scores, visible: []f32,
	visible_mask: []bool,
	n_pool, top_k, kpool: int,
) -> int {
	assert(n_pool >= 0 && top_k >= 0 && kpool > 0, "invalid QSA top-k dimensions")
	assert(len(scores) >= n_pool && len(visible) >= n_pool, "QSA score scratch is too short")
	assert(visible_mask == nil || len(visible_mask) >= n_pool, "QSA visibility mask is too short")
	count := min(len(selected), min(n_pool, top_k/kpool))
	copy(visible[:n_pool], scores[:n_pool])
	if count == 0 {
		return 0
	}
	if n_pool <= QWEN4_QSA_SCAN_MAX_POOLS {
		return qwen4_qsa_select_scan(selected[:count], visible[:n_pool], visible_mask)
	}
	if n_pool <= QWEN4_QSA_STACK_MAX_POOLS {
		stack_scratch: [2*QWEN4_QSA_STACK_MAX_POOLS]Qwen4_QSA_Candidate = ---
		return qwen4_qsa_select_radix(selected[:count], visible[:n_pool], visible_mask, stack_scratch[:2*n_pool])
	}
	heap_scratch, alloc_err := make([]Qwen4_QSA_Candidate, 2*n_pool, context.allocator)
	if alloc_err != nil {
		return qwen4_qsa_select_scan(selected[:count], visible[:n_pool], visible_mask)
	}
	defer delete(heap_scratch, context.allocator)
	return qwen4_qsa_select_radix(selected[:count], visible[:n_pool], visible_mask, heap_scratch)
}

// Direct selection: each round takes the first strictly largest visible score,
// so ties resolve to the lowest index. Stops early when no finite score remains.
@(private)
qwen4_qsa_select_scan :: proc(selected: []int, visible: []f32, visible_mask: []bool) -> int {
	for i in 0 ..< len(selected) {
		best_index := -1
		best_score := -math.INF_F32
		for pool in 0 ..< len(visible) {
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
	return len(selected)
}

// Stable LSD radix sort of the eligible visible scores. Candidates enter in
// ascending pool order and each 8-bit pass is stable, so equal scores keep their
// index order. `scratch` holds two buffers of n_pool candidates each.
@(private)
qwen4_qsa_select_radix :: proc(
	selected: []int,
	visible: []f32,
	visible_mask: []bool,
	scratch: []Qwen4_QSA_Candidate,
) -> int {
	n_pool := len(visible)
	assert(len(scratch) >= 2*n_pool, "QSA radix scratch is too short")
	assert(u64(n_pool) <= u64(max(u32)), "QSA pool count exceeds u32 indices")
	source := scratch[:n_pool]
	target := scratch[n_pool:2*n_pool]
	n := 0
	for pool in 0 ..< n_pool {
		if visible_mask != nil && !visible_mask[pool] {
			continue
		}
		score := visible[pool]
		if math.is_nan(score) || score == -math.INF_F32 {
			continue
		}
		source[n] = Qwen4_QSA_Candidate{key = qwen4_qsa_descending_key(score), pool = u32(pool)}
		n += 1
	}
	source = source[:n]
	target = target[:n]
	for pass in 0 ..< 4 {
		shift := u32(8*pass)
		offsets: [256]int
		for candidate in source {
			offsets[(candidate.key>>shift)&0xff] += 1
		}
		total := 0
		for &offset in offsets {
			offset, total = total, total+offset
		}
		for candidate in source {
			digit := (candidate.key>>shift)&0xff
			target[offsets[digit]] = candidate
			offsets[digit] += 1
		}
		source, target = target, source
	}
	found := min(len(selected), n)
	for i in 0 ..< found {
		pool := int(source[i].pool)
		selected[i] = pool
		visible[pool] = -math.INF_F32
	}
	return found
}

// Maps a non-NaN score to a u32 whose ascending order is descending score order.
// Negative values keep their bits, which already ascend by magnitude, while
// non-negative values are flipped so that they sort above the negatives. -0.0
// shares +0.0's key, because the scan's `>` treats the two as equal.
@(private)
qwen4_qsa_descending_key :: proc "contextless" (score: f32) -> u32 {
	bits := transmute(u32)score
	if bits&0x7fff_ffff == 0 {
		bits = 0
	}
	if bits&0x8000_0000 != 0 {
		return bits
	}
	return ~bits & 0x7fff_ffff
}

// Builds the sparse KV mask from selected pool members and the live tail. Cell
// index `n_kv` is the C++ sentinel for a missing pool/tail member.
qwen4_qsa_build_mask :: proc(
	mask: []bool,
	selected_pools, pool_members, tail: []int,
	n_kv, kpool: int,
) {
	assert(n_kv >= 0 && kpool > 0, "invalid QSA mask dimensions")
	assert(len(mask) >= n_kv, "QSA mask is too short")
	assert(len(pool_members) >= len(selected_pools)*kpool, "QSA pool member list is too short")
	for i in 0..<n_kv {
		mask[i] = false
	}
	for selected_pool in selected_pools {
		assert(selected_pool >= 0, "selected QSA pool index must be non-negative")
		base := selected_pool*kpool
		assert(base+kpool <= len(pool_members), "selected QSA pool is outside the member list")
		for member in 0..<kpool {
			cell := pool_members[base+member]
			if cell >= 0 && cell < n_kv {
				mask[cell] = true
			}
		}
	}
	for cell in tail {
		if cell >= 0 && cell < n_kv {
			mask[cell] = true
		}
	}
}

// Rolling n-gram row indices for the PLE table. History is oldest first and
// uses negative values for missing tokens. EOS and image tokens truncate
// predecessor history; the current token still participates in its own hash.
qwen4_ple_hash_token :: proc(
	rows: []u32,
	current: i64,
	history: []i64,
	layer_multipliers: []u64,
	head_offsets, head_vocab_sizes: []u32,
	heads_per_ngram: int,
	eos_token_id, image_token_id: i64,
) {
	n_heads := 2*heads_per_ngram
	assert(heads_per_ngram > 0 && current >= 0, "invalid PLE token or head count")
	assert(len(rows) >= n_heads && len(history) >= 2, "PLE output or history is too short")
	assert(len(layer_multipliers) >= 3, "PLE needs three layer multipliers")
	assert(len(head_offsets) >= n_heads && len(head_vocab_sizes) >= n_heads, "PLE head metadata is too short")
	ctx: [3]u64
	ctx[0] = u64(current)
	cut := false
	for back in 1..=2 {
		token := history[2-back]
		if cut || token < 0 || token == eos_token_id || token == image_token_id {
			cut = true
			ctx[back] = u64(max(eos_token_id, 0))
		} else {
			ctx[back] = u64(token)
		}
	}
	for order in 2..=3 {
		mixed := ctx[0]*layer_multipliers[0]
		for j in 1..<order {
			mixed ~= ctx[j]*layer_multipliers[j]
		}
		head_base := (order-2)*heads_per_ngram
		for head_offset in 0..<heads_per_ngram {
			head := head_base+head_offset
			vocab := head_vocab_sizes[head]
			assert(vocab > 0, "PLE head vocabulary must be positive")
			rows[head] = u32(mixed%u64(vocab)) + head_offsets[head]
		}
	}
}

// Gathers IQ4_NL PLE rows into head-major [head, embedding_dim] scratch.
// The row dequantizer borrows the GGUF payload and allocates nothing.
// Dequantizes `len(row_indices)` PLE rows from `table_bytes` encoded as `dtype`
// into `dst` (row-major `[len(row_indices), embedding_dim]`).
qwen4_ple_embed_rows :: proc(
	dst: []f32,
	table_bytes: []u8,
	dtype: tensor.DType,
	row_indices: []u32,
	table_rows, embedding_dim: int,
) {
	assert(table_rows >= 0 && embedding_dim > 0, "invalid PLE table dimensions")
	assert(embedding_dim%tensor.dtype_block_elements(dtype) == 0, "PLE row width must be block aligned")
	assert(len(dst) >= len(row_indices)*embedding_dim, "PLE embedding destination is too short")
	for head in 0..<len(row_indices) {
		row := row_indices[head]
		assert(row < u32(table_rows), "PLE row index is outside the embedding table")
		embed_row(table_bytes, dtype, int(row), embedding_dim, dst[head*embedding_dim:(head+1)*embedding_dim])
	}
}

qwen4_ple_embed_rows_iq4_nl :: proc(
	dst: []f32,
	table_bytes: []u8,
	row_indices: []u32,
	table_rows, embedding_dim: int,
) {
	qwen4_ple_embed_rows(dst, table_bytes, .IQ4_NL, row_indices, table_rows, embedding_dim)
}

// Computes signed-sqrt PLE similarities, applies sigmoid, and broadcasts each
// stream's gate over the shared value vector.
qwen4_ple_gate_values :: proc(
	gated, gates, key, query, value: []f32,
	key_weight, query_weight: []f32,
	key_norm, query_norm: []f32,
	streams, width: int,
	eps: f32,
) {
	flat_width := streams*width
	assert(streams > 0 && width > 0, "invalid PLE dimensions")
	assert(len(gated) >= flat_width && len(gates) >= streams, "PLE output is too short")
	assert(len(key) >= flat_width && len(query) >= flat_width && len(value) >= width, "PLE input is too short")
	assert(len(key_norm) >= flat_width && len(query_norm) >= flat_width, "PLE norm scratch is too short")
	qwen4_rms_norm_streams(key_norm, key, key_weight, streams, width, eps)
	qwen4_rms_norm_streams(query_norm, query, query_weight, streams, width, eps)
	for stream in 0..<streams {
		base := stream*width
		similarity := f32(0)
		for d in 0..<width {
			similarity += key_norm[base+d]*query_norm[base+d]
		}
		similarity /= math.sqrt_f32(f32(width))
		signed_root := f32(0)
		if similarity != 0 {
			signed_root = math.sqrt_f32(max(math.abs(similarity), 1e-6))
			if similarity < 0 {
				signed_root = -signed_root
			}
		}
		gate := sigmoid(signed_root)
		gates[stream] = gate
		for d in 0..<width {
			gated[base+d] = value[d]*gate
		}
	}
}

// Runs the PLE causal depthwise convolution with dilation and advances its
// [history, channels] state. The current normalized row is the final tap.
qwen4_ple_conv_step :: proc(
	out, state, weight, input: []f32,
	channels, kernel_size, dilation: int,
) {
	assert(channels >= 0 && kernel_size > 0 && dilation > 0, "invalid PLE convolution dimensions")
	history := (kernel_size-1)*dilation
	assert(len(state) >= history*channels, "PLE convolution state is too short")
	assert(len(weight) >= kernel_size*channels, "PLE convolution weights are too short")
	assert(len(input) >= channels && len(out) >= channels, "PLE convolution input/output is too short")
	for channel in 0..<channels {
		acc := input[channel]*weight[channel*kernel_size+kernel_size-1]
		for tap in 0..<kernel_size-1 {
			state_tap := tap*dilation
			acc += state[state_tap*channels+channel]*weight[channel*kernel_size+tap]
		}
		out[channel] = silu(acc)
	}
	if history > 1 {
		for tap in 0..<history-1 {
			copy(state[tap*channels:(tap+1)*channels], state[(tap+1)*channels:(tap+2)*channels])
		}
	}
	if history > 0 {
		copy(state[(history-1)*channels:history*channels], input[:channels])
	}
}

// Applies the PLE convolution norm, dilated convolution, and three-way
// residual: hidden + gated value + SiLU(convolution).
qwen4_ple_finish :: proc(
	out, hidden, gated, conv_state, conv_weight, norm_weight, norm_scratch, conv_scratch: []f32,
	streams, width, kernel_size, dilation: int,
	eps: f32,
) {
	flat_width := streams*width
	assert(len(hidden) >= flat_width && len(gated) >= flat_width && len(out) >= flat_width, "PLE residual buffer is too short")
	assert(len(norm_scratch) >= flat_width && len(conv_scratch) >= flat_width, "PLE scratch is too short")
	qwen4_rms_norm_streams(norm_scratch, gated, norm_weight, streams, width, eps)
	qwen4_ple_conv_step(conv_scratch, conv_state, conv_weight, norm_scratch, flat_width, kernel_size, dilation)
	for i in 0..<flat_width {
		out[i] = hidden[i]+gated[i]+conv_scratch[i]
	}
}

// Softmaxes all router logits before selecting experts, then renormalizes the
// selected probabilities with the model's minimum denominator.
qwen4_moe_route :: proc(
	selected: []int,
	selected_weights, logits, probability_scratch: []f32,
) -> int {
	tracy.zone("cpu.moe_route")
	n_experts := len(logits)
	top_k := min(len(selected), len(selected_weights))
	assert(n_experts > 0 && top_k > 0 && top_k <= n_experts, "MoE routing needs a valid expert top-k")
	assert(len(probability_scratch) >= n_experts, "MoE probability scratch is too short")
	max_logit := -math.INF_F32
	for value in logits {
		max_logit = max(max_logit, value)
	}
	sum := f32(0)
	for i in 0..<n_experts {
		p := math.exp_f32(logits[i]-max_logit)
		probability_scratch[i] = p
		sum += p
	}
	for i in 0..<n_experts {
		probability_scratch[i] /= sum
	}
	for slot in 0..<top_k {
		best_index := 0
		best_probability := probability_scratch[0]
		for expert in 1..<n_experts {
			if probability_scratch[expert] > best_probability {
				best_probability = probability_scratch[expert]
				best_index = expert
			}
		}
		selected[slot] = best_index
		selected_weights[slot] = best_probability
		probability_scratch[best_index] = -1.0
	}
	qwen4_moe_renormalize_selected(selected_weights[:top_k])
	return top_k
}

// Renormalizes selected router probabilities with the GGML f16 minimum normal
// as the denominator floor.
qwen4_moe_renormalize_selected :: proc(weights: []f32) {
	sum := f32(0)
	for weight in weights {
		sum += weight
	}
	denominator := max(sum, QWEN4_MOE_RENORM_FLOOR)
	for &weight in weights {
		weight /= denominator
	}
}

// Weighted sum of the selected routed expert outputs. `expert_outputs` is
// compact [top_k, width] in the same order as `weights`.
qwen4_moe_accumulate :: proc(out, expert_outputs, weights: []f32, top_k, width: int) {
	assert(top_k >= 0 && width >= 0, "invalid MoE accumulation dimensions")
	assert(len(out) >= width && len(expert_outputs) >= top_k*width && len(weights) >= top_k, "MoE accumulation buffers are too short")
	for channel in 0..<width {
		acc := f32(0)
		for expert in 0..<top_k {
			acc += weights[expert]*expert_outputs[expert*width+channel]
		}
		out[channel] = acc
	}
}

// Adds the sigmoid-gated shared expert output, with the gate dot product
// computed from the original layer input.
qwen4_moe_add_shared :: proc(out, shared_output, gate_weight, input: []f32) {
	width := len(shared_output)
	assert(len(out) >= width && len(gate_weight) >= len(input), "shared expert buffers are too short")
	dot := f32(0)
	for i in 0..<len(input) {
		dot += gate_weight[i]*input[i]
	}
	gate := sigmoid(dot)
	for i in 0..<width {
		out[i] += gate*shared_output[i]
	}
}
