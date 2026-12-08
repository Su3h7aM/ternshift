package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import "core:time"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import tokenizer "../tokenizer"

// LFM3_FORWARD_TEST_SEQ is the decode budget the real-model smoke test allocates.
@(private)
LFM3_FORWARD_TEST_SEQ :: 32

// LFM3_FORWARD_TEST_TOKEN is one id of the reference Python prompt, so the smoke
// test decodes a token the parity fixtures use.
@(private)
LFM3_FORWARD_TEST_TOKEN :: i32(3162)

// LFM3_FORWARD_TEST_PROMPT is the prompt the tokenizer fixture was recorded for.
@(private)
LFM3_FORWARD_TEST_PROMPT :: "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n"

// LFM3_FORWARD_TEST_IDS is the reference tokenization of that prompt.
@(private)
LFM3_FORWARD_TEST_IDS := [?]i32 {
	3162, 8474, 7946, 4673, 360, 1288, 316, 787, 316, 927, 229, 26, 3080,
	8474, 7946, 21, 25, 17, 1510, 8474, 7946, 21, 26, 514,
}

// The synthetic model is a complete three-layer LFM3 graph small enough that the
// unoptimized `-debug` suite runs it in milliseconds: one ShortConv layer, one
// sliding-window layer whose window is shorter than the test sequence, and one
// full-attention layer. Every matrix is a real Q4_K tensor, so the tensor path
// (not a stand-in) is what the parity assertions exercise.
@(private)
SYNTHETIC_EMBEDDING :: 256

@(private)
SYNTHETIC_FF :: 512

@(private)
SYNTHETIC_HEADS :: 4

@(private)
SYNTHETIC_KV_HEADS :: 2

@(private)
SYNTHETIC_HEAD_DIM :: 64

@(private)
SYNTHETIC_VOCAB :: 320

@(private)
SYNTHETIC_CONTEXT :: 128

@(private)
SYNTHETIC_WINDOW :: 8

@(private)
SYNTHETIC_SEQ :: 24

// SYNTHETIC_TOKENS is the sequence the parity tests run. It is longer than the
// sliding window, so the ring cache wraps and the staged prefill path is read
// against the per-token ring scan.
@(private)
SYNTHETIC_TOKENS := [?]i32{3, 17, 42, 99, 128, 7, 250, 311, 64, 12, 205, 88}

// forward_test_fill writes deterministic pseudo-random floats in [-1, 1).
@(private)
forward_test_fill :: proc(values: []f32, seed: u32) {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = f32(i32(state >> 8))/f32(1 << 24) - 1.0
	}
}

// expect_slices_close compares two float slices by their largest absolute
// difference, which is the property a reordered dot product must preserve.
@(private)
expect_slices_close :: proc(t: ^testing.T, label: string, got, want: []f32, tolerance: f32) {
	if !testing.expectf(t, len(got) == len(want), "%s: length %d, want %d", label, len(got), len(want)) {
		return
	}
	worst := f32(0)
	for value, index in got {
		worst = max(worst, abs(value - want[index]))
	}
	testing.expectf(t, worst <= tolerance, "%s: max difference %v exceeds %v", label, worst, tolerance)
}

// forward_test_argmax is the greedy choice the parity checks compare.
@(private)
forward_test_argmax :: proc(values: []f32) -> i32 {
	best := 0
	for value, index in values {
		if value > values[best] {
			best = index
		}
	}
	return i32(best)
}

// forward_test_cosine is the similarity the parity checks compare logits with.
@(private)
forward_test_cosine :: proc(a, b: []f32) -> f64 {
	dot: f64 = 0
	norm_a: f64 = 0
	norm_b: f64 = 0
	for value, index in a {
		dot += f64(value)*f64(b[index])
		norm_a += f64(value)*f64(value)
		norm_b += f64(b[index])*f64(b[index])
	}
	if norm_a == 0 || norm_b == 0 {
		return 0
	}
	return dot/math.sqrt(norm_a*norm_b)
}

@(private)
forward_test_max_abs_diff :: proc(a, b: []f32) -> f32 {
	worst := f32(0)
	for value, index in a {
		worst = max(worst, abs(value-b[index]))
	}
	return worst
}

@(private)
forward_test_vmhwm_mib :: proc() -> f64 {
	data, err := os.read_entire_file("/proc/self/status", context.temp_allocator)
	if err != nil {
		return 0
	}
	key := "VmHWM:"
	for start := 0; start < len(data); {
		end := start
		for end < len(data) && data[end] != '\n' {
			end += 1
		}
		line := string(data[start:end])
		if len(line) >= len(key) && line[:len(key)] == key {
			value := 0
			for index in len(key) ..< len(line) {
				byte := line[index]
				if byte < '0' || byte > '9' {
					if value > 0 {
						break
					}
					continue
				}
				value = value*10 + int(byte-'0')
			}
			return f64(value)/1024.0
		}
		start = end + 1
	}
	return 0
}

// build_test_weight packs a deterministic Q4_K/Q5_K/Q6_K matrix. The packed
// scales stay small so a stack of projections neither saturates nor vanishes.
@(private)
fill_test_weight :: proc(data: []u8, dtype: tensor.DType, seed: u32) {
	kind := u32(dtype)
	seed32 := seed + kind*101
	switch dtype {
	case .Q4_K:
		for &block, i in slice.reinterpret([]quant.Block_Q4_K, data) {
			block.d = quant.f32_to_f16(0.005)
			block.dmin = quant.f32_to_f16(0.002)
			for j in 0 ..< quant.K_SCALE_SIZE {
				block.scales[j] = u8(1 + (i*7 + j*3 + int(seed32))%15)
			}
			for j in 0 ..< quant.QK_K/2 {
				block.qs[j] = u8((i*53 + j*29 + int(seed32)*11)%256)
			}
		}
	case .Q5_K:
		for &block, i in slice.reinterpret([]quant.Block_Q5_K, data) {
			block.d = quant.f32_to_f16(0.004)
			block.dmin = quant.f32_to_f16(0.0015)
			for j in 0 ..< quant.K_SCALE_SIZE {
				block.scales[j] = u8(1 + (i*11 + j*5 + int(seed32))%15)
			}
			for j in 0 ..< quant.QK_K/2 {
				block.qs[j] = u8((i*59 + j*23 + int(seed32)*13)%256)
			}
			for j in 0 ..< quant.QK_K/8 {
				block.qh[j] = u8((i*61 + j*7 + int(seed32)*17)%256)
			}
		}
	case .Q6_K:
		for &block, i in slice.reinterpret([]quant.Block_Q6_K, data) {
			block.d = quant.f32_to_f16(0.003)
			for j in 0 ..< quant.QK_K/2 {
				block.ql[j] = u8((i*67 + j*31 + int(seed32)*19)%256)
			}
			for j in 0 ..< quant.QK_K/4 {
				block.qh[j] = u8((i*71 + j*37 + int(seed32)*23)%256)
			}
			for j in 0 ..< quant.QK_K/16 {
				block.scales[j] = i8(i32((i*3 + j*5 + int(seed32))%17) - 8)
			}
		}
	case .F32, .F16, .BF16, .Q8_0, .IQ4_NL, .IQ4_XS, .Q8_K, .I32, .U32:
		panic("no synthetic weight builder for this dtype")
	}
}

// build_test_weight allocates a packed matrix the prefill kernels can consume.
@(private)
build_test_weight :: proc(dtype: tensor.DType, rows, cols: int) -> cpu.Mat_Weight {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	data := make([]u8, rows*row_bytes)
	fill_test_weight(data, dtype, 1)
	return cpu.Mat_Weight{data = data, dtype = dtype, rows = rows, cols = cols}
}

// Synthetic_Model owns a complete generated model plus the state the parity
// tests exercise it with.
@(private)
Synthetic_Model :: struct {
	weights:  LFM3_Weights,
	state_a:  LFM3_State,
	state_b:  LFM3_State,
	scratch:  cpu.Scratch,
	pool:     tensor.Thread_Pool,
	payloads: [dynamic][]u8,
}

// synthetic_f32 returns a generated F32 tensor. `scale` and `bias` shape the
// values: norms want positive weights near one, so they stay well conditioned.
@(private)
synthetic_f32 :: proc(m: ^Synthetic_Model, rows, cols: int, scale, bias: f32, seed: u32) -> Tensor_View {
	values := make([]f32, rows*cols)
	forward_test_fill(values, seed)
	for &value in values {
		value = value*scale + bias
	}
	bytes := mem.slice_to_bytes(values)
	append(&m.payloads, bytes)
	return Tensor_View{data = bytes, dtype = .F32, rows = rows, cols = cols}
}

// synthetic_q4 returns a generated Q4_K matrix.
@(private)
synthetic_q4 :: proc(m: ^Synthetic_Model, rows, cols: int, seed: u32) -> Tensor_View {
	row_bytes := tensor.dtype_byte_size(.Q4_K, cols)
	data := make([]u8, rows*row_bytes)
	fill_test_weight(data, .Q4_K, seed)
	append(&m.payloads, data)
	return Tensor_View{data = data, dtype = .Q4_K, rows = rows, cols = cols}
}

// synthetic_open builds the generated model, two states and the kernel
// workspace. The caller must pair it with synthetic_close.
@(private)
synthetic_open :: proc(t: ^testing.T, m: ^Synthetic_Model) -> (ok: bool) {
	cfg := LFM3_Config {
		block_count         = 3,
		context_length      = SYNTHETIC_CONTEXT,
		embedding_length    = SYNTHETIC_EMBEDDING,
		feed_forward_length = SYNTHETIC_FF,
		head_count          = SYNTHETIC_HEADS,
		key_length          = SYNTHETIC_HEAD_DIM,
		value_length        = SYNTHETIC_HEAD_DIM,
		rope_dim            = SYNTHETIC_HEAD_DIM,
		rope_freq_base      = 1000000.0,
		rope_freq_base_swa  = 10000.0,
		rms_epsilon         = 1e-5,
		sliding_window      = SYNTHETIC_WINDOW,
		shortconv_l_cache   = 7,
		vocab_size          = SYNTHETIC_VOCAB,
	}
	cfg.head_count_kv = make([]i32, cfg.block_count)
	cfg.sliding_window_pattern = make([]bool, cfg.block_count)
	cfg.head_count_kv[0] = 0
	cfg.head_count_kv[1] = SYNTHETIC_KV_HEADS
	cfg.head_count_kv[2] = SYNTHETIC_KV_HEADS
	cfg.sliding_window_pattern[1] = true

	m.weights = LFM3_Weights {
		allocator = context.allocator,
		cfg       = cfg,
	}
	defer if !ok {
		synthetic_close(m)
	}

	emb := SYNTHETIC_EMBEDDING
	ff := SYNTHETIC_FF
	query_dim := SYNTHETIC_HEADS*SYNTHETIC_HEAD_DIM
	kv_dim := SYNTHETIC_KV_HEADS*SYNTHETIC_HEAD_DIM

	m.weights.token_embd = synthetic_q4(m, SYNTHETIC_VOCAB, emb, 1)
	m.weights.output = m.weights.token_embd
	m.weights.output_tied = true
	m.weights.output_norm = synthetic_f32(m, emb, 1, 0.5, 1.0, 2)

	m.weights.layers = make([]LFM3_Layer_Weights, cfg.block_count)
	for _, index in m.weights.layers {
		built := &m.weights.layers[index]
		built.kind = lfm3_layer_kind(&cfg, index)
		built.attn_norm = synthetic_f32(m, emb, 1, 0.5, 1.0, 10 + u32(index))
		built.ffn_norm = synthetic_f32(m, emb, 1, 0.5, 1.0, 20 + u32(index))
		built.ffn_gate = synthetic_q4(m, ff, emb, 30 + u32(index))
		built.ffn_up = synthetic_q4(m, ff, emb, 40 + u32(index))
		built.ffn_down = synthetic_q4(m, emb, ff, 50 + u32(index))
		// One layer carries the optional sandwich norms so both residual forms
		// are covered.
		if index == 1 {
			built.post_attention_norm = synthetic_f32(m, emb, 1, 0.5, 1.0, 60)
			built.post_ffw_norm = synthetic_f32(m, emb, 1, 0.5, 1.0, 61)
			built.has_post_attention_norm = true
			built.has_post_ffw_norm = true
		}
		switch built.kind {
		case .ShortConv:
			built.shortconv_conv = synthetic_f32(m, emb, cfg.shortconv_l_cache, 0.2, 0.0, 70)
			built.shortconv_in_proj = synthetic_q4(m, 3*emb, emb, 80)
			built.shortconv_out_proj = synthetic_q4(m, emb, emb, 81)
		case .Full_Attn, .SWA_Attn:
			built.attn_q = synthetic_q4(m, query_dim, emb, 90 + u32(index))
			built.attn_k = synthetic_q4(m, kv_dim, emb, 95 + u32(index))
			built.attn_v = synthetic_q4(m, kv_dim, emb, 100 + u32(index))
			built.attn_q_norm = synthetic_f32(m, SYNTHETIC_HEAD_DIM, 1, 0.5, 1.0, 105)
			built.attn_k_norm = synthetic_f32(m, SYNTHETIC_HEAD_DIM, 1, 0.5, 1.0, 106)
			built.attn_gate = synthetic_q4(m, SYNTHETIC_HEADS, emb, 107 + u32(index))
			built.attn_output = synthetic_q4(m, emb, query_dim, 110 + u32(index))
		}
	}

	state_a, state_a_err := lfm3_state_init(&m.weights.cfg, SYNTHETIC_SEQ)
	if !testing.expectf(t, state_a_err == .None, "synthetic state: %v", state_a_err) {
		return false
	}
	m.state_a = state_a

	state_b, state_b_err := lfm3_state_init(&m.weights.cfg, SYNTHETIC_SEQ)
	if !testing.expectf(t, state_b_err == .None, "synthetic state: %v", state_b_err) {
		return false
	}
	m.state_b = state_b

	columns := max(ff, 3*emb)
	scratch_err := cpu.scratch_init(&m.scratch, columns, len(SYNTHETIC_TOKENS))
	if !testing.expectf(t, scratch_err == .None, "synthetic scratch: %v", scratch_err) {
		return false
	}
	pool_err := tensor.thread_pool_init(&m.pool, 4)
	if !testing.expectf(t, pool_err == .None, "synthetic pool: %v", pool_err) {
		return false
	}
	return true
}

// synthetic_close releases everything synthetic_open acquired. The tensor
// payloads are owned by the model, so they are freed here rather than by
// `lfm3_weights_destroy`, which only releases the config slices and the layer
// array.
@(private)
synthetic_close :: proc(m: ^Synthetic_Model) {
	tensor.thread_pool_destroy(&m.pool)
	cpu.scratch_destroy(&m.scratch)
	lfm3_state_destroy(&m.state_b)
	lfm3_state_destroy(&m.state_a)
	lfm3_weights_destroy(&m.weights)
	for payload in m.payloads {
		delete(payload, context.allocator)
	}
	delete(m.payloads)
	m^ = {}
}

// The ShortConv kernel must reproduce a plain causal depthwise convolution, and a
// second call must continue from the history the first one committed.
@(test)
lfm3_shortconv_matches_reference :: proc(t: ^testing.T) {
	channels :: 16
	l_cache :: 7
	taps :: l_cache - 1
	passes :: 2
	count :: 5

	kernel := make([]f32, channels*l_cache)
	defer delete(kernel)
	forward_test_fill(kernel, 5)
	for &value in kernel {
		value *= 0.5
	}

	bcx := make([]f32, passes*count*3*channels)
	defer delete(bcx)
	forward_test_fill(bcx, 9)

	got := make([]f32, passes*count*channels)
	defer delete(got)
	want := make([]f32, passes*count*channels)
	defer delete(want)

	history := make([]f32, taps*channels)
	defer delete(history)

	// The reference keeps its own deque of the last `taps` input columns and
	// recomputes the convolution directly for every token. The `taps` leading
	// columns are the zero history the state starts from.
	columns := make([]f32, (taps+passes*count)*channels)
	defer delete(columns)
	written := 0

	for pass in 0 ..< passes {
		offset := pass*count*3*channels
		for token in 0 ..< count {
			row := bcx[offset + token*3*channels:][:3*channels]
			for channel in 0 ..< channels {
				columns[(taps + written + token)*channels + channel] = row[channel]*row[2*channels + channel]
			}
		}
		for token in 0 ..< count {
			row := bcx[offset + token*3*channels:][:3*channels]
			base := taps + written + token
			for channel in 0 ..< channels {
				acc := f32(0)
				for tap in 0 ..< taps {
					acc += columns[(base - taps + tap)*channels + channel]*kernel[channel*l_cache + tap]
				}
				acc += columns[base*channels + channel]*kernel[channel*l_cache + taps]
				want[(pass*count + token)*channels + channel] = acc*row[channels + channel]
			}
		}
		written += count
		shortconv_rows(history, kernel, bcx[offset:], got[pass*count*channels:], count, channels, l_cache, nil)
	}

	expect_slices_close(t, "shortconv", got, want, 1e-5)
}

// The tiled prefill product must agree with the single-token kernel it replaces,
// including a ragged row tile and a token count that ends mid-group.
@(test)
lfm3_prefill_matches_mat_vec :: proc(t: ^testing.T) {
	when !LFM3_AVX2 {
		return
	}
	cols :: 512
	rows :: 13
	tokens :: 17

	x := make([]f32, tokens*cols)
	defer delete(x)
	forward_test_fill(x, 17)

	scratch: cpu.Scratch
	testing.expect_value(t, cpu.scratch_init(&scratch, cols, 1), nil)
	defer cpu.scratch_destroy(&scratch)

	for dtype in ([]tensor.DType{.Q4_K, .Q5_K, .Q6_K}) {
		weight := build_test_weight(dtype, rows, cols)
		defer delete(weight.data)

		dst := make([]f32, tokens*rows)
		defer delete(dst)
		want := make([]f32, rows)
		defer delete(want)

		q8 := make([]quant.Block_Q8_K, tokens*(cols/quant.QK_K))
		defer delete(q8)
		kernels := Kernels {
			scratch = &scratch,
			count   = tokens,
			q8      = q8,
		}
		view := Tensor_View {
			data  = weight.data,
			dtype = dtype,
			rows  = rows,
			cols  = cols,
		}
		prefill_native(dst, x, view, {}, false, &kernels)

		for token in 0 ..< tokens {
			cpu.mat_vec(want, weight, x[token*cols:][:cols], &scratch)
			expect_slices_close(t, "prefill row", dst[token*rows:][:rows], want, 1e-5)
		}
	}
}

// The fused FFN projection must match running both projections and the activation
// separately.
@(test)
lfm3_prefill_swiglu_matches_pair :: proc(t: ^testing.T) {
	when !LFM3_AVX2 {
		return
	}
	cols :: 512
	rows :: 9
	tokens :: 10

	x := make([]f32, tokens*cols)
	defer delete(x)
	forward_test_fill(x, 19)

	scratch: cpu.Scratch
	testing.expect_value(t, cpu.scratch_init(&scratch, cols, 1), nil)
	defer cpu.scratch_destroy(&scratch)

	gate := build_test_weight(.Q4_K, rows, cols)
	defer delete(gate.data)
	up := build_test_weight(.Q4_K, rows, cols)
	defer delete(up.data)

	dst := make([]f32, tokens*rows)
	defer delete(dst)
	gate_out := make([]f32, rows)
	defer delete(gate_out)
	up_out := make([]f32, rows)
	defer delete(up_out)

	q8 := make([]quant.Block_Q8_K, tokens*(cols/quant.QK_K))
	defer delete(q8)
	kernels := Kernels {
		scratch = &scratch,
		count   = tokens,
		q8      = q8,
	}
	gate_view := Tensor_View {
		data  = gate.data,
		dtype = .Q4_K,
		rows  = rows,
		cols  = cols,
	}
	up_view := Tensor_View {
		data  = up.data,
		dtype = .Q4_K,
		rows  = rows,
		cols  = cols,
	}
	prefill_native(dst, x, gate_view, up_view, true, &kernels)

	for token in 0 ..< tokens {
		cpu.mat_vec_pair(gate_out, up_out, gate, up, x[token*cols:][:cols], &scratch)
		cpu.swiglu(gate_out, gate_out, up_out)
		expect_slices_close(t, "fused swiglu", dst[token*rows:][:rows], gate_out, 1e-5)
	}
}

// A batched prefill and the same tokens fed one at a time must predict the same
// next token at every position: the batched kernels change how the work is
// tiled, never the math. The synthetic sequence is longer than the sliding
// window, so this also compares the staged prefill path against the wrapped ring.
@(test)
lfm3_batch_logits_match_decode :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)

	tokens := SYNTHETIC_TOKENS
	vocab := model.weights.cfg.vocab_size
	out := make([]f32, len(tokens)*vocab)
	defer delete(out)

	logits := lfm3_forward_batch_logits(
		&model.weights,
		&model.state_a,
		&model.scratch,
		&model.pool,
		tokens[:],
		0,
		out,
	)
	if !testing.expect(t, logits != nil, "the prefill produced every logit") {
		return
	}
	testing.expect_value(t, len(logits), len(tokens)*vocab)
	testing.expect_value(t, model.state_a.pos, len(tokens))

	decoded := make([]f32, vocab)
	defer delete(decoded)
	for token, position in tokens {
		step := lfm3_forward_token(
			&model.weights,
			&model.state_b,
			&model.scratch,
			&model.pool,
			token,
			position,
			true,
		)
		if !testing.expect(t, step != nil, "the decode produced logits") {
			return
		}
		copy(decoded, step)
		row := logits[position*vocab:][:vocab]
		cosine := forward_test_cosine(row, decoded)
		testing.expectf(t, cosine > 0.9999, "position %d: cosine is %.9f", position, cosine)
		testing.expect_value(t, forward_test_argmax(row), forward_test_argmax(decoded))
	}
	testing.expect_value(t, model.state_b.pos, len(tokens))
}

// A batched prefill that only asks for the last logits must agree with decoding
// the same tokens, and must leave the state ready for the next position.
@(test)
lfm3_batch_prefill_matches_token_by_token :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)

	tokens := SYNTHETIC_TOKENS
	batch_logits := lfm3_forward_batch(
		&model.weights,
		&model.state_a,
		&model.scratch,
		&model.pool,
		tokens[:],
		0,
		true,
	)
	if !testing.expect(t, batch_logits != nil, "the prefill produced logits") {
		return
	}
	expected := make([]f32, len(batch_logits))
	defer delete(expected)
	copy(expected, batch_logits)

	decoded: []f32
	for token, position in tokens {
		decoded = lfm3_forward_token(
			&model.weights,
			&model.state_b,
			&model.scratch,
			&model.pool,
			token,
			position,
			position == len(tokens) - 1,
		)
	}
	if !testing.expect(t, decoded != nil, "the decode produced logits") {
		return
	}

	testing.expect_value(t, model.state_a.pos, len(tokens))
	testing.expect_value(t, model.state_b.pos, len(tokens))
	cosine := forward_test_cosine(expected, decoded)
	testing.expectf(t, cosine > 0.9999, "prefill and decode cosine is %.9f", cosine)
	expect_slices_close(t, "prefill vs decode", expected, decoded, 0.05)
	testing.expect_value(t, forward_test_argmax(decoded), forward_test_argmax(expected))
}

// A decode step must not touch the heap: the state owns every buffer it needs.
@(test)
lfm3_decode_step_allocates_nothing :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	for token, position in SYNTHETIC_TOKENS {
		_ = lfm3_forward_token(
			&model.weights,
			&model.state_a,
			&model.scratch,
			&model.pool,
			token,
			position,
			true,
		)
	}
	testing.expectf(
		t,
		tracking.total_allocation_count == 0,
		"a decode step allocated %d times",
		tracking.total_allocation_count,
	)
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

// A prefill allocates its activation arena and releases it before returning, so
// the tracking allocator must see no live allocation afterwards.
@(test)
lfm3_prefill_releases_its_activation_arena :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	logits := lfm3_forward_batch(
		&model.weights,
		&model.state_a,
		&model.scratch,
		&model.pool,
		SYNTHETIC_TOKENS[:4],
		0,
		true,
	)
	context.allocator = previous

	testing.expect(t, logits != nil, "the prefill produced logits")
	testing.expect(t, tracking.total_allocation_count > 0, "the prefill allocated its arena")
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

// The forward pass must reject a pass that overruns the state budget instead of
// writing past a cache.
@(test)
lfm3_forward_rejects_positions_beyond_the_state :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)

	_ = lfm3_forward_token(
		&model.weights,
		&model.state_a,
		&model.scratch,
		&model.pool,
		SYNTHETIC_TOKENS[0],
		SYNTHETIC_SEQ - 1,
		false,
	)
	testing.expect_value(t, model.state_a.pos, SYNTHETIC_SEQ)
}

// The real checkpoint must load and run: one decode step has to produce a full,
// finite logit vector. The parity fixtures in `docs/baseline_metrics.md` cover
// the exact values; this is the loader and graph smoke test.
@(test)
lfm3_real_model_decodes :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	file, open_err := gguf.open(LFM3_Q4_K_S_PATH, .Mmap)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)

	weights, weights_err := lfm3_weights_load(file)
	if !testing.expectf(t, weights_err == .None, "load: %s", lfm3_error_string(weights_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	state, state_err := lfm3_state_init(&weights.cfg, LFM3_FORWARD_TEST_SEQ)
	if !testing.expectf(t, state_err == .None, "state: %v", state_err) {
		return
	}
	defer lfm3_state_destroy(&state)

	cfg := &weights.cfg
	scratch: cpu.Scratch
	scratch_err := cpu.scratch_init(
		&scratch,
		max(cfg.feed_forward_length, 3*cfg.embedding_length),
		1,
	)
	if !testing.expectf(t, scratch_err == .None, "scratch: %v", scratch_err) {
		return
	}
	defer cpu.scratch_destroy(&scratch)

	// The real checkpoint is 24 layers wide, so the smoke test uses the same
	// eight-way pool the CLI does; a debug build runs the portable kernels.
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	logits := lfm3_forward_token(
		&weights,
		&state,
		&scratch,
		&pool,
		LFM3_FORWARD_TEST_TOKEN,
		0,
		true,
	)
	if !testing.expect(t, logits != nil, "the decode produced logits") {
		return
	}
	testing.expect_value(t, len(logits), cfg.vocab_size)
	finite := true
	for value in logits {
		finite = finite && value == value && abs(value) < 1e6
	}
	testing.expect(t, finite, "every logit is finite")
	best := forward_test_argmax(logits)
	testing.expect(t, best >= 0 && int(best) < cfg.vocab_size, "the argmax is a token id")
	testing.expect_value(t, state.pos, 1)
}

// LFM3_REPACK_BENCH_GATE set to "1" runs the full pp512 and tg128 benchmark on a
// speed build. Without it the benchmark runs a pp32 and tg8 sanity pass, which
// keeps the default debug and ASAN runs short.
LFM3_REPACK_BENCH_GATE :: "TERNSHIFT_BENCH_LFM3_REPACK"

// LFM3_REPACK_PARITY_STEPS is the number of decode steps the repacked parity test
// compares after the prompt.
LFM3_REPACK_PARITY_STEPS :: 2

@(private)
forward_test_repack_set :: proc(enabled: bool) {
	_ = os.set_env(LFM3_Q4_K_REPACK_ENV, enabled ? "1" : "0")
}

@(private)
forward_test_repack_restore :: proc(value: string, found: bool) {
	if found {
		_ = os.set_env(LFM3_Q4_K_REPACK_ENV, value)
	} else {
		_ = os.unset_env(LFM3_Q4_K_REPACK_ENV)
	}
}

// forward_test_repack_expect_sidecar checks that a real Q4_K projection really
// routes through the sidecar. Without this a silent fallback would pass parity.
@(private)
forward_test_repack_expect_sidecar :: proc(t: ^testing.T, w: ^LFM3_Weights, view: Tensor_View) {
	if view.dtype != .Q4_K {
		return
	}
	kernels := Kernels{weights = w, count = 2}
	repacked, ok := lfm3_q4_k_sidecar_open(&kernels, view)
	defer cpu.repacked_q4_k_destroy(&repacked)
	testing.expectf(t, ok, "the %dx%d Q4_K projection did not open its sidecar", view.rows, view.cols)
	testing.expect_value(t, repacked.rows, view.rows)
	testing.expect_value(t, repacked.cols, view.cols)
}

// lfm3_q4_k_repack_real_model_parity compares the repacked prefill with the
// existing prefill over a short prompt and a decode tail. The portable kernels
// used by the debug and ASAN builds are bit-exact, so the gates are tight; AVX2
// builds round the float fold differently and do not meet them.
@(test)
lfm3_q4_k_repack_real_model_parity :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	file, open_err := gguf.open(LFM3_Q4_K_S_PATH, .Mmap)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)
	weights, weights_err := lfm3_weights_load(file)
	if !testing.expectf(t, weights_err == .None, "load: %s", lfm3_error_string(weights_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	prompt := LFM3_FORWARD_TEST_IDS[:5]
	state_raw, state_raw_err := lfm3_state_init(&weights.cfg, len(prompt) + LFM3_REPACK_PARITY_STEPS)
	if !testing.expectf(t, state_raw_err == .None, "raw state: %v", state_raw_err) {
		return
	}
	defer lfm3_state_destroy(&state_raw)
	state_repacked, state_repacked_err := lfm3_state_init(&weights.cfg, len(prompt) + LFM3_REPACK_PARITY_STEPS)
	if !testing.expectf(t, state_repacked_err == .None, "repacked state: %v", state_repacked_err) {
		return
	}
	defer lfm3_state_destroy(&state_repacked)
	cfg := &weights.cfg
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, max(cfg.feed_forward_length, 3*cfg.embedding_length), 1), nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	old_repack, had_repack := os.lookup_env(LFM3_Q4_K_REPACK_ENV, context.temp_allocator)
	defer forward_test_repack_restore(old_repack, had_repack)

	forward_test_repack_expect_sidecar(t, &weights, weights.layers[0].ffn_gate)
	forward_test_repack_expect_sidecar(t, &weights, weights.layers[0].ffn_down)
	vocab := cfg.vocab_size
	raw_logits := make([]f32, (len(prompt)+LFM3_REPACK_PARITY_STEPS)*vocab)
	defer delete(raw_logits)
	repacked_logits := make([]f32, len(prompt)*vocab)
	defer delete(repacked_logits)
	forward_test_repack_set(false)
	lfm3_forward_batch_logits(&weights, &state_raw, &scratch, &pool, prompt, 0, raw_logits)
	forward_test_repack_set(true)
	lfm3_forward_batch_logits(&weights, &state_repacked, &scratch, &pool, prompt, 0, repacked_logits)
	worst_cosine := f64(1)
	worst_difference := f32(0)
	for position in 0 ..< len(prompt) {
		raw := raw_logits[position*vocab:][:vocab]
		repacked := repacked_logits[position*vocab:][:vocab]
		cosine := forward_test_cosine(repacked, raw)
		difference := forward_test_max_abs_diff(repacked, raw)
		worst_cosine = min(worst_cosine, cosine)
		worst_difference = max(worst_difference, difference)
		testing.expectf(t, cosine >= 0.999999, "prompt position %d cosine %.9f", position, cosine)
		testing.expectf(t, difference < 1e-4, "prompt position %d max_abs_diff %g", position, difference)
		testing.expect_value(t, forward_test_argmax(repacked), forward_test_argmax(raw))
	}
	for step in 0 ..< LFM3_REPACK_PARITY_STEPS {
		position := len(prompt) + step
		next := forward_test_argmax(raw_logits[(position-1)*vocab:][:vocab])
		raw := lfm3_forward_token(&weights, &state_raw, &scratch, &pool, next, position, true)
		repacked := lfm3_forward_token(&weights, &state_repacked, &scratch, &pool, next, position, true)
		cosine := forward_test_cosine(repacked, raw)
		difference := forward_test_max_abs_diff(repacked, raw)
		worst_cosine = min(worst_cosine, cosine)
		worst_difference = max(worst_difference, difference)
		testing.expectf(t, cosine >= 0.999999, "decode position %d cosine %.9f", position, cosine)
		testing.expectf(t, difference < 1e-4, "decode position %d max_abs_diff %g", position, difference)
		testing.expect_value(t, forward_test_argmax(repacked), forward_test_argmax(raw))
		copy(raw_logits[position*vocab:][:vocab], raw)
	}
	fmt.printfln("LFM3 Q4_K repack parity over %d prompt + %d decode positions: min cosine %.9f max_abs_diff %g", len(prompt), LFM3_REPACK_PARITY_STEPS, worst_cosine, worst_difference)
}

@(private)
forward_test_repack_m1_probe :: proc(t: ^testing.T, w: ^LFM3_Weights, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool, view: Tensor_View, label: string) {
	if view.dtype != .Q4_K || view.rows%cpu.REPACK_Q4_K_ROWS != 0 || view.cols%quant.QK_K != 0 {
		return
	}
	kernels := Kernels{weights = w, scratch = scratch, pool = pool, count = 1}
	repacked, ok := lfm3_q4_k_sidecar_open(&kernels, view)
	if !testing.expect(t, ok, "the M1 probe could not open the sidecar") {
		return
	}
	defer cpu.repacked_q4_k_destroy(&repacked)
	x := make([]f32, view.cols)
	defer delete(x)
	forward_test_fill(x, 881)
	xq := make([]quant.Block_Q8_K, view.cols/quant.QK_K)
	defer delete(xq)
	raw_out := make([]f32, view.rows)
	defer delete(raw_out)
	repacked_out := make([]f32, view.rows)
	defer delete(repacked_out)
	cpu.mat_vec(raw_out, mat_weight(view), x, scratch, pool)
	cpu.repack_quantize_rows(x, 1, view.cols, xq, pool)
	cpu.mat_mul_q4_k_repacked(repacked_out, repacked, xq, 1, pool)
	difference := forward_test_max_abs_diff(repacked_out, raw_out)
	testing.expectf(t, difference < 1e-4, "%s M1 max_abs_diff %g", label, difference)
	raw_best := time.Duration(max(time.Duration))
	repacked_best := time.Duration(max(time.Duration))
	for _ in 0 ..< 7 {
		start := time.tick_now()
		cpu.mat_vec(raw_out, mat_weight(view), x, scratch, pool)
		raw_best = min(raw_best, time.tick_since(start))
		start = time.tick_now()
		cpu.repack_quantize_rows(x, 1, view.cols, xq, pool)
		cpu.mat_mul_q4_k_repacked(repacked_out, repacked, xq, 1, pool)
		repacked_best = min(repacked_best, time.tick_since(start))
	}
	fmt.printfln(
		"LFM3 Q4_K M1 %s %dx%d mat_vec us %.1f repacked (quantize+kernel) us %.1f",
		label,
		view.rows,
		view.cols,
		time.duration_seconds(raw_best)*1e6,
		time.duration_seconds(repacked_best)*1e6,
	)
}

@(test)
lfm3_q4_k_repack_real_model_benchmark :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	full := os.get_env(LFM3_REPACK_BENCH_GATE, context.temp_allocator) == "1"
	pp_count := 2
	tg_count := 0
	if full {
		pp_count = 512
		tg_count = 128
	}
	file, open_err := gguf.open(LFM3_Q4_K_S_PATH, .Mmap)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)
	weights, weights_err := lfm3_weights_load(file)
	if !testing.expectf(t, weights_err == .None, "load: %s", lfm3_error_string(weights_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	state, state_err := lfm3_state_init(&weights.cfg, pp_count+tg_count)
	if !testing.expectf(t, state_err == .None, "state: %v", state_err) {
		return
	}
	defer lfm3_state_destroy(&state)
	cfg := &weights.cfg
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, max(cfg.feed_forward_length, 3*cfg.embedding_length), 1), nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	old_repack, had_repack := os.lookup_env(LFM3_Q4_K_REPACK_ENV, context.temp_allocator)
	defer forward_test_repack_restore(old_repack, had_repack)

	prompt := make([]i32, pp_count)
	defer delete(prompt)
	for index in 0 ..< len(prompt) {
		prompt[index] = LFM3_FORWARD_TEST_IDS[index%len(LFM3_FORWARD_TEST_IDS)]
	}
	vocab := cfg.vocab_size
	baseline_logits := make([]f32, vocab)
	defer delete(baseline_logits)
	decode_reference := make([]f32, tg_count*vocab)
	defer delete(decode_reference)
	pp_seconds: [2]f64
	tg_seconds: [2]f64
	for mode in 0 ..< 2 {
		forward_test_repack_set(mode == 1)
		lfm3_state_reset(&state)
		start := time.tick_now()
		logits := lfm3_forward_batch(&weights, &state, &scratch, &pool, prompt, 0, true)
		pp_seconds[mode] = time.duration_seconds(time.tick_since(start))
		if !testing.expect(t, logits != nil, "the prefill produced logits") {
			return
		}
		if mode == 0 {
			copy(baseline_logits, logits)
		} else {
			cosine := forward_test_cosine(logits, baseline_logits)
			difference := forward_test_max_abs_diff(logits, baseline_logits)
			testing.expectf(t, cosine >= 0.999999, "pp%d cosine %.9f", pp_count, cosine)
			testing.expectf(t, difference < 1e-4, "pp%d max_abs_diff %g", pp_count, difference)
		}
		token := forward_test_argmax(baseline_logits)
		start = time.tick_now()
		for step in 0 ..< tg_count {
			logits = lfm3_forward_token(&weights, &state, &scratch, &pool, token, pp_count+step, true)
			reference := decode_reference[step*vocab:][:vocab]
			if mode == 0 {
				copy(reference, logits)
			} else {
				cosine := forward_test_cosine(logits, reference)
				difference := forward_test_max_abs_diff(logits, reference)
				testing.expectf(t, cosine >= 0.999999, "tg%d step %d cosine %.9f", tg_count, step, cosine)
				testing.expectf(t, difference < 1e-4, "tg%d step %d max_abs_diff %g", tg_count, step, difference)
			}
			token = forward_test_argmax(reference)
		}
		tg_seconds[mode] = time.duration_seconds(time.tick_since(start))
		fmt.printfln("LFM3 Q4_K VmHWM after %s pass %.1f MiB", mode == 0 ? "raw" : "repacked", forward_test_vmhwm_mib())
	}
	if full {
		forward_test_repack_m1_probe(t, &weights, &scratch, &pool, weights.layers[0].ffn_gate, "ffn_gate")
		forward_test_repack_m1_probe(t, &weights, &scratch, &pool, weights.layers[0].ffn_down, "ffn_down")
		fmt.printfln("LFM3 Q4_K pp%d tok/s raw %.2f repacked %.2f", pp_count, f64(pp_count)/pp_seconds[0], f64(pp_count)/pp_seconds[1])
		if tg_count > 0 {
			fmt.printfln("LFM3 Q4_K tg%d tok/s raw %.2f repacked %.2f", tg_count, f64(tg_count)/tg_seconds[0], f64(tg_count)/tg_seconds[1])
		}
	}
	peak_mib := forward_test_vmhwm_mib()
	fmt.printfln("LFM3 Q4_K VmHWM Peak RSS %.1f MiB", peak_mib)
	// AddressSanitizer keeps shadow memory and quarantined blocks resident, so the
	// 1250 MiB budget only binds on uninstrumented builds.
	when !(.Address in ODIN_SANITIZER_FLAGS) {
		testing.expectf(t, peak_mib > 0 && peak_mib <= 1250, "VmHWM Peak RSS %.1f MiB exceeds 1250 MiB", peak_mib)
	}
}

// The tokenizer the CLI builds must reproduce llama.cpp's ids for the prompts the
// parity fixtures use, which also proves the metadata plumbing is wired right.
@(test)
lfm3_loaded_tokenizer_matches_reference_ids :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	file, open_err := gguf.open(LFM3_Q4_K_S_PATH, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)

	loaded, tokenizer_err := load_tokenizer(file)
	if !testing.expectf(t, tokenizer_err == .None, "load tokenizer: %v", tokenizer_err) {
		return
	}
	defer tokenizer.destroy(&loaded)

	testing.expect_value(t, loaded.config.bos_id, i32(124894))
	testing.expect_value(t, loaded.config.eos_id, i32(124900))
	testing.expect(t, !loaded.config.add_bos, "the fixture file disables BOS insertion")
	testing.expect_value(t, len(loaded.config.tokens), 128000)

	ids, encode_err := tokenizer.encode(&loaded, LFM3_FORWARD_TEST_PROMPT, true)
	if !testing.expectf(t, encode_err == .None, "encode: %v", encode_err) {
		return
	}
	defer delete(ids)

	// llama-tokenize produced exactly these 24 ids for the same bytes.
	expected := LFM3_FORWARD_TEST_IDS
	testing.expect_value(t, len(ids), 24)
	if len(ids) == 24 {
		for id, index in expected {
			testing.expect_value(t, ids[index], id)
		}
	}
}
