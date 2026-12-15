package model

import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import modeldir "../modeldir"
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
	#partial switch dtype {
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
	case .F32, .F16, .BF16, .Q8_0, .IQ4_NL, .IQ4_XS, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .Q8_K, .I32, .U32:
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
	tap_major: [channels*l_cache]f32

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
		shortconv_rows(history, kernel, tap_major[:], bcx[offset:], got[pass*count*channels:], count, channels, l_cache)
	}

	expect_slices_close(t, "shortconv", got, want, 1e-5)
}

// The tiled prefill product must agree with the single-token kernel it replaces,
// including a ragged row tile and a token count that ends mid-group.
@(test)
lfm3_prefill_matches_mat_vec :: proc(t: ^testing.T) {
	cols :: 512
	rows :: 13
	tokens :: PREFILL_TOKEN_BLOCK + 1

	x := make([]f32, tokens*cols)
	defer delete(x)
	forward_test_fill(x, 17)

	scratch: cpu.Scratch
	testing.expect_value(t, cpu.scratch_init(&scratch, cols, PREFILL_TOKEN_BLOCK), nil)
	defer cpu.scratch_destroy(&scratch)

	for dtype in ([]tensor.DType{.Q4_K, .Q5_K, .Q6_K}) {
		weight := build_test_weight(dtype, rows, cols)
		defer delete(weight.data)

		dst := make([]f32, tokens*rows)
		defer delete(dst)
		want := make([]f32, rows)
		defer delete(want)

		kernels := Kernels {
			scratch = &scratch,
			count   = tokens,
		}
		view := Tensor_View {
			data  = weight.data,
			dtype = dtype,
			rows  = rows,
			cols  = cols,
		}
		testing.expect_value(t, project(&kernels, dst, x, view), cpu.Matmul_Error.None)

		for token in 0 ..< tokens {
			cpu.mat_vec(want, weight, x[token*cols:][:cols], &scratch)
			expect_slices_close(t, "prefill row", dst[token*rows:][:rows], want, 1e-5)
		}
	}
}

@(test)
lfm3_packed_attention :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	_, invalid := lfm3_state_init(&cfg, 8, .Q4_0)
	testing.expect_value(t, invalid, mem.Allocator_Error.Invalid_Argument)
	cfg.key_length, cfg.value_length = 32, 32
	cfg.head_count = 4
	reference, ref_err := lfm3_state_init(&cfg, 8)
	testing.expect_value(t, ref_err, mem.Allocator_Error.None)
	defer lfm3_state_destroy(&reference)
	query: [8*128]f32
	keys, values: [8*64]f32
	for &value, index in query {
		value = f32(index*19%71-35)/70
	}
	for &key, index in keys {
		key = f32(index*13%47-23)/23
		values[index] = f32(index*31%101-50)/50
	}
	for dtype in quant.KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		value_type := dtype
		#partial switch dtype {
		case .F32: value_type = .Q8_0
		case .Q8_0: value_type = .F32
		case .Q4_0: value_type = .Q5_1
		case .Q5_1: value_type = .Q4_0
		}
		state, err := lfm3_state_init(&cfg, 8, dtype, value_type)
		testing.expect_value(t, err, mem.Allocator_Error.None)
		defer lfm3_state_destroy(&state)
		for layer in 1..=2 {
			cache := &state.kv[layer]
			baseline := &reference.kv[layer]
			bytes := len(cache.k_data)+len(cache.v_data)+4*(len(cache.k)+len(cache.v))
			testing.expect(t, bytes < 4*(len(baseline.k)+len(baseline.v)))
			window := cfg.sliding_window if cache.ring else 0
			got, want: [8*128]f32
			staging_k, staging_v: [12*64]f32
			for start in ([]int{0, 7}) {
				count := 7 if start == 0 else 1
				attention_rows(baseline, query[start*128:], keys[start*64:], values[start*64:], want[start*128:],
					count, start, 4, 2, 32, window, staging_k[:], staging_v[:], nil)
				attention_rows(cache, query[start*128:], keys[start*64:], values[start*64:], got[start*128:],
					count, start, 4, 2, 32, window, nil, nil, nil)
			}
			tolerance := f32(0.13)
			if dtype <= .Q8_0 {
				tolerance = 0.01
			}
			expect_slices_close(t, "packed attention", got[:], want[:], tolerance)
			key, value := lfm3_kv_rows(cache, lfm3_kv_slot(cache, 7))
			expect_slices_close(t, "stored key", key, keys[7*64:], 0.13)
			expect_slices_close(t, "stored value", value, values[7*64:], 0.13)
		}
		lfm3_state_reset(&state)
		key, value := lfm3_kv_rows(&state.kv[1], 7)
		testing.expect(t, is_zero_f32(key) && is_zero_f32(value))
	}
}

@(test)
lfm3_attention_accepts_unaligned_output :: proc(t: ^testing.T) {
	backing: [4]#simd[8]f32
	values := slice.reinterpret([]f32, backing[:])
	out := values[1:][:8]
	query := [8]f32{1, 0, 0, 0, 0, 0, 0, 0}
	keys: [16]f32
	data: [16]f32
	first_key: [8]f32
	first_value := [8]f32{1, 2, 3, 4, 5, 6, 7, 8}
	second_value := [8]f32{2, 4, 6, 8, 10, 12, 14, 16}
	second_key := [8]f32{1, 0, 0, 0, 0, 0, 0, 0}
	cache := LFM3_KV_Cache {
		k = keys[:], v = data[:], dim = 8, slots = 2,
	}
	lfm3_kv_store(&cache, 0, first_key[:], first_value[:])
	attention_rows(&cache, query[:], second_key[:], second_value[:], out, 1, 1, 1, 1, 8, 0, nil, nil, nil)
	weight := math.exp_f32(-1/math.sqrt_f32(8))
	for value, index in out {
		want := (first_value[index]*weight + second_value[index]) / (1 + weight)
		testing.expectf(t, math.abs(value - want) < 1e-6, "channel %d: got %v, want %v", index, value, want)
	}
}

@(test)
lfm3_projection_propagates_unsupported_dtype :: proc(t: ^testing.T) {
	weights := [1]i32{1}
	view := Tensor_View{data = slice.reinterpret([]u8, weights[:]), dtype = .I32, rows = 1, cols = 1}
	src := [2]f32{1, 2}
	dst := [2]f32{3, 4}
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, 1) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	for count in 1..=2 {
		kernels := Kernels{scratch = &scratch, count = count}
		testing.expect_value(t, project(&kernels, dst[:], src[:], view), cpu.Matmul_Error.Unsupported_Dtype)
	}
	testing.expect_value(t, dst, [2]f32{3, 4})
}

// The batched FFN projection must match paired decode across block boundaries.
@(test)
lfm3_prefill_swiglu_matches_pair :: proc(t: ^testing.T) {
	cols :: 512
	rows :: 9
	tokens :: 10
	block :: 8

	x := make([]f32, tokens*cols)
	defer delete(x)
	forward_test_fill(x, 19)

	scratch: cpu.Scratch
	testing.expect_value(t, cpu.scratch_init(&scratch, cols, block), nil)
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

	up_staging: [block*rows]f32
	kernels := Kernels {
		scratch = &scratch,
		count   = tokens,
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
	activations := Rows{x = x, ffn_gate = dst, ffn_up = up_staging[:]}
	testing.expect_value(t, project_pair_swiglu(&kernels, &activations, gate_view, up_view), cpu.Matmul_Error.None)

	for token in 0 ..< tokens {
		cpu.mat_vec_pair(gate_out, up_out, gate, up, x[token*cols:][:cols], &scratch)
		cpu.swiglu(gate_out, gate_out, up_out)
		expect_slices_close(t, "prefill swiglu", dst[token*rows:][:rows], gate_out, 1e-5)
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

	start := 0
	for end in ([3]int{1, SYNTHETIC_WINDOW + 1, len(tokens)}) {
		logits := lfm3_forward_batch_logits(
			&model.weights,
			&model.state_a,
			&model.scratch,
			&model.pool,
			tokens[start:end],
			start,
			out[start*vocab:end*vocab],
		)
		testing.expect_value(t, len(logits), (end - start)*vocab)
		testing.expect_value(t, model.state_a.pos, end)
		start = end
	}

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
		row := out[position*vocab:][:vocab]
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
	lfm3_q4_k_s_path := modeldir.resolve(LFM3_Q4_K_S_REL)
	if lfm3_q4_k_s_path == "" {
		return
	}
	file, open_err := gguf.open(lfm3_q4_k_s_path, .Mmap)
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

// The tokenizer the CLI builds must reproduce llama.cpp's ids for the prompts the
// parity fixtures use, which also proves the metadata plumbing is wired right.
@(test)
lfm3_loaded_tokenizer_matches_reference_ids :: proc(t: ^testing.T) {
	lfm3_q4_k_s_path := modeldir.resolve(LFM3_Q4_K_S_REL)
	if lfm3_q4_k_s_path == "" {
		return
	}
	file, open_err := gguf.open(lfm3_q4_k_s_path, .Cold_Fd)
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
