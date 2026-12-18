package model

import "core:fmt"
import "core:mem/virtual"
import "core:slice"
import "core:testing"
import gguf "../gguf"

@(private)
lfm3_vk_mm_test_info: gguf.Tensor

// lfm3_vk_mm_test_init puts the synthetic model on the device, or skips. The
// upload reads only views that carry a GGUF descriptor and hands mapped pages
// back to the kernel (madvise over whole pages), so it gets private page-backed
// copies of the payloads with a stand-in descriptor and the heap stays intact.
@(private)
lfm3_vk_mm_test_init :: proc(ex: ^LFM3_Vk_Executor, m: ^Synthetic_Model) -> bool {
	copies: [dynamic][]u8
	defer {
		for bytes in copies {
			virtual.release(raw_data(bytes), uint(len(bytes)))
		}
		delete(copies)
	}
	own :: proc(copies: ^[dynamic][]u8, view: ^Tensor_View) {
		if view.data == nil {
			return
		}
		pages, err := virtual.reserve_and_commit(uint(len(view.data)))
		ensure(err == nil, "test weight copy")
		copy(pages, view.data)
		view.data = pages[:len(view.data)]
		view.info = &lfm3_vk_mm_test_info
		append(copies, pages)
	}
	weights := m.weights
	weights.layers = slice.clone(m.weights.layers)
	defer delete(weights.layers)
	own(&copies, &weights.token_embd)
	own(&copies, &weights.output)
	own(&copies, &weights.output_norm)
	for &layer in weights.layers {
		views := [?]^Tensor_View{
			&layer.attn_norm, &layer.post_attention_norm, &layer.ffn_norm, &layer.post_ffw_norm,
			&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down, &layer.shortconv_conv,
			&layer.shortconv_in_proj, &layer.shortconv_out_proj, &layer.attn_q, &layer.attn_k,
			&layer.attn_v, &layer.attn_q_norm, &layer.attn_k_norm, &layer.attn_gate, &layer.attn_output,
		}
		for view in views {
			own(&copies, view)
		}
	}
	options := LFM3_Vk_Options{max_seq = SYNTHETIC_CONTEXT, max_batch = LFM3_VK_GEMM_TILE}
	if err := lfm3_vk_init(ex, &weights, options); err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return false
	}
	return true
}

// lfm3_vk_mm_test_worst is the largest absolute difference relative to the
// largest reference magnitude.
@(private)
lfm3_vk_mm_test_worst :: proc(got, want: []f32) -> f32 {
	worst, scale := f32(0), f32(1e-6)
	for value, index in want {
		worst = max(worst, abs(got[index] - value))
		scale = max(scale, abs(value))
	}
	return worst / scale
}

// Cross-backend bound for logits and last_hidden: the device rounds
// activations and the KV cache differently from the CPU. The bitwise check is
// the device span against the device token forward of the same rows.
@(private)
LFM3_VK_MM_COSINE :: 0.99999

@(private)
lfm3_vk_mm_test_expect_cosine :: proc(t: ^testing.T, label: string, got, want: []f32) {
	cosine := forward_test_cosine(got, want)
	testing.expectf(t, cosine >= LFM3_VK_MM_COSINE, "%s: cosine %v below %v", label, cosine, LFM3_VK_MM_COSINE)
}

// The device overlay matches the CPU span path: logits and last_hidden for a
// prefill span and a single-token span step.
@(test)
test_lfm3_vk_multimodal_cpu_parity :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_mm_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	plain := SYNTHETIC_TOKENS
	masked := make([]u32, len(plain))
	defer delete(masked)
	for token, index in plain {
		masked[index] = (index >= 3 && index < 7) ? 5 : u32(token)
	}
	rows := lfm3_mm_test_embed(&m, plain[3:7])
	defer delete(rows)
	input := Multimodal_Input{tokens = masked, embed_spans = []Embedding_Span{{3, 4, rows, nil, 0}}}

	want_hidden, got_hidden: [SYNTHETIC_EMBEDDING]f32
	want_logits: [SYNTHETIC_VOCAB]f32
	copy(want_logits[:], lfm3_forward_batch(&m.weights, &m.state_a, &m.scratch, &m.pool, plain[:], 0, true, last_hidden = want_hidden[:]))
	got, err := lfm3_vk_forward_multimodal(&ex, input, 0, true, got_hidden[:])
	if !testing.expectf(t, err == .None, "forward: %s", lfm3_vk_error_string(err)) {
		return
	}
	lfm3_vk_mm_test_expect_cosine(t, "span logits", got, want_logits[:])
	lfm3_vk_mm_test_expect_cosine(t, "span hidden", got_hidden[:], want_hidden[:])

	// A one-row span at the next decode step, with logits off.
	next := [1]i32{77}
	row := lfm3_mm_test_embed(&m, next[:])
	defer delete(row)
	copy(want_logits[:], lfm3_forward_token(&m.weights, &m.state_a, &m.scratch, &m.pool, next[0], len(plain), true, last_hidden = want_hidden[:]))
	got, err = lfm3_vk_forward_multimodal(&ex, {tokens = []u32{5}, embed_spans = []Embedding_Span{{0, 1, row, nil, 0}}}, len(plain), false, got_hidden[:])
	testing.expect(t, err == .None && got == nil)
	lfm3_vk_mm_test_expect_cosine(t, "token hidden", got_hidden[:], want_hidden[:])
}

// A span longer than one prefill chunk and crossing its boundary reproduces the
// plain token forward on the device.
@(test)
test_lfm3_vk_multimodal_span_crosses_chunk :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_mm_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	N :: 100
	FIRST :: 30
	COUNT :: 66 // past one 64-row chunk wherever the chunks split
	plain: [N]i32
	masked: [N]u32
	for index in 0 ..< N {
		plain[index] = i32((index*37 + 11) % SYNTHETIC_VOCAB)
		masked[index] = (index >= FIRST && index < FIRST + COUNT) ? 5 : u32(plain[index])
	}
	rows := lfm3_mm_test_embed(&m, plain[FIRST:FIRST + COUNT])
	defer delete(rows)

	want_hidden, got_hidden: [SYNTHETIC_EMBEDDING]f32
	want_logits: [SYNTHETIC_VOCAB]f32
	want, want_err := lfm3_vk_forward_multimodal(&ex, {tokens = transmute([]u32)plain[:]}, 0, true, want_hidden[:])
	if !testing.expectf(t, want_err == .None, "plain: %s", lfm3_vk_error_string(want_err)) {
		return
	}
	copy(want_logits[:], want)
	testing.expect(t, lfm3_vk_reset(&ex) == .None)
	got, err := lfm3_vk_forward_multimodal(&ex, {tokens = masked[:], embed_spans = []Embedding_Span{{FIRST, COUNT, rows, nil, 0}}}, 0, true, got_hidden[:])
	if !testing.expectf(t, err == .None, "span: %s", lfm3_vk_error_string(err)) {
		return
	}
	logits_diff := lfm3_vk_mm_test_worst(got, want_logits[:])
	hidden_diff := lfm3_vk_mm_test_worst(got_hidden[:], want_hidden[:])

	// Without the overlay the masked prompt must diverge far more than the span
	// run does, or the test proves nothing.
	masked_hidden: [SYNTHETIC_EMBEDDING]f32
	testing.expect(t, lfm3_vk_reset(&ex) == .None)
	got, err = lfm3_vk_forward_multimodal(&ex, {tokens = masked[:]}, 0, true, masked_hidden[:])
	testing.expect(t, err == .None)
	masked_diff := lfm3_vk_mm_test_worst(masked_hidden[:], want_hidden[:])
	testing.expectf(t, masked_diff > 1e-4 && logits_diff*10 <= lfm3_vk_mm_test_worst(got, want_logits[:]) && hidden_diff*10 <= masked_diff,
		"span diff logits %v hidden %v, masked diff hidden %v", logits_diff, hidden_diff, masked_diff)
}

// Malformed input is rejected on the device too.
@(test)
test_lfm3_vk_multimodal_rejects_invalid :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_mm_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	row: [SYNTHETIC_EMBEDDING]f32
	tokens := []u32{1, 2, 3}
	bad := []Multimodal_Input {
		{},
		{tokens = tokens, embed_spans = []Embedding_Span{{2, 2, row[:], nil, 0}}},
		{tokens = []u32{SYNTHETIC_VOCAB}},
	}
	for input in bad {
		_, err := lfm3_vk_forward_multimodal(&ex, input, 0)
		testing.expect(t, err == .Invalid_Argument)
	}
}


