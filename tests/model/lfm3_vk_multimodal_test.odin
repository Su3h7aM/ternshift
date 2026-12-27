package model

import "core:fmt"
import "core:mem/virtual"
import "core:slice"
import "core:testing"
import cpu "../cpu"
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

// lfm3_mm_test_embed decodes the token embedding rows of `tokens` into one span.
@(private)
lfm3_mm_test_embed :: proc(m: ^Synthetic_Model, tokens: []i32) -> []f32 {
	rows := make([]f32, len(tokens)*SYNTHETIC_EMBEDDING)
	for token, index in tokens {
		cpu.embed_row(m.weights.token_embd.data, m.weights.token_embd.dtype, int(token), SYNTHETIC_EMBEDDING, rows[index*SYNTHETIC_EMBEDDING:][:SYNTHETIC_EMBEDDING])
	}
	return rows
}
