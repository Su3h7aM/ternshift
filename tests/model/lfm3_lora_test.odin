package model

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"
import gguf "../gguf"

// LFM3 dense LoRA coverage. The inventory matches llama.cpp `lfm3.cpp`:
// global explicit `output.weight` and, per layer, attention `attn_q/k/v`,
// `attn_gate` and `attn_output`, FFN `ffn_gate/up/down`, and ShortConv
// `shortconv.in_proj/out_proj`. A fused `blk.N.attn_qkv.weight` base is split
// into Q, K and V row slices in llama.cpp order; adapter targets remain the
// canonical per-projection names. Embeddings, norms, biases, ShortConv kernel,
// router and non-existent dense `ffn_gate_up` stay unsupported.

@(private)
LFM3_LORA_EMB :: 4

@(private)
LFM3_LORA_HEADS :: 4

@(private)
LFM3_LORA_HEAD_DIM :: 2

@(private)
LFM3_LORA_KV_HEADS :: 2

@(private)
LFM3_LORA_FF :: 8

@(private)
LFM3_LORA_VOCAB :: 8

@(private)
LFM3_LORA_LAYERS :: 2

@(private)
LFM3_LORA_L_CACHE :: 3

@(private)
LFM3_LORA_Q_ROWS :: LFM3_LORA_HEADS * LFM3_LORA_HEAD_DIM

@(private)
LFM3_LORA_KV_ROWS :: LFM3_LORA_KV_HEADS * LFM3_LORA_HEAD_DIM

@(private)
LFM3_LORA_FUSED_ROWS :: LFM3_LORA_Q_ROWS + 2 * LFM3_LORA_KV_ROWS

@(private)
LFM3_LoRA_Tensor_Spec :: struct {
	name:    string,
	dims:    [2]u64,
	n_dims:  int,
	kind:    gguf.GGML_Type,
	payload: []u8,
}

@(private)
lfm3_lora_ltw_kv_i32 :: proc(w: ^Lora_Test_Writer, key: string, value: i32) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.I32))
	ltw_u32(w, cast(u32)value)
}

@(private)
lfm3_lora_ltw_kv_i32_array :: proc(w: ^Lora_Test_Writer, key: string, values: []i32) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.Array))
	ltw_u32(w, u32(gguf.Value_Type.I32))
	ltw_u64(w, u64(len(values)))
	for value in values {
		ltw_u32(w, cast(u32)value)
	}
}

@(private)
lfm3_lora_ltw_kv_bool_array :: proc(w: ^Lora_Test_Writer, key: string, values: []bool) {
	ltw_string(w, key)
	ltw_u32(w, u32(gguf.Value_Type.Array))
	ltw_u32(w, u32(gguf.Value_Type.Bool))
	ltw_u64(w, u64(len(values)))
	for value in values {
		ltw_bytes(w, []u8{value ? 1 : 0})
	}
}

@(private)
lfm3_lora_f32_payload :: proc(count: int, salt: f32 = 0) -> []u8 {
	values := make([]f32, count, context.temp_allocator)
	for index in 0 ..< count {
		values[index] = salt + f32(index%13)*0.25
	}
	return lora_test_f32_payload(values)
}

@(private)
lfm3_lora_meta :: proc(w: ^Lora_Test_Writer) {
	ltw_kv_string(w, "general.architecture", "lfm3")
	lfm3_lora_ltw_kv_i32(w, "lfm3.block_count", LFM3_LORA_LAYERS)
	lfm3_lora_ltw_kv_i32(w, "lfm3.context_length", 64)
	lfm3_lora_ltw_kv_i32(w, "lfm3.embedding_length", LFM3_LORA_EMB)
	lfm3_lora_ltw_kv_i32(w, "lfm3.feed_forward_length", LFM3_LORA_FF)
	lfm3_lora_ltw_kv_i32(w, "lfm3.attention.head_count", LFM3_LORA_HEADS)
	lfm3_lora_ltw_kv_i32(w, "lfm3.attention.key_length", LFM3_LORA_HEAD_DIM)
	lfm3_lora_ltw_kv_i32(w, "lfm3.attention.value_length", LFM3_LORA_HEAD_DIM)
	lfm3_lora_ltw_kv_i32(w, "lfm3.rope.dimension_count", LFM3_LORA_HEAD_DIM)
	lfm3_lora_ltw_kv_i32(w, "lfm3.attention.sliding_window", 4)
	lfm3_lora_ltw_kv_i32(w, "lfm3.shortconv.l_cache", LFM3_LORA_L_CACHE)
	ltw_kv_f32(w, "lfm3.rope.freq_base", 1.0e6)
	ltw_kv_f32(w, "lfm3.rope.freq_base_swa", 1.0e4)
	ltw_kv_f32(w, "lfm3.attention.layer_norm_rms_epsilon", 1.0e-5)
	lfm3_lora_ltw_kv_i32_array(w, "lfm3.attention.head_count_kv", []i32{LFM3_LORA_KV_HEADS, 0})
	lfm3_lora_ltw_kv_bool_array(w, "lfm3.attention.sliding_window_pattern", []bool{false, false})
}

@(private)
lfm3_lora_write_base_file :: proc(
	t: ^testing.T,
	dir, file_name: string,
	specs: []LFM3_LoRA_Tensor_Spec,
	include_meta := true,
) -> string {
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(specs)))
	ltw_u64(&w, include_meta ? 16 : 1)
	if include_meta {
		lfm3_lora_meta(&w)
	} else {
		ltw_kv_string(&w, "general.architecture", "lfm3")
	}
	offsets := make([]u64, len(specs), context.temp_allocator)
	cursor: u64 = 0
	for spec, index in specs {
		offsets[index] = cursor
		cursor = (cursor + u64(len(spec.payload)) + 31) & ~u64(31)
	}
	for &spec, index in specs {
		ltw_tensor(&w, spec.name, spec.dims[:spec.n_dims], spec.kind, offsets[index])
	}
	ltw_pad(&w, 32)
	written: u64 = 0
	for &spec, index in specs {
		for written < offsets[index] {
			append(&w.data, 0)
			written += 1
		}
		ltw_bytes(&w, spec.payload)
		written += u64(len(spec.payload))
	}
	path, ok := lora_test_write_file(t, dir, file_name, w.data[:])
	if !ok {
		return ""
	}
	return path
}

@(private)
lfm3_lora_matrix_spec :: proc(name: string, cols, rows: int, salt: f32 = 0, n_dims := 2) -> LFM3_LoRA_Tensor_Spec {
	count := cols * rows
	if n_dims == 1 {
		count = cols
	}
	return LFM3_LoRA_Tensor_Spec {
		name    = name,
		dims    = {u64(cols), u64(rows)},
		n_dims  = n_dims,
		kind    = .F32,
		payload = lfm3_lora_f32_payload(count, salt),
	}
}

// lfm3_lora_tiny_model_specs builds a loadable two-layer LFM3 model: layer 0
// attention and layer 1 ShortConv. With `fused_qkv` it stores one
// `blk.0.attn_qkv.weight`; otherwise it stores separate Q/K/V matrices.
@(private)
lfm3_lora_tiny_model_specs :: proc(
	fused_qkv: bool,
	explicit_output: bool,
) -> [dynamic]LFM3_LoRA_Tensor_Spec {
	specs := make([dynamic]LFM3_LoRA_Tensor_Spec, 0, 32, context.temp_allocator)
	emb := LFM3_LORA_EMB
	ff := LFM3_LORA_FF
	append(&specs, lfm3_lora_matrix_spec("token_embd.weight", emb, LFM3_LORA_VOCAB, 1))
	append(&specs, lfm3_lora_matrix_spec("output_norm.weight", emb, 1, 2, 1))
	if explicit_output {
		append(&specs, lfm3_lora_matrix_spec("output.weight", emb, LFM3_LORA_VOCAB, 3))
	}
	for layer in 0 ..< LFM3_LORA_LAYERS {
		prefix := fmt.tprintf("blk.%d.", layer)
		append(&specs, lfm3_lora_matrix_spec(strings.concatenate({prefix, "attn_norm.weight"}, context.temp_allocator), emb, 1, 4, 1))
		append(&specs, lfm3_lora_matrix_spec(strings.concatenate({prefix, "ffn_norm.weight"}, context.temp_allocator), emb, 1, 5, 1))
		append(&specs, lfm3_lora_matrix_spec(strings.concatenate({prefix, "ffn_gate.weight"}, context.temp_allocator), emb, ff, 6))
		append(&specs, lfm3_lora_matrix_spec(strings.concatenate({prefix, "ffn_up.weight"}, context.temp_allocator), emb, ff, 7))
		append(&specs, lfm3_lora_matrix_spec(strings.concatenate({prefix, "ffn_down.weight"}, context.temp_allocator), ff, emb, 8))
		if layer == 0 {
			if fused_qkv {
				append(&specs, lfm3_lora_matrix_spec(
					strings.concatenate({prefix, "attn_qkv.weight"}, context.temp_allocator),
					emb, LFM3_LORA_FUSED_ROWS, 9,
				))
			} else {
				append(&specs, lfm3_lora_matrix_spec(
					strings.concatenate({prefix, "attn_q.weight"}, context.temp_allocator),
					emb, LFM3_LORA_Q_ROWS, 9,
				))
				append(&specs, lfm3_lora_matrix_spec(
					strings.concatenate({prefix, "attn_k.weight"}, context.temp_allocator),
					emb, LFM3_LORA_KV_ROWS, 10,
				))
				append(&specs, lfm3_lora_matrix_spec(
					strings.concatenate({prefix, "attn_v.weight"}, context.temp_allocator),
					emb, LFM3_LORA_KV_ROWS, 11,
				))
			}
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "attn_q_norm.weight"}, context.temp_allocator),
				LFM3_LORA_HEAD_DIM, 1, 12, 1,
			))
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "attn_k_norm.weight"}, context.temp_allocator),
				LFM3_LORA_HEAD_DIM, 1, 13, 1,
			))
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "attn_gate.weight"}, context.temp_allocator),
				emb, LFM3_LORA_HEADS, 14,
			))
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "attn_output.weight"}, context.temp_allocator),
				LFM3_LORA_Q_ROWS, emb, 15,
			))
		} else {
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "shortconv.conv.weight"}, context.temp_allocator),
				LFM3_LORA_L_CACHE, emb, 16,
			))
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "shortconv.in_proj.weight"}, context.temp_allocator),
				emb, 3*emb, 17,
			))
			append(&specs, lfm3_lora_matrix_spec(
				strings.concatenate({prefix, "shortconv.out_proj.weight"}, context.temp_allocator),
				emb, emb, 18,
			))
		}
	}
	return specs
}

@(private)
lfm3_lora_pair_specs :: proc(
	target: string,
	rank, rows, cols: int,
	a_head: []f32,
	b_head: []f32,
) -> []Lora_Test_Tensor {
	a_values := make([]f32, rank*cols, context.temp_allocator)
	for index in 0 ..< len(a_values) {
		a_values[index] = len(a_head) > 0 ? a_head[index%len(a_head)] : 1
	}
	b_values := make([]f32, rows*rank, context.temp_allocator)
	for index in 0 ..< len(b_values) {
		b_values[index] = len(b_head) > 0 ? b_head[index%len(b_head)] : f32(index + 1)
	}
	a_payload := lora_test_f32_payload(a_values)
	b_payload := lora_test_f32_payload(b_values)
	a_dims := make([]u64, 2, context.temp_allocator)
	a_dims[0], a_dims[1] = u64(cols), u64(rank)
	b_dims := make([]u64, 2, context.temp_allocator)
	b_dims[0], b_dims[1] = u64(rank), u64(rows)
	specs := make([]Lora_Test_Tensor, 2, context.temp_allocator)
	specs[0] = Lora_Test_Tensor{
		name    = strings.concatenate({target, ".lora_a"}, context.temp_allocator),
		dims    = a_dims,
		kind    = .F32,
		payload = a_payload,
	}
	specs[1] = Lora_Test_Tensor{
		name    = strings.concatenate({target, ".lora_b"}, context.temp_allocator),
		dims    = b_dims,
		kind    = .F32,
		payload = b_payload,
	}
	return specs
}

@(private)
lfm3_lora_expect_failure :: proc(
	t: ^testing.T,
	dir: string,
	base: ^gguf.File,
	specs: []Lora_Test_Tensor,
	want_target: string,
	want_detail: string,
) {
	path, ok := lora_test_write_adapter_specs(t, dir, "lfm3", 1, specs)
	if !ok {
		return
	}
	adapter, failure := lora_load(path, base, context.temp_allocator)
	testing.expectf(t, adapter == nil, "adapter targeting %q must be rejected", want_target)
	testing.expectf(t, strings.contains(failure, want_target), "failure %q must name target %q", failure, want_target)
	testing.expectf(t, strings.contains(failure, want_detail), "failure %q must mention %q", failure, want_detail)
	if adapter != nil {
		lora_destroy(adapter)
	}
	if failure != "" {
		delete(failure, context.temp_allocator)
	}
}

@(test)
test_lfm3_lora_rejects_invalid_fused_geometry_and_layer_kind :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lfm3-lora-geom-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)

	bad_specs := []LFM3_LoRA_Tensor_Spec{
		lfm3_lora_matrix_spec("blk.0.attn_qkv.weight", LFM3_LORA_EMB, LFM3_LORA_FUSED_ROWS - 1, 1),
	}
	bad_path := lfm3_lora_write_base_file(t, dir, "lfm3-bad-fused.gguf", bad_specs)
	if testing.expect(t, bad_path != "", "bad fused fixture must be written") {
		bad_base, open_err := gguf.open(bad_path, .Mmap, context.temp_allocator)
		if testing.expectf(t, open_err == .None, "open bad fused base: %v", open_err) {
			lfm3_lora_expect_failure(
				t, dir, bad_base,
				lfm3_lora_pair_specs("blk.0.attn_q.weight", 1, LFM3_LORA_Q_ROWS, LFM3_LORA_EMB, nil, nil),
				"blk.0.attn_q.weight", "expected 16x4",
			)
			gguf.close(bad_base)
		}
	}

	rank_one_specs := []LFM3_LoRA_Tensor_Spec{
		lfm3_lora_matrix_spec("blk.0.attn_qkv.weight", LFM3_LORA_FUSED_ROWS, 1, 2, 1),
	}
	rank_one_path := lfm3_lora_write_base_file(t, dir, "lfm3-rank1-fused.gguf", rank_one_specs)
	if testing.expect(t, rank_one_path != "", "rank-1 fused fixture must be written") {
		rank_one_base, open_err := gguf.open(rank_one_path, .Mmap, context.temp_allocator)
		if testing.expectf(t, open_err == .None, "open rank-1 fused base: %v", open_err) {
			lfm3_lora_expect_failure(
				t, dir, rank_one_base,
				lfm3_lora_pair_specs("blk.0.attn_k.weight", 1, LFM3_LORA_KV_ROWS, LFM3_LORA_EMB, nil, nil),
				"blk.0.attn_k.weight", "fused base",
			)
			gguf.close(rank_one_base)
		}
	}

	no_meta_specs := []LFM3_LoRA_Tensor_Spec{
		lfm3_lora_matrix_spec("blk.0.attn_qkv.weight", LFM3_LORA_EMB, LFM3_LORA_FUSED_ROWS, 3),
	}
	no_meta_path := lfm3_lora_write_base_file(t, dir, "lfm3-nometa-fused.gguf", no_meta_specs, false)
	if testing.expect(t, no_meta_path != "", "metadata-less fused fixture must be written") {
		no_meta_base, open_err := gguf.open(no_meta_path, .Mmap, context.temp_allocator)
		if testing.expectf(t, open_err == .None, "open metadata-less fused base: %v", open_err) {
			lfm3_lora_expect_failure(
				t, dir, no_meta_base,
				lfm3_lora_pair_specs("blk.0.attn_v.weight", 1, LFM3_LORA_KV_ROWS, LFM3_LORA_EMB, nil, nil),
				"blk.0.attn_v.weight", "without valid LFM3 metadata",
			)
			gguf.close(no_meta_base)
		}
	}

	// Stray tensors on the wrong layer kind or outside the block count must
	// fail instead of loading a pair that no forward view matches.
	stray_specs := lfm3_lora_tiny_model_specs(true, false)
	append(&stray_specs, lfm3_lora_matrix_spec("blk.1.attn_q.weight", LFM3_LORA_EMB, LFM3_LORA_Q_ROWS, 20))
	append(&stray_specs, lfm3_lora_matrix_spec("blk.0.shortconv.in_proj.weight", LFM3_LORA_EMB, 3*LFM3_LORA_EMB, 21))
	append(&stray_specs, lfm3_lora_matrix_spec("blk.7.attn_q.weight", LFM3_LORA_EMB, LFM3_LORA_Q_ROWS, 22))
	stray_path := lfm3_lora_write_base_file(t, dir, "lfm3-stray.gguf", stray_specs[:])
	if testing.expect(t, stray_path != "", "stray-layer fixture must be written") {
		stray_base, open_err := gguf.open(stray_path, .Mmap, context.temp_allocator)
		if testing.expectf(t, open_err == .None, "open stray-layer base: %v", open_err) {
			lfm3_lora_expect_failure(
				t, dir, stray_base,
				lfm3_lora_pair_specs("blk.1.attn_q.weight", 1, LFM3_LORA_Q_ROWS, LFM3_LORA_EMB, nil, nil),
				"blk.1.attn_q.weight", "does not match an attention layer",
			)
			lfm3_lora_expect_failure(
				t, dir, stray_base,
				lfm3_lora_pair_specs("blk.0.shortconv.in_proj.weight", 1, 3*LFM3_LORA_EMB, LFM3_LORA_EMB, nil, nil),
				"blk.0.shortconv.in_proj.weight", "does not match a ShortConv layer",
			)
			lfm3_lora_expect_failure(
				t, dir, stray_base,
				lfm3_lora_pair_specs("blk.7.attn_q.weight", 1, LFM3_LORA_Q_ROWS, LFM3_LORA_EMB, nil, nil),
				"blk.7.attn_q.weight", "outside the model",
			)
			gguf.close(stray_base)
		}
	}
}
