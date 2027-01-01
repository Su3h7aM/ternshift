package gguf

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:testing"
import "core:time"

@(test)
test_fitq_convert_roundtrip :: proc(t: ^testing.T) {
	dir := fmt.tprintf("/tmp/ternshift-fitq-conv-%d", time.to_unix_nanoseconds(time.now()))
	out_path := fmt.tprintf("%s.gguf", dir)
	defer os.remove_all(dir)
	defer os.remove(out_path)

	if err := os.make_directory(dir); err != nil {
		testing.fail_now(t, "cannot create temp dir")
	}

	// Build a minimal synthetic safetensors shard with FITQ 2.0 tensors + pad.
	streams_data := [20]u32{}
	for &w, i in streams_data {
		w = u32(0x10203000 + i)
	}
	s_row_data := [16]f32{}
	for &v, i in s_row_data {
		v = f32(i + 1) * 0.25
	}
	signs_data := [1]u32{0xA5A55A5A}
	q_data := [32]u8{}
	for &v, i in q_data {
		v = u8(i * 7)
	}
	scales_data := [2]u16{0x3C00, 0x4000}
	norm_data := [4]u16{0x3F80, 0x3F80, 0x3F80, 0x3F80}
	pad_data := [8]u8{}

	off0 := 0
	off1 := off0 + size_of(streams_data)
	off2 := off1 + size_of(s_row_data)
	off3 := off2 + size_of(signs_data)
	off4 := off3 + size_of(q_data)
	off5 := off4 + size_of(scales_data)
	off6 := off5 + size_of(norm_data)
	off7 := off6 + size_of(pad_data)

	header := fmt.tprintf(
		`{{"model.language_model.layers.0.self_attn.q_proj.weight.streams":{{"dtype":"U32","shape":[1,1,20],"data_offsets":[%d,%d]}},"model.language_model.layers.0.self_attn.q_proj.weight.s_row":{{"dtype":"F32","shape":[16],"data_offsets":[%d,%d]}},"L0.in.self_attn.q_proj.signs":{{"dtype":"U32","shape":[1],"data_offsets":[%d,%d]}},"model.language_model.embed_tokens.weight.q":{{"dtype":"U8","shape":[2,16],"data_offsets":[%d,%d]}},"model.language_model.embed_tokens.weight.scales":{{"dtype":"F16","shape":[2],"data_offsets":[%d,%d]}},"model.language_model.norm.weight":{{"dtype":"BF16","shape":[4],"data_offsets":[%d,%d]}},"__fitq_pad_0":{{"dtype":"U8","shape":[8],"data_offsets":[%d,%d]}}}}`,
		off0, off1,
		off1, off2,
		off2, off3,
		off3, off4,
		off4, off5,
		off5, off6,
		off6, off7,
	)

	shard_path, _ := filepath.join([]string{dir, "model-00001-of-00001.safetensors"}, context.temp_allocator)
	sf, sf_err := os.open(shard_path, {.Write, .Create, .Trunc}, os.Permissions_Default_File)
	testing.expect(t, sf_err == nil)
	hlen := u64(len(header))
	hlen_buf: [8]u8
	for i in 0 ..< 8 {
		hlen_buf[i] = u8(hlen >> uint(i * 8))
	}
	os.write(sf, hlen_buf[:])
	os.write(sf, transmute([]u8)header)
	os.write(sf, slice_to_bytes_test(streams_data[:]))
	os.write(sf, slice_to_bytes_test(s_row_data[:]))
	os.write(sf, slice_to_bytes_test(signs_data[:]))
	os.write(sf, q_data[:])
	os.write(sf, slice_to_bytes_test(scales_data[:]))
	os.write(sf, slice_to_bytes_test(norm_data[:]))
	os.write(sf, pad_data[:])
	os.close(sf)

	manifest := `{"format":"FITQ","version":2,"tile_order":"input_major","meta":{"a8_block_size":128,"partial":null,"names":{"embedding":"model.language_model.embed_tokens.weight","experts":"mlp.experts","head":"lm_head.weight","layers":"model.language_model.layers."},"shards":[{"file":"model-00001-of-00001.safetensors"}]},"tensors":{"model.language_model.embed_tokens.weight":{"kind":"plain8","layer":0}}}`
	manifest_path, _ := filepath.join([]string{dir, "fitq_manifest.json"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(manifest_path, transmute([]u8)manifest) == nil)

	config := `{"model_type":"qwen4_moe","image_token_id":5,"text_config":{"model_type":"qwen4_moe_text","num_hidden_layers":2,"mtp_num_hidden_layers":1,"max_position_embeddings":128,"hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":1000000,"partial_rotary_factor":0.5,"mrope_section":[2,2,0]},"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,"shared_expert_intermediate_size":8,"vocab_size":8,"full_attention_interval":2,"layer_types":["linear_attention","full_attention"],"mtp":{"layer_types":["full_attention"]},"linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":4,"hc_count":4,"hc_lowrank":4,"indexer_n_heads":2,"indexer_head_dim":4,"indexer_budget":16,"indexer_compress_ratio":4,"ngram_size":3,"heads_per_ngram":2,"ple_conv_kernel_size":4,"ple_embed_dim":8,"ple_layer_ids":[1],"ngram_vocab_size_base":10,"eos_token_id":4}}`
	config_path, _ := filepath.join([]string{dir, "config.json"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(config_path, transmute([]u8)config) == nil)

	tiktoken := "aA== 0\naQ== 1\naGk= 2\nIQ== 3\n"
	tiktoken_path, _ := filepath.join([]string{dir, "tiktoken.model"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(tiktoken_path, transmute([]u8)tiktoken) == nil)
	tokenizer_config := `{"added_tokens_decoder":{"4":{"content":"<|endoftext|>","special":true},"5":{"content":"<|im_end|>","special":true}},"eos_token":"<|im_end|>","pad_token":"<|endoftext|>","add_bos_token":false,"chat_template":"template"}`
	tokenizer_config_path, _ := filepath.join([]string{dir, "tokenizer_config.json"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(tokenizer_config_path, transmute([]u8)tokenizer_config) == nil)

	res, conv_err := fitq_convert_to_gguf(dir, out_path, Fitq_Convert_Options{alignment = 32})
	testing.expect_value(t, conv_err, Error.None)
	testing.expect_value(t, res.tensor_count, 6)

	file, open_err := open(out_path, .Mmap)
	testing.expect_value(t, open_err, Error.None)
	defer close(file)

	testing.expect_value(t, file.version, u32(3))
	testing.expect_value(t, file.alignment, u64(32))
	testing.expect_value(t, len(file.tensors), 6)

	arch, has_arch := get_string(file, "general.architecture")
	testing.expect(t, has_arch && arch == "qwen4exp")
	block_count, has_block_count := get_u32(file, "qwen4exp.block_count")
	testing.expect(t, has_block_count && block_count == 3)
	attention_kv, has_attention_kv := get_u32(file, "qwen4exp.attention.head_count_kv")
	testing.expect(t, has_attention_kv && attention_kv == 1)
	rope_sections, has_rope_sections := get_i32_array(file, "qwen4exp.rope.dimension_sections")
	testing.expect(t, has_rope_sections && len(rope_sections) == 4)
	if has_rope_sections && len(rope_sections) == 4 {
		testing.expect_value(t, rope_sections[0], i32(2))
		testing.expect_value(t, rope_sections[1], i32(2))
		testing.expect_value(t, rope_sections[2], i32(0))
		testing.expect_value(t, rope_sections[3], i32(0))
	}
	compress_ratios, has_compress := get_i32_array(file, "qwen4exp.attention.compress_ratios")
	testing.expect(t, has_compress && len(compress_ratios) == 3)
	if has_compress && len(compress_ratios) == 3 {
		testing.expect_value(t, compress_ratios[0], i32(0))
		testing.expect_value(t, compress_ratios[1], i32(4))
		testing.expect_value(t, compress_ratios[2], i32(4))
	}
	recurrent, has_recurrent := get_bool_array(file, "qwen4exp.attention.recurrent_layers")
	testing.expect(t, has_recurrent && len(recurrent) == 3)
	if has_recurrent && len(recurrent) == 3 {
		testing.expect(t, recurrent[0] && !recurrent[1] && !recurrent[2])
	}
	ple_layers, has_ple_layers := get_i32_array(file, "qwen4exp.ple.layers")
	testing.expect(t, has_ple_layers && len(ple_layers) == 1 && ple_layers[0] == 0)
	ple_vocab, has_ple_vocab := get_u64_array(file, "qwen4exp.ple.head_vocab_sizes")
	testing.expect(t, has_ple_vocab && len(ple_vocab) == 4)
	if has_ple_vocab && len(ple_vocab) == 4 {
		testing.expect_value(t, ple_vocab[0], u64(11))
		testing.expect_value(t, ple_vocab[1], u64(13))
		testing.expect_value(t, ple_vocab[2], u64(17))
		testing.expect_value(t, ple_vocab[3], u64(19))
	}
	ple_offsets, has_ple_offsets := get_u64_array(file, "qwen4exp.ple.head_offsets")
	testing.expect(t, has_ple_offsets && len(ple_offsets) == 4)
	if has_ple_offsets && len(ple_offsets) == 4 {
		testing.expect_value(t, ple_offsets[0], u64(0))
		testing.expect_value(t, ple_offsets[1], u64(11))
		testing.expect_value(t, ple_offsets[2], u64(24))
		testing.expect_value(t, ple_offsets[3], u64(41))
	}
	multipliers, has_multipliers := get_u64_array(file, "qwen4exp.ple.layer_multipliers")
	testing.expect(t, has_multipliers && len(multipliers) == 3)
	if has_multipliers && len(multipliers) == 3 {
		testing.expect_value(t, multipliers[0], u64(1121187866477644397))
		testing.expect_value(t, multipliers[1], u64(539857774922714049))
		testing.expect_value(t, multipliers[2], u64(920005241945014393))
	}
	u8_encoding, has_u8_encoding := get_string(file, "fitq.u8_encoding")
	testing.expect(t, has_u8_encoding && u8_encoding == "offset_binary_u8_minus_128")

	tok_model, has_tok_model := get_string(file, "tokenizer.ggml.model")
	testing.expect(t, has_tok_model && tok_model == "gpt2")
	tok_pre, has_tok_pre := get_string(file, "tokenizer.ggml.pre")
	testing.expect(t, has_tok_pre && tok_pre == "qwen4")
	tokens, has_tokens := get_string_array(file, "tokenizer.ggml.tokens")
	token_types, has_token_types := get_i32_array(file, "tokenizer.ggml.token_type")
	merges, has_merges := get_string_array(file, "tokenizer.ggml.merges")
	testing.expect(t, has_tokens && len(tokens) == 8)
	testing.expect(t, has_token_types && len(token_types) == 8)
	testing.expect(t, has_merges && len(merges) == 1 && merges[0] == "h i")
	if has_tokens && len(tokens) == 8 {
		testing.expect_value(t, tokens[0], "h")
		testing.expect_value(t, tokens[1], "i")
		testing.expect_value(t, tokens[2], "hi")
		testing.expect_value(t, tokens[3], "!")
		testing.expect_value(t, tokens[4], "<|endoftext|>")
		testing.expect_value(t, tokens[5], "<|im_end|>")
		testing.expect_value(t, tokens[6], "[PAD6]")
		testing.expect_value(t, tokens[7], "[PAD7]")
	}
	if has_token_types && len(token_types) == 8 {
		testing.expect_value(t, token_types[0], i32(1))
		testing.expect_value(t, token_types[4], i32(3))
		testing.expect_value(t, token_types[6], i32(5))
	}
	eos_id, has_eos := get_u32(file, "tokenizer.ggml.eos_token_id")
	testing.expect(t, has_eos && eos_id == 5)
	padding_id, has_padding := get_u32(file, "tokenizer.ggml.padding_token_id")
	testing.expect(t, has_padding && padding_id == 4)
	add_bos, has_add_bos := get_bool(file, "tokenizer.ggml.add_bos_token")
	add_eos, has_add_eos := get_bool(file, "tokenizer.ggml.add_eos_token")
	testing.expect(t, has_add_bos && !add_bos)
	testing.expect(t, has_add_eos && !add_eos)
	chat_template, has_chat_template := get_string(file, "tokenizer.chat_template")
	testing.expect(t, has_chat_template && chat_template == "template")
	fitq_fmt, has_fmt := get_string(file, "fitq.format")
	testing.expect(t, has_fmt && fitq_fmt == "FITQ")
	fitq_ver, has_ver := get_u32(file, "fitq.version")
	testing.expect(t, has_ver && fitq_ver == 2)
	a8_blk, has_a8 := get_u32(file, "fitq.a8_block_size")
	testing.expect(t, has_a8 && a8_blk == 128)
	_, has_tmap := get_string(file, "fitq.tensor_map")
	testing.expect(t, has_tmap)

	st, found_st := find_tensor(file, "blk.0.self_attn.q_proj.weight.streams")
	testing.expect(t, found_st)
	testing.expect_value(t, st.type, GGML_Type.I32)
	testing.expect_value(t, st.dims[0], u64(20))
	testing.expect_value(t, st.dims[1], u64(1))
	testing.expect_value(t, st.dims[2], u64(1))
	testing.expect(t, st.offset % 32 == 0)
	st_bytes, ok_st := tensor_bytes(file, st)
	testing.expect(t, ok_st && len(st_bytes) == size_of(streams_data))
	expect_bytes_equal(t, st_bytes, slice_to_bytes_test(streams_data[:]))

	sgn, found_sgn := find_tensor(file, "blk.0.self_attn.q_proj.in_signs")
	testing.expect(t, found_sgn)
	sgn_bytes, ok_sgn := tensor_bytes(file, sgn)
	testing.expect(t, ok_sgn)
	expect_bytes_equal(t, sgn_bytes, slice_to_bytes_test(signs_data[:]))

	emb, found_emb := find_tensor(file, "token_embd.weight.q")
	testing.expect(t, found_emb)
	testing.expect_value(t, emb.dims[0], u64(16))
	testing.expect_value(t, emb.dims[1], u64(2))
	emb_bytes, ok_emb := tensor_bytes(file, emb)
	testing.expect(t, ok_emb)
	expect_bytes_equal(t, emb_bytes, q_data[:])

	_, found_pad := find_tensor(file, "__fitq_pad_0")
	testing.expect(t, !found_pad)
}

@(private = "file")
slice_to_bytes_test :: proc(s: []$T) -> []u8 {
	return (transmute([^]u8)raw_data(s))[:len(s) * size_of(T)]
}

@(private = "file")
expect_bytes_equal :: proc(t: ^testing.T, got, want: []u8) {
	testing.expect_value(t, len(got), len(want))
	for i in 0 ..< min(len(got), len(want)) {
		if got[i] != want[i] {
			testing.fail_now(t, "tensor payload mismatch")
		}
	}
}

@(test)
test_fitq_manifest_validate_strict_fields :: proc(t: ^testing.T) {
	base_meta := `"names":{"embedding":"e","experts":"x","head":"h","layers":"l"},"partial":null`
	base_tensors := `"w":{"kind":"packed","code":"fq4"}`
	for a8, i in ([]string{"", `,"a8_block_size":null`, `,"a8_block_size":64`}) {
		js := strings.concatenate([]string{`{"meta":{`, base_meta, a8, `},"tensors":{`, base_tensors, `}}`}, context.temp_allocator)
		val, err := json.parse(transmute([]u8)js, .JSON, true, context.temp_allocator)
		testing.expect_value(t, err, json.Error.None)
		if err != nil {
			continue
		}
		_, _, m_err := fitq_manifest_validate(val.(json.Object))
		testing.expectf(t, m_err == .None, "valid case %d gave %v", i, m_err)
		json.destroy_value(val, context.temp_allocator)
	}

	bad_manifests := []string{
		strings.concatenate([]string{`{"meta":{`, base_meta, `,"a8_block_size":128.5},"tensors":{`, base_tensors, `}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `,"a8_block_size":0},"tensors":{`, base_tensors, `}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `,"a8_block_size":24},"tensors":{`, base_tensors, `}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `,"a8_block_size":true},"tensors":{`, base_tensors, `}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `,"optional_extensions":[]},"tensors":{`, base_tensors, `}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `},"tensors":{"w":{"kind":"packedrow"}}}`}, context.temp_allocator),
		strings.concatenate([]string{`{"meta":{`, base_meta, `},"tensors":{"w":{"kind":"weird"}}}`}, context.temp_allocator),
	}
	for bad in bad_manifests {
		val, err := json.parse(transmute([]u8)bad, .JSON, true, context.temp_allocator)
		testing.expect_value(t, err, json.Error.None)
		if err != nil {
			continue
		}
		_, _, m_err := fitq_manifest_validate(val.(json.Object))
		testing.expectf(t, m_err == .Invalid_Argument, "bad manifest must fail: %s (got %v)", bad, m_err)
		json.destroy_value(val, context.temp_allocator)
	}
}
