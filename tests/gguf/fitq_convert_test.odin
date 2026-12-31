package gguf

import "core:fmt"
import "core:os"
import "core:path/filepath"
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

	manifest := `{"format":"FITQ","version":2,"tile_order":"input_major","meta":{"a8_block_size":128,"shards":[{"file":"model-00001-of-00001.safetensors"}]},"tensors":{}}`
	manifest_path, _ := filepath.join([]string{dir, "fitq_manifest.json"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(manifest_path, transmute([]u8)manifest) == nil)

	config := `{"model_type":"qwen4_moe","text_config":{"num_hidden_layers":1,"hidden_size":16,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":16,"rms_norm_eps":1e-6}}`
	config_path, _ := filepath.join([]string{dir, "config.json"}, context.temp_allocator)
	testing.expect(t, os.write_entire_file_from_bytes(config_path, transmute([]u8)config) == nil)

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
	testing.expect(t, has_arch && arch == "qwen4_moe")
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
