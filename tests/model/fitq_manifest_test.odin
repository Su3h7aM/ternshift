package model

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:testing"
import "core:time"
import gguf "../gguf"
import quant "../quant"

@(private)
FITQ_TEST_MAP :: `{"s0.bits":"t.in_signs","w.streams":"t.streams","w.s_row":"t.s_row","w.out_signs":"t.out_signs","b.data":"t.bool"}`

@(private)
fitq_test_sign_rec :: proc(n, block: int) -> string {
	return fmt.tprintf(`"s0":{{"kind":"signs","n":%d,"block":%d,"shape":[%d],"parts":{{"bits":"s0.bits"}}}}`, n, block, n)
}

@(private)
fitq_test_pack_fields :: proc(rot_in, rot_out: string, unit: string, sign_in: string) -> string {
	si := sign_in
	if si != "null" && si != "" {
		si = fmt.tprintf(`"%s"`, sign_in)
	} else if si == "" {
		si = `null`
	}
	return fmt.tprintf(`"raw.w":{{"kind":"packed","code":"fq4","shape":[32,64],"unit":%s,"rot_in":%s,"rot_out":%s,"sign_in":%s,"parts":{{"streams":"w.streams","s_row":"w.s_row","out_signs":"w.out_signs"}}}}`, unit, rot_in, rot_out, si)
}

@(private)
fitq_test_write_gguf :: proc(t: ^testing.T, manifest, tag: string) -> (file: ^gguf.File, path: string) {
	tmp_dir, _ := os.temp_dir(context.temp_allocator)
	name := fmt.tprintf("ternshift_fitq_manifest_%d_%s.gguf", time.to_unix_nanoseconds(time.now()), tag)
	path, _ = filepath.join({tmp_dir, name}, context.temp_allocator)

	spec := quant.FITQ_SPECS[.FQ4]
	words := (32 / 16) * (64 / 16) * spec.words_per_tile
	d_in := []u64{4}
	d_out := []u64{2}
	d_srow := []u64{32}
	d_streams := []u64{u64(words)}
	d_bool := []u64{16}
	tensors := []gguf.Write_Tensor{
		{name = "t.in_signs", dims = d_in, type = .I32, nbytes = 16},
		{name = "t.streams", dims = d_streams, type = .I32, nbytes = u64(words * 4)},
		{name = "t.s_row", dims = d_srow, type = .F32, nbytes = 128},
		{name = "t.out_signs", dims = d_out, type = .I32, nbytes = 8},
		{name = "t.bool", dims = d_bool, type = .I8, nbytes = 16},
	}
	kvs := []gguf.Write_KV{
		{key = "fitq.manifest", value = manifest},
		{key = "fitq.tensor_map", value = FITQ_TEST_MAP},
	}
	w, w_err := gguf.writer_begin(path, kvs, tensors, 32, context.temp_allocator)
	testing.expect_value(t, w_err, gguf.Error.None)
	for tens in tensors {
		buf := make([]u8, tens.nbytes, context.temp_allocator)
		if tens.type == .F32 {
			for i in 0 ..< tens.nbytes / 4 {
				copy(buf[i*4:(i+1)*4], ([]u8){0x00, 0x00, 0x80, 0x3F})
			}
		} else if tens.name == "t.in_signs" {
			buf[0] = 0xA5
			buf[1] = 0x5A
		} else if tens.name == "t.out_signs" {
			buf[0] = 0xFF
			buf[1] = 0x00
			buf[2] = 0xAA
			buf[3] = 0x55
		}
		testing.expect_value(t, gguf.writer_seek_pad(&w, tens.offset), gguf.Error.None)
		testing.expect_value(t, gguf.writer_write_bytes(&w, buf), gguf.Error.None)
	}
	testing.expect_value(t, gguf.writer_finish(&w), gguf.Error.None)

	opened, o_err := gguf.open(path, .Mmap, context.allocator)
	testing.expect_value(t, o_err, gguf.Error.None)
	return opened, path
}

@(private)
fitq_test_build_err :: proc(t: ^testing.T, meta_json, tensors_json, tag: string) -> Fitq_Index_Error {
	manifest := fmt.tprintf(`{{"format":"FITQ","version":2,"tile_order":"input_major","meta":%s,"tensors":{{%s}}}}`, meta_json, tensors_json)
	file, path := fitq_test_write_gguf(t, manifest, tag)
	defer os.remove(path)
	defer gguf.close(file)
	idx, err := fitq_index_build(file, context.allocator)
	if err == .None {
		fitq_index_destroy(&idx)
	}
	return err
}

@(test)
test_fitq_index_a8_block_size_modes :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	tensors := strings.join([]string{fitq_test_sign_rec(64, 32), fitq_test_pack_fields("32", "32", "0.25", "s0")}, ",", context.temp_allocator)

	for val, i in ([]string{`null`, `64`, `16`, `256`}) {
		meta := strings.concatenate([]string{`{"a8_block_size":`, val, `}`}, context.temp_allocator)
		idx, err := fitq_test_index_one(t, meta, tensors)
		if testing.expectf(t, err == .None, "a8_block_size=%s gave %v", val, err) {
			wants := [4]int{quant.FITQ_A8_WHOLE_TOKEN, 64, 16, 256}
			want := wants[i]
			testing.expect_value(t, idx.a8_block_size, want)
			fitq_index_destroy(&idx)
		}
	}
	def_idx, def_err := fitq_test_index_one(t, `{}`, tensors)
	testing.expect_value(t, def_err, Fitq_Index_Error.None)
	if def_err == .None {
		testing.expect_value(t, def_idx.a8_block_size, 128)
		fitq_index_destroy(&def_idx)
	}

	for bad, i in ([]string{`128.0`, `64.5`, `0`, `8`, `24`, `-16`, `true`, `"128"`, `{}`}) {
		meta := strings.concatenate([]string{`{"a8_block_size":`, bad, `}`}, context.temp_allocator)
		err := fitq_test_build_err(t, meta, tensors, fmt.tprintf("badbs%d", i))
		testing.expectf(t, err == .Invalid_Manifest, "a8_block_size=%s gave %v", bad, err)
	}
}

@(private)
fitq_test_index_one :: proc(t: ^testing.T, meta_json, tensors_json: string) -> (Fitq_Index, Fitq_Index_Error) {
	manifest := fmt.tprintf(`{{"format":"FITQ","version":2,"tile_order":"input_major","meta":%s,"tensors":{{%s}}}}`, meta_json, tensors_json)
	file, path := fitq_test_write_gguf(t, manifest, "valid")
	defer os.remove(path)
	defer gguf.close(file)
	return fitq_index_build(file, context.allocator)
}

@(test)
test_fitq_index_strict_manifest_rules :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	sign := fitq_test_sign_rec(64, 32)
	pack := fitq_test_pack_fields("32", "32", "0.25", "s0")
	base_tensors := strings.join([]string{sign, pack}, ",", context.temp_allocator)

	// Valid baseline builds cleanly.
	base_idx, base_err := fitq_test_index_one(t, `{}`, base_tensors)
	testing.expect_value(t, base_err, Fitq_Index_Error.None)
	if base_err == .None {
		fitq_index_destroy(&base_idx)
	}

	// Unknown kinds (including packedrow) are refused without any GGUF part present.
	for rec, i in ([]string{
		`"raw.row":{"kind":"packedrow","code":"fq4","shape":[32,64],"unit":0.25,"parts":{"streams":"w.streams","scale":"w.s_row"}}`,
		`"raw.odd":{"kind":"unknown_kind","shape":[32,64],"parts":{}}`,
	}) {
		err := fitq_test_build_err(t, `{}`, rec, fmt.tprintf("kind%d", i))
		testing.expectf(t, err == .Invalid_Manifest, "kind case %d gave %v", i, err)
	}
	for feat, i in ([]string{`["exact_block_float"]`, `["future_feature"]`, `"exact_block_float"`}) {
		meta := strings.concatenate([]string{`{"required_features":`, feat, `}`}, context.temp_allocator)
		err := fitq_test_build_err(t, meta, base_tensors, fmt.tprintf("feat%d", i))
		testing.expectf(t, err == .Invalid_Manifest, "required_features=%s gave %v", feat, err)
	}

	// Invalid rotation, unit and sign references.
	packs := [][2]string{
		{"rot_non_pow2", fitq_test_pack_fields("24", "32", "0.25", "s0")},
		{"rot_float", fitq_test_pack_fields("32.0", "32", "0.25", "s0")},
		{"rot_not_divisor", `"raw.w":{"kind":"packed","code":"fq4","shape":[32,48],"unit":0.25,"rot_in":32,"rot_out":32,"sign_in":"s0","parts":{"streams":"w.streams","s_row":"w.s_row","out_signs":"w.out_signs"}}`},
		{"rot1_with_sign", fitq_test_pack_fields("1", "32", "0.25", "s0")},
		{"unit_zero", fitq_test_pack_fields("32", "32", "0", "s0")},
		{"unit_negative", fitq_test_pack_fields("32", "32", "-0.25", "s0")},
	}
	for c in packs {
		err := fitq_test_build_err(t, `{}`, strings.join([]string{sign, c[1]}, ",", context.temp_allocator), c[0])
		testing.expectf(t, err == .Invalid_Manifest, "%s gave %v", c[0], err)
	}
	// rot_in > 1 without a sign_in key at all.
	no_si := `"raw.w":{"kind":"packed","code":"fq4","shape":[32,64],"unit":0.25,"rot_in":32,"rot_out":32,"parts":{"streams":"w.streams","s_row":"w.s_row","out_signs":"w.out_signs"}}`
	testing.expect_value(t, fitq_test_build_err(t, `{}`, strings.join([]string{sign, no_si}, ",", context.temp_allocator), "nosign"), Fitq_Index_Error.Invalid_Manifest)

	// Dangling sign_in key is refused (no silent -1 index).
	dangling := fitq_test_pack_fields("32", "32", "0.25", "missing.signs")
	testing.expect_value(t, fitq_test_build_err(t, `{}`, strings.join([]string{sign, dangling}, ",", context.temp_allocator), "dangling"), Fitq_Index_Error.Invalid_Manifest)
	// sign_in pointing to a non-signs record is refused.
	self_sign := fitq_test_pack_fields("32", "32", "0.25", "raw.w")
	testing.expect_value(t, fitq_test_build_err(t, `{}`, strings.join([]string{sign, self_sign}, ",", context.temp_allocator), "selfsign"), Fitq_Index_Error.Invalid_Manifest)
	// Sign length or block mismatch is refused.
	testing.expect_value(t, fitq_test_build_err(t, `{}`, strings.join([]string{fitq_test_sign_rec(32, 32), pack}, ",", context.temp_allocator), "wrongn"), Fitq_Index_Error.Invalid_Manifest)
	testing.expect_value(t, fitq_test_build_err(t, `{}`, strings.join([]string{fitq_test_sign_rec(64, 16), pack}, ",", context.temp_allocator), "wrongblock"), Fitq_Index_Error.Invalid_Manifest)
}

@(test)
test_fitq_index_rejects_bad_payload_values :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	sign := fitq_test_sign_rec(64, 32)
	pack := fitq_test_pack_fields("32", "32", "0.25", "s0")
	bool_rec := `"b0":{"kind":"exact","dtype":"BOOL","shape":[16],"parts":{"data":"b.data"}}`
	tensors := strings.join([]string{sign, pack, bool_rec}, ",", context.temp_allocator)
	spec := quant.FITQ_SPECS[.FQ4]
	words := (32 / 16) * (64 / 16) * spec.words_per_tile

	// Mode 0 is the valid control; modes 1..4 mutate one rule each.
	for mode in 0 ..< 5 {
		tmp_dir, _ := os.temp_dir(context.temp_allocator)
		path, _ := filepath.join({tmp_dir, fmt.tprintf("ternshift_fitq_vals_%d_%d.gguf", time.to_unix_nanoseconds(time.now()), mode)}, context.temp_allocator)
		d_in := []u64{4}
		d_out := []u64{2}
		d_srow := []u64{32}
		d_streams := []u64{u64(words)}
		d_bool := []u64{16}
		wt := []gguf.Write_Tensor{
			{name = "t.in_signs", dims = d_in, type = .I32, nbytes = 16},
			{name = "t.streams", dims = d_streams, type = .I32, nbytes = u64(words * 4)},
			{name = "t.s_row", dims = d_srow, type = .F32, nbytes = 128},
			{name = "t.out_signs", dims = d_out, type = .I32, nbytes = 8},
			{name = "t.bool", dims = d_bool, type = .I8, nbytes = 16},
		}
		kvs := []gguf.Write_KV{{key = "fitq.manifest", value = fmt.tprintf(`{{"format":"FITQ","version":2,"tile_order":"input_major","meta":{{}},"tensors":{{%s}}}}`, tensors)}, {key = "fitq.tensor_map", value = FITQ_TEST_MAP}}
		w, w_err := gguf.writer_begin(path, kvs, wt, 32, context.temp_allocator)
		testing.expect_value(t, w_err, gguf.Error.None)
		for tens in wt {
			buf := make([]u8, tens.nbytes, context.temp_allocator)
			if tens.type == .F32 {
				for i in 0 ..< tens.nbytes / 4 {
					copy(buf[i*4:(i+1)*4], ([]u8){0x00, 0x00, 0x80, 0x3F})
				}
				if mode == 1 {
					buf[0], buf[1], buf[2], buf[3] = 0, 0, 0, 0 // zero s_row
				} else if mode == 2 {
					buf[0], buf[1], buf[2], buf[3] = 0, 0, 0xC0, 0x7F // NaN s_row
				}
			} else if tens.name == "t.in_signs" {
				buf[0] = 0xA5
				if mode == 3 {
					buf[9] = 0x01 // non-zero padding beyond 64 bits
				}
			} else if tens.name == "t.bool" && mode == 4 {
				buf[3] = 2 // invalid BOOL byte
			}
			testing.expect_value(t, gguf.writer_seek_pad(&w, tens.offset), gguf.Error.None)
			testing.expect_value(t, gguf.writer_write_bytes(&w, buf), gguf.Error.None)
		}
		testing.expect_value(t, gguf.writer_finish(&w), gguf.Error.None)
		file, o_err := gguf.open(path, .Mmap, context.allocator)
		testing.expect_value(t, o_err, gguf.Error.None)
		idx, err := fitq_index_build(file, context.allocator)
		if err == .None {
			fitq_index_destroy(&idx)
		}
		gguf.close(file)
		os.remove(path)
		if mode == 0 {
			testing.expect_value(t, err, Fitq_Index_Error.None)
		} else {
			testing.expectf(t, err == .Invalid_Manifest, "payload mode %d gave %v", mode, err)
		}
	}
}
