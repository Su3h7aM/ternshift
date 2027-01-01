package model

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:testing"
import "core:time"
import gguf "../gguf"
import quant "../quant"

@(test)
test_fitq_index_build_and_lookup :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	tmp_dir, _ := os.temp_dir(context.temp_allocator)
	path, _ := filepath.join({tmp_dir, fmt.tprintf("ternshift_fitq_index_test_%d.gguf", time.to_unix_nanoseconds(time.now()))}, context.temp_allocator)
	defer os.remove(path)

	manifest := `{
		"format":"FITQ","version":2,"tile_order":"input_major",
		"meta":{"a8_block_size":128},
		"tensors":{
			"L0.in.qkv":{"kind":"signs","n":16,"parts":{"bits":"L0.in.qkv.signs"}},
			"raw.qkv":{"kind":"packed","code":"fq4","shape":[16,16],"unit":0.125,"rot_in":16,"rot_out":1,"sign_in":"L0.in.qkv","parts":{"streams":"raw.qkv.streams","s_row":"raw.qkv.s_row"}},
			"raw.z":{"kind":"packed","code":"fq4","shape":[16,16],"unit":0.25,"rot_in":16,"rot_out":1,"sign_in":"L0.in.qkv","parts":{"streams":"raw.z.streams","s_row":"raw.z.s_row"}},
			"raw.hc_down":{"kind":"plain8","shape":[16,16],"rot_in":16,"rot_out":16,"sign_in":"L0.in.qkv","parts":{"u8":"raw.hc_down.q","s_row":"raw.hc_down.s_row","out_signs":"raw.hc_down.out_signs"}},
			"raw.emb":{"kind":"int8row","shape":[4,16],"parts":{"u8":"raw.emb.q","scale":"raw.emb.scales"}},
			"raw.norm":{"kind":"exact","dtype":"BF16","shape":[16],"parts":{"data":"raw.norm"}},
			"raw.missing":{"kind":"exact","dtype":"F32","shape":[16],"parts":{"data":"raw.missing"}}
		}
	}`
	tmap := `{
		"L0.in.qkv.signs":"blk.0.qkv.in_signs",
		"raw.qkv.streams":"blk.0.qkv.weight.streams",
		"raw.qkv.s_row":"blk.0.qkv.weight.s_row",
		"raw.z.streams":"blk.0.z.weight.streams",
		"raw.z.s_row":"blk.0.z.weight.s_row",
		"raw.hc_down.q":"blk.0.hc_down.weight.q",
		"raw.hc_down.s_row":"blk.0.hc_down.weight.s_row",
		"raw.hc_down.out_signs":"blk.0.hc_down.weight.out_signs",
		"raw.emb.q":"token_embd.weight.q",
		"raw.emb.scales":"token_embd.weight.scales",
		"raw.norm":"blk.0.norm.weight"
	}`

	kvs := []gguf.Write_KV{
		{key = "fitq.manifest", value = manifest},
		{key = "fitq.tensor_map", value = tmap},
	}

	d1 := []u64{1}
	d16 := []u64{16}
	d16x16 := []u64{16, 16}
	d16x4 := []u64{16, 4}
	d4 := []u64{4}
	d32 := []u64{32}

	tensors := []gguf.Write_Tensor{
		{name = "blk.0.qkv.in_signs", dims = d1, type = .I32, nbytes = 4},
		{name = "blk.0.qkv.weight.streams", dims = d32, type = .I32, nbytes = 128},
		{name = "blk.0.qkv.weight.s_row", dims = d16, type = .F32, nbytes = 64},
		{name = "blk.0.z.weight.streams", dims = d32, type = .I32, nbytes = 128},
		{name = "blk.0.z.weight.s_row", dims = d16, type = .F32, nbytes = 64},
		{name = "blk.0.hc_down.weight.q", dims = d16x16, type = .I8, nbytes = 256},
		{name = "blk.0.hc_down.weight.s_row", dims = d16, type = .F32, nbytes = 64},
		{name = "blk.0.hc_down.weight.out_signs", dims = d1, type = .I32, nbytes = 4},
		{name = "token_embd.weight.q", dims = d16x4, type = .I8, nbytes = 64},
		{name = "token_embd.weight.scales", dims = d4, type = .F16, nbytes = 8},
		{name = "blk.0.norm.weight", dims = d16, type = .BF16, nbytes = 32},
	}

	w, w_err := gguf.writer_begin(path, kvs, tensors, 32, context.temp_allocator)
	testing.expect_value(t, w_err, gguf.Error.None)
	for tens in tensors {
		buf := make([]u8, tens.nbytes, context.temp_allocator)
		for i in 0 ..< len(buf) {
			buf[i] = u8((i + 1) & 0xFF)
		}
		// Sign bit vectors need zero padding beyond `n`, and scales need normal FP16/FP32 values.
		if tens.name == "blk.0.qkv.in_signs" || tens.name == "blk.0.hc_down.weight.out_signs" {
			for i in 0 ..< len(buf) {
				buf[i] = 0
			}
			buf[0] = 0xA5
			buf[1] = 0x5A
		} else if tens.type == .F32 {
			for i in 0 ..< tens.nbytes / 4 {
				copy(buf[i*4:(i+1)*4], ([]u8){0x00, 0x00, 0x80, 0x3F}) // 1.0f32
			}
		} else if tens.type == .F16 {
			for i in 0 ..< tens.nbytes / 2 {
				copy(buf[i*2:(i+1)*2], ([]u8){0x00, 0x3C}) // 1.0f16
			}
		}
		testing.expect_value(t, gguf.writer_seek_pad(&w, tens.offset), gguf.Error.None)
		testing.expect_value(t, gguf.writer_write_bytes(&w, buf), gguf.Error.None)
	}
	testing.expect_value(t, gguf.writer_finish(&w), gguf.Error.None)

	file, open_err := gguf.open(path)
	testing.expect_value(t, open_err, gguf.Error.None)
	defer gguf.close(file)

	testing.expect(t, fitq_is_gguf(file))

	idx, idx_err := fitq_index_build(file, context.allocator)
	testing.expect_value(t, idx_err, Fitq_Index_Error.None)
	defer fitq_index_destroy(&idx)

	testing.expect_value(t, idx.a8_block_size, 128)
	testing.expect_value(t, len(idx.entries), 6)

	_, sign_id, sign_ok := fitq_index_lookup(&idx, "blk.0.qkv.in_signs")
	testing.expect(t, sign_ok)

	qkv, _, qkv_ok := fitq_index_lookup(&idx, "blk.0.qkv.weight")
	testing.expect(t, qkv_ok)
	testing.expect_value(t, qkv.kind, Fitq_Entry_Kind.Packed)
	testing.expect_value(t, qkv.code, quant.Fitq_Code.FQ4)
	testing.expect_value(t, qkv.n, 16)
	testing.expect_value(t, qkv.k, 16)
	testing.expect_value(t, qkv.unit, f32(0.125))
	testing.expect_value(t, qkv.rot_in, 16)
	testing.expect_value(t, qkv.rot_out, 1)
	testing.expect_value(t, qkv.sign_in_id, sign_id)
	testing.expect_value(t, len(qkv.streams), 128)
	testing.expect_value(t, len(qkv.s_row), 64)

	z, _, z_ok := fitq_index_lookup(&idx, "blk.0.z.weight")
	testing.expect(t, z_ok)
	testing.expect_value(t, z.sign_in_id, sign_id)

	hc, _, hc_ok := fitq_index_lookup(&idx, "blk.0.hc_down.weight")
	testing.expect(t, hc_ok)
	testing.expect_value(t, hc.kind, Fitq_Entry_Kind.Plain8)
	testing.expect_value(t, len(hc.u8_data), 256)
	testing.expect_value(t, len(hc.out_signs), 4)

	emb, _, emb_ok := fitq_index_lookup(&idx, "token_embd.weight")
	testing.expect(t, emb_ok)
	testing.expect_value(t, emb.kind, Fitq_Entry_Kind.Int8row)
	testing.expect_value(t, len(emb.u8_data), 64)
	testing.expect_value(t, len(emb.scale), 8)

	norm, _, norm_ok := fitq_index_lookup(&idx, "blk.0.norm.weight")
	testing.expect(t, norm_ok)
	testing.expect_value(t, norm.kind, Fitq_Entry_Kind.Exact)
	testing.expect_value(t, len(norm.data), 32)

	_, _, miss_ok := fitq_index_lookup(&idx, "raw.missing")
	testing.expect(t, !miss_ok)
}
