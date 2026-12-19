package mmproj

import "core:encoding/base64"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:testing"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// ---- small GGUF writer for synthetic projector files ----

@(private = "file")
Test_Tensor :: struct {
	name:   string,
	dims:   []u64,
	kind:   gguf.GGML_Type,
	values: []f32,
}

@(private = "file")
Test_KV :: struct {
	key:   string,
	value: union {
		u32,
		f32,
		bool,
		string,
		[]f32,
	},
}

@(private = "file")
put :: proc(w: ^[dynamic]u8, value: u64, size: int) {
	for i in 0..<size {
		append(w, u8(value >> (8*u64(i))))
	}
}

@(private = "file")
put_text :: proc(w: ^[dynamic]u8, text: string) {
	put(w, u64(len(text)), 8)
	append(w, ..transmute([]u8)text)
}

@(private = "file")
pad_to :: proc(w: ^[dynamic]u8, align: int) {
	for len(w) % align != 0 {
		append(w, 0)
	}
}

@(private = "file")
tensor_payload_bytes :: proc(tt: Test_Tensor) -> int {
	#partial switch tt.kind {
	case .F16:
		return len(tt.values)*2
	}
	return len(tt.values)*4
}

@(private = "file")
build_gguf :: proc(kvs: []Test_KV, tensors: []Test_Tensor) -> [dynamic]u8 {
	w: [dynamic]u8
	append(&w, ..transmute([]u8)string("GGUF"))
	put(&w, 3, 4)
	put(&w, u64(len(tensors)), 8)
	put(&w, u64(len(kvs)), 8)
	for kv in kvs {
		put_text(&w, kv.key)
		switch v in kv.value {
		case u32:
			put(&w, u64(gguf.Value_Type.U32), 4)
			put(&w, u64(v), 4)
		case f32:
			put(&w, u64(gguf.Value_Type.F32), 4)
			put(&w, u64(transmute(u32)v), 4)
		case bool:
			put(&w, u64(gguf.Value_Type.Bool), 4)
			put(&w, v ? 1 : 0, 1)
		case string:
			put(&w, u64(gguf.Value_Type.String), 4)
			put_text(&w, v)
		case []f32:
			put(&w, u64(gguf.Value_Type.Array), 4)
			put(&w, u64(gguf.Value_Type.F32), 4)
			put(&w, u64(len(v)), 8)
			for f in v {
				put(&w, u64(transmute(u32)f), 4)
			}
		}
	}
	offset := 0
	for tt in tensors {
		put_text(&w, tt.name)
		put(&w, u64(len(tt.dims)), 4)
		for d in tt.dims {
			put(&w, d, 8)
		}
		put(&w, u64(tt.kind), 4)
		put(&w, u64(offset), 8)
		offset += tensor_payload_bytes(tt)
		offset = (offset + 31) & ~int(31)
	}
	pad_to(&w, 32)
	for tt in tensors {
		for v in tt.values {
			if tt.kind == .F16 {
				put(&w, u64(quant.f32_to_f16(v)), 2)
			} else {
				put(&w, u64(transmute(u32)v), 4)
			}
		}
		pad_to(&w, 32)
	}
	return w
}

@(private = "file")
temp_path :: proc(t: ^testing.T, name: string) -> (string, bool) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return "", false
	}
	defer delete(dir)
	joined, join_err := filepath.join([]string{dir, name}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join: %v", join_err) {
		return "", false
	}
	return joined, true
}

@(private = "file")
write_temp :: proc(t: ^testing.T, name: string, data: []u8) -> (string, bool) {
	path, ok := temp_path(t, name)
	if !ok {
		return "", false
	}
	if err := os.write_entire_file(path, data); err != nil {
		testing.expectf(t, false, "write %s: %v", path, err)
		delete(path)
		return "", false
	}
	return path, true
}

// Tiny Qwen3-VL shaped encoder: patch 2, merge 2, image 8 (4x4 position
// grid), width 32, 2 heads of 16, one block, ffn 64, projection 16.
@(private = "file")
TINY_N :: 32
@(private = "file")
TINY_FF :: 64
@(private = "file")
TINY_PROJ :: 16
@(private = "file")
TINY_GRID :: 4

@(private = "file")
Tiny_Mode :: enum {
	// Zero blocks, zero patch weights, identity merger.
	Identity,
	// Pseudo-random weights.
	Random,
}

@(private = "file")
pseudo :: proc(state: ^u32) -> f32 {
	state^ = state^*1664525 + 1013904223
	// Multiples of 1/256 in [-0.5, 0.5): exact in F16.
	return f32(i32(state^ >> 24) - 128)/256.0
}

@(private = "file")
tiny_projector_bytes :: proc(mode: Tiny_Mode, matrix_kind: gguf.GGML_Type) -> [dynamic]u8 {
	n := TINY_N
	merged := n*4
	state := u32(12345)
	fill :: proc(count: int, mode: Tiny_Mode, state: ^u32, value: f32 = 0) -> []f32 {
		out := make([]f32, count, context.temp_allocator)
		for &v in out {
			v = mode == .Random ? pseudo(state) : value
		}
		return out
	}
	ones := make([]f32, n, context.temp_allocator)
	for &v in ones {
		v = 1
	}
	pos := make([]f32, TINY_GRID*TINY_GRID*n, context.temp_allocator)
	for &v, i in pos {
		row := i/n
		d := i%n
		v = f32(row)*0.25 + f32(d % 5)*0.5 - f32(d % 3)
	}
	eye :: proc(rows, cols: int) -> []f32 {
		out := make([]f32, rows*cols, context.temp_allocator)
		for r in 0..<min(rows, cols) {
			out[r*cols + r] = 1
		}
		return out
	}
	mm0 := mode == .Identity ? eye(merged, merged) : fill(merged*merged, mode, &state)
	mm2 := mode == .Identity ? eye(TINY_PROJ, merged) : fill(TINY_PROJ*merged, mode, &state)

	tensors := []Test_Tensor{
		{"v.patch_embd.weight", {2, 2, 3, u64(n)}, matrix_kind, fill(12*n, mode, &state)},
		{"v.patch_embd.weight.1", {2, 2, 3, u64(n)}, matrix_kind, fill(12*n, mode, &state)},
		{"v.patch_embd.bias", {u64(n)}, .F32, fill(n, mode, &state)},
		{"v.position_embd.weight", {u64(n), TINY_GRID*TINY_GRID}, .F32, pos},
		{"v.blk.0.ln1.weight", {u64(n)}, .F32, ones},
		{"v.blk.0.ln1.bias", {u64(n)}, .F32, fill(n, mode, &state)},
		{"v.blk.0.ln2.weight", {u64(n)}, .F32, ones},
		{"v.blk.0.ln2.bias", {u64(n)}, .F32, fill(n, mode, &state)},
		{"v.blk.0.attn_qkv.weight", {u64(n), u64(3*n)}, matrix_kind, fill(3*n*n, mode, &state)},
		{"v.blk.0.attn_qkv.bias", {u64(3*n)}, .F32, fill(3*n, mode, &state)},
		{"v.blk.0.attn_out.weight", {u64(n), u64(n)}, matrix_kind, fill(n*n, mode, &state)},
		{"v.blk.0.attn_out.bias", {u64(n)}, .F32, fill(n, mode, &state)},
		{"v.blk.0.ffn_up.weight", {u64(n), TINY_FF}, matrix_kind, fill(TINY_FF*n, mode, &state)},
		{"v.blk.0.ffn_up.bias", {TINY_FF}, .F32, fill(TINY_FF, mode, &state)},
		{"v.blk.0.ffn_down.weight", {TINY_FF, u64(n)}, matrix_kind, fill(TINY_FF*n, mode, &state)},
		{"v.blk.0.ffn_down.bias", {u64(n)}, .F32, fill(n, mode, &state)},
		{"v.post_ln.weight", {u64(n)}, .F32, ones},
		{"v.post_ln.bias", {u64(n)}, .F32, fill(n, .Identity, &state)},
		{"mm.0.weight", {u64(merged), u64(merged)}, matrix_kind, mm0},
		{"mm.0.bias", {u64(merged)}, .F32, fill(merged, .Identity, &state)},
		{"mm.2.weight", {u64(merged), TINY_PROJ}, matrix_kind, mm2},
		{"mm.2.bias", {TINY_PROJ}, .F32, fill(TINY_PROJ, .Identity, &state)},
	}
	kvs := []Test_KV{
		{"general.architecture", "clip"},
		{"clip.projector_type", "qwen3vl_merger"},
		{"clip.has_vision_encoder", true},
		{"clip.vision.image_size", u32(8)},
		{"clip.vision.patch_size", u32(2)},
		{"clip.vision.embedding_length", u32(n)},
		{"clip.vision.feed_forward_length", u32(TINY_FF)},
		{"clip.vision.projection_dim", u32(TINY_PROJ)},
		{"clip.vision.block_count", u32(1)},
		{"clip.vision.attention.head_count", u32(2)},
		{"clip.vision.attention.layernorm_epsilon", f32(1e-6)},
		{"clip.vision.spatial_merge_size", u32(2)},
		{"clip.vision.image_min_pixels", u32(64)},
		{"clip.vision.image_max_pixels", u32(64)},
	}
	return build_gguf(kvs, tensors)
}

@(private = "file")
open_tiny :: proc(t: ^testing.T, name: string, mode: Tiny_Mode, kind: gguf.GGML_Type) -> (Projector, bool) {
	bytes := tiny_projector_bytes(mode, kind)
	defer delete(bytes)
	path, ok := write_temp(t, name, bytes[:])
	if !ok {
		return {}, false
	}
	defer {
		_ = os.remove(path)
		delete(path)
	}
	p, err := open(path)
	if !testing.expectf(t, err == .None, "open %s: %v", name, err) {
		return {}, false
	}
	return p, true
}

@(private = "file")
test_image :: proc() -> Image_RGB {
	img, _ := image_make(8, 8)
	for &v, i in img.pixels {
		v = u8((i*37 + 11) % 256)
	}
	return img
}

// ---- tests ----

@(test)
test_smart_resize_dims :: proc(t: ^testing.T) {
	w, h, ok := smart_resize_dims(1000, 500, 32, 65536, 16777216)
	testing.expect(t, ok)
	testing.expect_value(t, w, 992)
	testing.expect_value(t, h, 512)
	w, h, ok = smart_resize_dims(32, 32, 32, 65536, 16777216)
	testing.expect(t, ok)
	testing.expect_value(t, w, 256)
	testing.expect_value(t, h, 256)
	w, h, ok = smart_resize_dims(8192, 8192, 32, 65536, 16777216)
	testing.expect(t, ok)
	testing.expect_value(t, w, 4096)
	testing.expect_value(t, h, 4096)
	// Python's round: 1.5 -> 2 and 2.5 -> 2.
	w, h, ok = smart_resize_dims(48, 80, 32, 1, 1 << 30)
	testing.expect(t, ok)
	testing.expect_value(t, w, 64)
	testing.expect_value(t, h, 64)
	// 200:1 is the widest accepted ratio.
	w, h, ok = smart_resize_dims(10, 2000, 32, 1, 1 << 30)
	testing.expect(t, ok)
	testing.expect_value(t, w, 32)
	testing.expect(t, h % 32 == 0 && h >= 1984)
}

@(test)
test_smart_resize_dims_rejects :: proc(t: ^testing.T) {
	_, _, ok := smart_resize_dims(3, 2000, 32, 1, 1 << 30)
	testing.expect(t, !ok, "aspect ratio above 200:1 must fail")
	_, _, ok = smart_resize_dims(2001, 10, 32, 1, 1 << 30)
	testing.expect(t, !ok, "200.1:1 must fail")
	_, _, ok = smart_resize_dims(0, 10, 32, 1, 1 << 30)
	testing.expect(t, !ok)
	_, _, ok = smart_resize_dims(10, 10, 0, 1, 1 << 30)
	testing.expect(t, !ok)
	// The result must stay inside max_pixels: a 1x200 image cannot shrink
	// below one 32x32 tile per side, which exceeds a 1024-pixel budget.
	_, _, ok = smart_resize_dims(1, 200, 32, 1, 1024)
	testing.expect(t, !ok)
}

@(test)
test_pixel_bounds_checks :: proc(t: ^testing.T) {
	testing.expect(t, pixels_fit(16384, 16384, MAX_IMAGE_PIXELS))
	testing.expect(t, !pixels_fit(16385, 16384, MAX_IMAGE_PIXELS))
	testing.expect(t, !pixels_fit(max(int), max(int), MAX_IMAGE_PIXELS))
	testing.expect(t, !pixels_fit(0, 1, MAX_IMAGE_PIXELS))
	buf: [12]u8
	testing.expect(t, rgb_buffer_fits(2, 2, buf[:]))
	testing.expect(t, !rgb_buffer_fits(2, 3, buf[:]))
	testing.expect(t, !rgb_buffer_fits(max(int), max(int), buf[:]))
	img := Image_RGB{width = max(int)/2, height = 4, pixels = buf[:]}
	_, err := resize_bicubic_rgb(img, 32, 32)
	testing.expect_value(t, err, Error.Bad_Image)
}

// Builds a bottom-up 24-bit BMP of a 2x2 image.
@(private = "file")
tiny_bmp :: proc() -> [dynamic]u8 {
	w: [dynamic]u8
	row_bytes := 8 // 2 pixels * 3, padded to 4
	size := 54 + row_bytes*2
	append(&w, 'B', 'M')
	put(&w, u64(size), 4)
	put(&w, 0, 4)
	put(&w, 54, 4)
	put(&w, 40, 4)
	put(&w, 2, 4)
	put(&w, 2, 4)
	put(&w, 1, 2)
	put(&w, 24, 2)
	put(&w, 0, 4)
	put(&w, u64(row_bytes*2), 4)
	put(&w, 2835, 4)
	put(&w, 2835, 4)
	put(&w, 0, 4)
	put(&w, 0, 4)
	// Bottom row first, BGR: bottom = blue, white; top = red, green.
	append(&w, 255, 0, 0, 255, 255, 255, 0, 0)
	append(&w, 0, 0, 255, 0, 255, 0, 0, 0)
	return w
}

@(test)
test_decode_rejects_huge_header :: proc(t: ^testing.T) {
	// A 2x2 file whose header claims 20000x20000 (4e8 pixels): the header
	// probe must reject it before the decoder sizes a pixel buffer.
	bmp := tiny_bmp()
	defer delete(bmp)
	for i in 0..<4 {
		v := u32(20000)
		bmp[18+i] = u8(v >> uint(8*i))
		bmp[22+i] = u8(v >> uint(8*i))
	}
	_, err := decode_image_bytes(bmp[:])
	testing.expect_value(t, err, Error.Image_Too_Large)
}

@(test)
test_data_uri_decode_and_reject :: proc(t: ^testing.T) {
	bmp := tiny_bmp()
	defer delete(bmp)
	encoded, enc_err := base64.encode(bmp[:])
	testing.expect(t, enc_err == nil)
	defer delete(encoded)
	uri := strings.concatenate({"data:image/bmp;base64,", encoded})
	defer delete(uri)

	img, err := decode_data_uri(uri)
	if testing.expect_value(t, err, Error.None) {
		testing.expect_value(t, img.width, 2)
		testing.expect_value(t, img.height, 2)
		expected := []u8{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255}
		testing.expect(t, len(img.pixels) == 12)
		for v, i in expected {
			testing.expectf(t, img.pixels[i] == v, "pixel byte %d: %d != %d", i, img.pixels[i], v)
		}
	}
	image_destroy(&img)

	format, _, perr := parse_data_uri("DATA:image/png;charset=x;base64,AAAA")
	testing.expect_value(t, perr, Error.None)
	testing.expect_value(t, format, "png")

	_, e1 := decode_data_uri("https://example.com/cat.png")
	testing.expect_value(t, e1, Error.Bad_Data_URI)
	_, e2 := decode_data_uri("data:text/plain;base64,AAAA")
	testing.expect_value(t, e2, Error.Bad_Data_URI)
	_, e3 := decode_data_uri("data:image/png,AAAA")
	testing.expect_value(t, e3, Error.Bad_Data_URI)
	_, e4 := decode_data_uri("data:image/png;base64,")
	testing.expect_value(t, e4, Error.Bad_Data_URI)
	_, e5 := decode_data_uri("data:image/png;base64,!!!!")
	testing.expect_value(t, e5, Error.Bad_Data_URI)
	_, e6 := decode_data_uri(uri, 16)
	testing.expect_value(t, e6, Error.Image_Too_Large)
	_, e7 := decode_data_uri("data:image/png;base64,AAAAAAAA")
	testing.expect_value(t, e7, Error.Image_Decode_Failed)
}

@(test)
test_resize_bicubic :: proc(t: ^testing.T) {
	img, _ := image_make(5, 3)
	defer image_destroy(&img)
	for &v in img.pixels {
		v = 77
	}
	sizes := [][2]int{{5, 3}, {13, 7}, {2, 2}, {1, 9}}
	for s in sizes {
		out, err := resize_bicubic_rgb(img, s[0], s[1])
		testing.expect_value(t, err, Error.None)
		testing.expect_value(t, len(out.pixels), s[0]*s[1]*3)
		for v in out.pixels {
			testing.expect_value(t, v, u8(77))
		}
		image_destroy(&out)
	}
	// A horizontal ramp stays monotonic when upscaled.
	ramp, _ := image_make(4, 1)
	defer image_destroy(&ramp)
	for x in 0..<4 {
		for c in 0..<3 {
			ramp.pixels[x*3+c] = u8(x*80)
		}
	}
	up, _ := resize_bicubic_rgb(ramp, 8, 1)
	defer image_destroy(&up)
	for x in 1..<8 {
		testing.expect(t, up.pixels[x*3] >= up.pixels[(x-1)*3])
	}
}

@(test)
test_layer_norm :: proc(t: ^testing.T) {
	src := []f32{1, 2, 3, 4}
	dst: [4]f32
	weight := []f32{1, 1, 2, 1}
	bias := []f32{0, 0, 0, 1}
	layer_norm(dst[:], src, weight, bias, 0)
	inv := 1/math.sqrt(f32(1.25))
	expected := [4]f32{-1.5*inv, -0.5*inv, 2*0.5*inv, 1.5*inv + 1}
	for i in 0..<4 {
		testing.expectf(t, abs(dst[i] - expected[i]) < 1e-5, "[%d] %v != %v", i, dst[i], expected[i])
	}
}

@(test)
test_gelu_variants :: proc(t: ^testing.T) {
	testing.expect_value(t, gelu_tanh(0), 0)
	testing.expect_value(t, gelu_erf(0), 0)
	testing.expect(t, abs(gelu_erf(1) - 0.8413447) < 1e-6)
	testing.expect(t, abs(gelu_tanh(1) - 0.8411920) < 1e-6)
	testing.expect(t, abs(gelu_erf(-1) + 0.1586553) < 1e-6)
	testing.expect(t, abs(gelu_tanh(3) - gelu_erf(3)) < 1e-3)
	testing.expect(t, gelu_tanh(1) != gelu_erf(1))
	testing.expect(t, abs(gelu_erf(-10)) < 1e-6)
}

@(test)
test_merge_order :: proc(t: ^testing.T) {
	expected := [][2]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 0}}
	for e, i in expected {
		y, x := merge_order_position(i, 4, 2)
		testing.expectf(t, y == e[0] && x == e[1], "token %d: (%d,%d) != %v", i, y, x, e)
	}
	// patchify follows the same order and the CHW layout inside a patch.
	img, _ := image_make(4, 4)
	defer image_destroy(&img)
	for y in 0..<4 {
		for x in 0..<4 {
			for c in 0..<3 {
				img.pixels[(y*4 + x)*3 + c] = u8(y*40 + x*10 + c)
			}
		}
	}
	patches: [4*12]f32
	patchify(patches[:], img, 1, 2, {0, 0, 0}, {1.0/255, 1.0/255, 1.0/255})
	// patch 1x1: token 2 is (y=1, x=0), channel 2 at index 2.
	testing.expect(t, abs(patches[2*3 + 2] - 42) < 1e-3)
	patches2: [1*12]f32
	img2, _ := image_make(2, 2)
	defer image_destroy(&img2)
	for &v, i in img2.pixels {
		v = u8(i)
	}
	patchify(patches2[:], img2, 2, 1, {0, 0, 0}, {1.0/255, 1.0/255, 1.0/255})
	// (c*2 + py)*2 + px for c=1, py=1, px=0 reads pixel (1,0) channel 1 = 7.
	testing.expect(t, abs(patches2[(1*2 + 1)*2 + 0] - 7) < 1e-3)
}

@(test)
test_pos_embd_interpolation :: proc(t: ^testing.T) {
	grid, n := 4, 3
	table: [4*4*3]f32
	for &v, i in table {
		v = f32(i)
	}
	dst: [4*4*3]f32
	interpolate_pos_embd(dst[:], table[:], grid, n, 4, 4, 2)
	for tok in 0..<16 {
		y, x := merge_order_position(tok, 4, 2)
		for d in 0..<n {
			testing.expect(t, abs(dst[tok*n + d] - table[(y*grid + x)*n + d]) < 1e-5)
		}
	}
	// 2x2 grid resampled to 3x3 with merge 1: the center is the mean.
	small := []f32{0, 10, 20, 40}
	out: [9]f32
	interpolate_pos_embd(out[:], small, 2, 1, 3, 3, 1)
	testing.expect(t, abs(out[4] - 17.5) < 1e-5)
	testing.expect(t, abs(out[1] - 5) < 1e-5)
	testing.expect(t, abs(out[8] - 40) < 1e-5)
}

@(test)
test_rope_2d :: proc(t: ^testing.T) {
	hd := 16
	half := hd/2
	cos_t: [16*8]f32
	sin_t: [16*8]f32
	rope_2d_angles(cos_t[:], sin_t[:], 4, 4, 2, hd, 10000)
	// Token 0 is (0,0): no rotation.
	for d in 0..<half {
		testing.expect_value(t, cos_t[d], 1)
		testing.expect_value(t, sin_t[d], 0)
	}
	// Token 1 is (0,1): only the x quarter rotates; d = quarter uses inv_freq 1.
	for d in 0..<half/2 {
		testing.expect_value(t, sin_t[half + d], 0)
	}
	testing.expect(t, abs(sin_t[half + half/2] - math.sin(f32(1))) < 1e-6)
	// Token 2 is (1,0): only the y quarter rotates.
	for d in half/2..<half {
		testing.expect_value(t, sin_t[2*half + d], 0)
	}
	testing.expect(t, abs(sin_t[2*half] - math.sin(f32(1))) < 1e-6)
	k1 := f32(1)/math.pow(f32(10000), f32(2)/f32(half))
	testing.expect(t, abs(sin_t[2*half + 1] - math.sin(k1)) < 1e-6)

	v: [16]f32
	for &x, i in v {
		x = f32(i) - 7.5
	}
	before: f32
	for x in v {
		before += x*x
	}
	rope_neox_apply(v[:], cos_t[15*half:][:half], sin_t[15*half:][:half])
	after: f32
	for x in v {
		after += x*x
	}
	testing.expect(t, abs(before - after) < 1e-3)
	// NeoX pairing: (d, d + half) rotate together.
	u: [16]f32
	u[0] = 1
	rope_neox_apply(u[:], cos_t[2*half:][:half], sin_t[2*half:][:half])
	testing.expect(t, abs(u[0] - math.cos(f32(1))) < 1e-6)
	testing.expect(t, abs(u[half] - math.sin(f32(1))) < 1e-6)
}

@(test)
test_attention_full :: proc(t: ^testing.T) {
	n_tok, n_head, hd := 3, 2, 4
	q := make([]f32, n_tok*n_head*hd)
	k := make([]f32, n_tok*n_head*hd)
	v := make([]f32, n_tok*n_head*hd)
	out := make([]f32, n_tok*n_head*hd)
	scores := make([]f32, ATTENTION_QUERY_BLOCK*n_tok)
	k_t := make([]f32, len(k))
	defer {
		delete(q)
		delete(k)
		delete(v)
		delete(out)
		delete(scores)
		delete(k_t)
	}
	for &x, i in q {
		x = f32(i % 5)
	}
	for &x, i in v {
		x = f32(i)
	}
	// Equal keys: every query averages the values of its head.
	transpose_keys_heads(k_t, k, n_tok, n_head, hd)
	attention_full(out, q, k, v, k_t, scores, n_tok, n_head, hd, nil)
	for tok in 0..<n_tok {
		for h in 0..<n_head {
			for d in 0..<hd {
				mean := (v[(h*n_tok + 0)*hd + d] + v[(h*n_tok + 1)*hd + d] + v[(h*n_tok + 2)*hd + d])/3
				testing.expect(t, abs(out[tok*n_head*hd + h*hd + d] - mean) < 1e-4)
			}
		}
	}
	// A dominant key selects its value.
	for &x in k {
		x = 0
	}
	for d in 0..<hd {
		q[d] = 10
		k[2*hd + d] = 10
	}
	transpose_keys_heads(k_t, k, n_tok, n_head, hd)
	attention_full(out, q, k, v, k_t, scores, n_tok, n_head, hd, nil)
	for d in 0..<hd {
		testing.expect(t, abs(out[d] - v[2*hd + d]) < 1e-4)
	}
}

@(test)
test_open_parses_metadata :: proc(t: ^testing.T) {
	p, ok := open_tiny(t, "ternshift_mmproj_meta.gguf", .Random, .F32)
	if !ok {
		return
	}
	defer close(&p)
	testing.expect(t, p.modalities == {.Vision})
	testing.expect_value(t, p.vision.projector_type, Projector_Type.Qwen3VL_Merger)
	testing.expect_value(t, p.vision.n_embd, TINY_N)
	testing.expect_value(t, p.vision.n_layer, 1)
	testing.expect_value(t, p.vision.min_pixels, 64)
	testing.expect_value(t, p.vision.image_mean, DEFAULT_IMAGE_MEAN)
	testing.expect_value(t, p.qwen3vl.pos_grid, TINY_GRID)
	testing.expect(t, p.qwen3vl.has_patch_w1)
	testing.expect_value(t, p.qwen3vl.mm2.rows, TINY_PROJ)
}

@(test)
test_open_audio_only :: proc(t: ^testing.T) {
	kvs := []Test_KV{
		{"clip.projector_type", "lfm2a"},
		{"clip.has_audio_encoder", true},
		{"clip.audio.num_mel_bins", u32(128)},
		{"clip.audio.embedding_length", u32(512)},
		{"clip.audio.block_count", u32(4)},
	}
	bytes := build_gguf(kvs, nil)
	defer delete(bytes)
	path, ok := write_temp(t, "ternshift_mmproj_audio.gguf", bytes[:])
	if !ok {
		return
	}
	defer {
		_ = os.remove(path)
		delete(path)
	}
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	testing.expect(t, p.modalities == {.Audio})
	testing.expect_value(t, p.audio.projector_type, Projector_Type.LFM3A)
	testing.expect_value(t, p.audio.num_mel_bins, 128)
	img := test_image()
	defer image_destroy(&img)
	_, enc_err := encode_image(&p, img)
	testing.expect_value(t, enc_err, Error.No_Vision_Encoder)

	plain := build_gguf([]Test_KV{{"general.architecture", "llama"}}, nil)
	defer delete(plain)
	plain_path, plain_ok := write_temp(t, "ternshift_mmproj_plain.gguf", plain[:])
	if !plain_ok {
		return
	}
	defer {
		_ = os.remove(plain_path)
		delete(plain_path)
	}
	_, plain_err := open(plain_path)
	testing.expect_value(t, plain_err, Error.Not_A_Projector)
}

@(test)
test_encode_identity_projector :: proc(t: ^testing.T) {
	p, ok := open_tiny(t, "ternshift_mmproj_identity.gguf", .Identity, .F32)
	if !ok {
		return
	}
	defer close(&p)
	img := test_image()
	defer image_destroy(&img)
	enc, err := encode_image(&p, img)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer encoded_image_destroy(&enc)
	testing.expect_value(t, enc.n_tokens, 4)
	testing.expect_value(t, enc.n_embd, TINY_PROJ)
	testing.expect_value(t, enc.grid_h, 2)
	testing.expect_value(t, enc.grid_w, 2)
	testing.expect_value(t, enc.n_pos, 2)

	// Zero patch weights and blocks leave the position embedding (identity
	// interpolation, 4x4 grid) as the hidden state. The merger then computes
	// gelu(layer_norm(pos)) for the first TINY_PROJ features of the first
	// token in each 2x2 window.
	n := TINY_N
	ones: [TINY_N]f32
	zeros: [TINY_N]f32
	for &v in ones {
		v = 1
	}
	for m in 0..<4 {
		tok := m*4
		y, x := merge_order_position(tok, TINY_GRID, 2)
		row: [TINY_N]f32
		for d in 0..<n {
			row[d] = f32(y*TINY_GRID + x)*0.25 + f32(d % 5)*0.5 - f32(d % 3)
		}
		layer_norm(row[:], row[:], ones[:], zeros[:], 1e-6)
		for d in 0..<TINY_PROJ {
			want := gelu_erf(row[d])
			got := enc.embeddings[m*TINY_PROJ + d]
			testing.expectf(t, abs(got - want) < 1e-4, "token %d dim %d: %v != %v", m, d, got, want)
		}
	}
}

@(test)
test_encode_random_f16_matches_f32 :: proc(t: ^testing.T) {
	p32, ok32 := open_tiny(t, "ternshift_mmproj_f32.gguf", .Random, .F32)
	if !ok32 {
		return
	}
	defer close(&p32)
	p16, ok16 := open_tiny(t, "ternshift_mmproj_f16.gguf", .Random, .F16)
	if !ok16 {
		return
	}
	defer close(&p16)
	testing.expect_value(t, p16.qwen3vl.blocks[0].qkv.dtype, tensor.DType.F16)
	img := test_image()
	defer image_destroy(&img)
	a, ea := encode_image(&p32, img)
	b, eb := encode_image(&p16, img)
	defer encoded_image_destroy(&a)
	defer encoded_image_destroy(&b)
	if !testing.expect_value(t, ea, Error.None) || !testing.expect_value(t, eb, Error.None) {
		return
	}
	max_abs: f32
	for v, i in a.embeddings {
		testing.expect(t, !math.is_nan(v) && !math.is_inf(v))
		max_abs = max(max_abs, abs(v))
		testing.expectf(t, abs(v - b.embeddings[i]) < 1e-3, "[%d] %v != %v", i, v, b.embeddings[i])
	}
	testing.expect(t, max_abs > 1e-3)
	// Deterministic: a second run is bitwise identical.
	c, ec := encode_image(&p32, img)
	defer encoded_image_destroy(&c)
	testing.expect_value(t, ec, Error.None)
	for v, i in a.embeddings {
		testing.expect_value(t, c.embeddings[i], v)
	}
}

// ---- inkling2v ----

@(test)
test_inkling2v_sizes :: proc(t: ^testing.T) {
	MAX :: 1024*40*40
	// Small images are only padded to multiples of 40.
	rw, rh, pw, ph, resize, ok := inkling2v_sizes(50, 30, 40, MAX)
	testing.expect(t, ok && !resize)
	testing.expect_value(t, rw, 50)
	testing.expect_value(t, rh, 30)
	testing.expect_value(t, pw, 80)
	testing.expect_value(t, ph, 40)
	// Exactly max_pixels after padding: still no resize.
	_, _, pw, ph, resize, ok = inkling2v_sizes(1280, 1271, 40, MAX)
	testing.expect(t, ok && !resize)
	testing.expect_value(t, pw*ph, MAX)
	// One column more pads to 1320x1280 > max: resized to the rounded size.
	rw, rh, pw, ph, resize, ok = inkling2v_sizes(1281, 1280, 40, MAX)
	testing.expect(t, ok && resize)
	testing.expect_value(t, rw, 1280)
	testing.expect_value(t, rh, 1280)
	testing.expect_value(t, pw, 1280)
	// Large images shrink by beta = sqrt(h*w/max) with floor rounding.
	rw, rh, pw, ph, resize, ok = inkling2v_sizes(4000, 3000, 40, MAX)
	testing.expect(t, ok && resize)
	testing.expect_value(t, rw, 1440)
	testing.expect_value(t, rh, 1080)
	// A thin image keeps a 40-pixel short edge and has its long edge cut.
	rw, rh, _, _, resize, ok = inkling2v_sizes(10, 100000, 40, MAX)
	testing.expect(t, ok && resize)
	testing.expect_value(t, rw, 40)
	testing.expect_value(t, rh, 40960)
	_, _, _, _, _, ok = inkling2v_sizes(0, 10, 40, MAX)
	testing.expect(t, !ok)
}

@(test)
test_inkling2v_patchify_pad :: proc(t: ^testing.T) {
	pad := inkling2v_pad_value(0.5, 0.5)
	testing.expect(t, abs(pad - (-128.5/127.5)) < 1e-6)
	// A 3x2 image padded to 4x4 with 2x2 patches.
	img, _ := image_make(3, 2)
	defer image_destroy(&img)
	for &v, i in img.pixels {
		v = u8(i*13)
	}
	patches: [4*12]f32
	inkling2v_patchify(patches[:], img, 4, 4, 2, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD)
	norm :: proc(v: u8) -> f32 {
		return (f32(v) - 127.5)/127.5
	}
	for c in 0..<3 {
		for ky in 0..<2 {
			for kx in 0..<2 {
				col := (c*2 + ky)*2 + kx
				// Patch 0 covers pixels (0..1, 0..1), all inside the image.
				testing.expect_value(t, patches[col], norm(img.pixels[(ky*3 + kx)*3 + c]))
				// Patch 1 covers x 2..3: column 2 is the image, column 3 padding.
				want1 := kx == 0 ? norm(img.pixels[(ky*3 + 2)*3 + c]) : pad
				testing.expect_value(t, patches[12 + col], want1)
				// Patches 2 and 3 are the padded bottom rows.
				testing.expect_value(t, patches[24 + col], pad)
				testing.expect_value(t, patches[36 + col], pad)
			}
		}
	}
}

@(test)
test_inkling2v_pos_embd_half_pixel :: proc(t: ^testing.T) {
	// 2x2 table with value gy*2 + gx, resampled to 4x4.
	table := []f32{0, 1, 2, 3}
	dst: [16]f32
	inkling2v_interpolate_pos_embd(dst[:], table, 2, 1, 4, 4)
	// Source coords (i + 0.5)/2 - 0.5 = -0.25, 0.25, 0.75, 1.25, clamped.
	along := [4]f32{0, 0.25, 0.75, 1}
	for y in 0..<4 {
		for x in 0..<4 {
			want := 2*along[y] + along[x]
			testing.expectf(t, abs(dst[y*4 + x] - want) < 1e-6, "(%d,%d): %v != %v", y, x, dst[y*4 + x], want)
		}
	}
	// Same size is the identity, and the result is added to dst.
	same := [4]f32{10, 10, 10, 10}
	inkling2v_interpolate_pos_embd(same[:], table, 2, 1, 2, 2)
	for v, i in same {
		testing.expect_value(t, v, 10 + table[i])
	}
	// Non-square target: 1 row of 3.
	row: [3]f32
	inkling2v_interpolate_pos_embd(row[:], table, 2, 1, 1, 3)
	// y = (0.5)*2/1 - 0.5 = 0.5; x = (i + 0.5)*2/3 - 0.5.
	for x in 0..<3 {
		sx := clamp((f32(x) + 0.5)*2/3 - 0.5, 0, 1)
		want := 2*0.5 + sx
		testing.expectf(t, abs(row[x] - want) < 1e-6, "x %d: %v != %v", x, row[x], want)
	}
}

@(test)
test_inkling2v_rope_axial :: proc(t: ^testing.T) {
	HD :: 8
	gh, gw := 2, 3
	n := gh*gw + 1
	cos_t := make([]f32, n*HD/2)
	sin_t := make([]f32, n*HD/2)
	defer delete(cos_t)
	defer delete(sin_t)
	inkling2v_rope_angles(cos_t, sin_t, gh, gw, HD, 10000)
	// CLS (row 0) is position (0, 0): identity.
	for d in 0..<HD/2 {
		testing.expect_value(t, cos_t[d], 1)
		testing.expect_value(t, sin_t[d], 0)
	}
	// Patch (y=1, x=2) is token 1 + 1*3 + 2 = 6 at (pos_w, pos_h) = (3, 2).
	// Pairs 0..1 use pos_w, pairs 2..3 pos_h, with freq 10000^(-2k/4).
	freqs := [2]f64{1, 0.01}
	for d in 0..<HD/2 {
		pos := d < 2 ? 3.0 : 2.0
		angle := pos*freqs[d%2]
		testing.expect(t, abs(f64(cos_t[6*HD/2 + d]) - math.cos(angle)) < 1e-6)
		testing.expect(t, abs(f64(sin_t[6*HD/2 + d]) - math.sin(angle)) < 1e-6)
	}
	// Adjacent pairs: e0 rotates within dims (0, 1) and pair norms hold.
	v := [HD]f32{1, 0, 0, 0, 0, 0, 0, 0}
	rope_adjacent_apply(v[:], cos_t[6*HD/2:][:HD/2], sin_t[6*HD/2:][:HD/2])
	testing.expect(t, abs(v[0] - f32(math.cos(3.0))) < 1e-6)
	testing.expect(t, abs(v[1] - f32(math.sin(3.0))) < 1e-6)
	for d in 2..<HD {
		testing.expect_value(t, v[d], 0)
	}
	state := u32(7)
	u: [HD]f32
	for &x in u {
		x = pseudo(&state)
	}
	r := u
	rope_adjacent_apply(r[:], cos_t[5*HD/2:][:HD/2], sin_t[5*HD/2:][:HD/2])
	for d in 0..<HD/2 {
		before := u[2*d]*u[2*d] + u[2*d + 1]*u[2*d + 1]
		after := r[2*d]*r[2*d] + r[2*d + 1]*r[2*d + 1]
		testing.expect(t, abs(before - after) < 1e-6)
	}
	cls := u
	rope_adjacent_apply(cls[:], cos_t[:HD/2], sin_t[:HD/2])
	testing.expect_value(t, cls, u)
}

// Tiny inkling2v encoder: patch 2, merge 2, image 4 (2x2 position grid),
// width 8, 2 heads of 4, two blocks, ffn 16, projector 32 -> 12 -> 6.
@(private = "file")
INK_N :: 8
@(private = "file")
INK_HEADS :: 2
@(private = "file")
INK_FF :: 16
@(private = "file")
INK_HIDDEN :: 12
@(private = "file")
INK_PROJ :: 6
@(private = "file")
INK_LAYERS :: 2

@(private = "file")
Ink_Block :: struct {
	ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2: []f32,
	q, q_b, k, k_b, v, v_b, o, o_b:       []f32,
	up, up_b, down, down_b:               []f32,
}

@(private = "file")
Ink_Weights :: struct {
	cls, cls_pos, patch, pos, pre_w, pre_b: []f32,
	blocks:                                 [INK_LAYERS]Ink_Block,
	mm1, mm2:                               []f32,
}

@(private = "file")
ink_weights :: proc() -> (w: Ink_Weights) {
	state := u32(4242)
	fill :: proc(count: int, state: ^u32, offset: f32 = 0) -> []f32 {
		out := make([]f32, count, context.temp_allocator)
		for &v in out {
			v = pseudo(state) + offset
		}
		return out
	}
	n := INK_N
	w.cls = fill(n, &state)
	w.cls_pos = fill(n, &state)
	w.patch = fill(n*12, &state)
	w.pos = fill(4*n, &state)
	w.pre_w = fill(n, &state, 1)
	w.pre_b = fill(n, &state)
	for &b in w.blocks {
		b.ln1_w = fill(n, &state, 1)
		b.ln1_b = fill(n, &state)
		b.ln2_w = fill(n, &state, 1)
		b.ln2_b = fill(n, &state)
		b.ls1 = fill(n, &state)
		b.ls2 = fill(n, &state)
		b.q = fill(n*n, &state)
		b.q_b = fill(n, &state)
		b.k = fill(n*n, &state)
		b.k_b = fill(n, &state)
		b.v = fill(n*n, &state)
		b.v_b = fill(n, &state)
		b.o = fill(n*n, &state)
		b.o_b = fill(n, &state)
		b.up = fill(INK_FF*n, &state)
		b.up_b = fill(INK_FF, &state)
		b.down = fill(n*INK_FF, &state)
		b.down_b = fill(n, &state)
	}
	w.mm1 = fill(INK_HIDDEN*4*n, &state)
	w.mm2 = fill(INK_PROJ*INK_HIDDEN, &state)
	return w
}

@(private = "file")
ink_projector_bytes :: proc(w: Ink_Weights, kind: gguf.GGML_Type) -> [dynamic]u8 {
	n := u64(INK_N)
	tensors: [dynamic]Test_Tensor
	tensors.allocator = context.temp_allocator
	append(&tensors,
		Test_Tensor{"v.class_embd", {n}, .F32, w.cls},
		Test_Tensor{"v.class_position_embd.weight", {n}, .F32, w.cls_pos},
		Test_Tensor{"v.patch_embd.weight", {2, 2, 3, n}, kind, w.patch},
		Test_Tensor{"v.position_embd.weight", {n, 4}, .F32, w.pos},
		Test_Tensor{"v.pre_ln.weight", {n}, .F32, w.pre_w},
		Test_Tensor{"v.pre_ln.bias", {n}, .F32, w.pre_b},
	)
	for b, i in w.blocks {
		name :: proc(i: int, s: string) -> string {
			return fmt.tprintf("v.blk.%d.%s", i, s)
		}
		append(&tensors,
			Test_Tensor{name(i, "ln1.weight"), {n}, .F32, b.ln1_w},
			Test_Tensor{name(i, "ln1.bias"), {n}, .F32, b.ln1_b},
			Test_Tensor{name(i, "ln2.weight"), {n}, .F32, b.ln2_w},
			Test_Tensor{name(i, "ln2.bias"), {n}, .F32, b.ln2_b},
			Test_Tensor{name(i, "ls1.weight"), {n}, .F32, b.ls1},
			Test_Tensor{name(i, "ls2.weight"), {n}, .F32, b.ls2},
			Test_Tensor{name(i, "attn_q.weight"), {n, n}, kind, b.q},
			Test_Tensor{name(i, "attn_q.bias"), {n}, .F32, b.q_b},
			Test_Tensor{name(i, "attn_k.weight"), {n, n}, kind, b.k},
			Test_Tensor{name(i, "attn_k.bias"), {n}, .F32, b.k_b},
			Test_Tensor{name(i, "attn_v.weight"), {n, n}, kind, b.v},
			Test_Tensor{name(i, "attn_v.bias"), {n}, .F32, b.v_b},
			Test_Tensor{name(i, "attn_out.weight"), {n, n}, kind, b.o},
			Test_Tensor{name(i, "attn_out.bias"), {n}, .F32, b.o_b},
			Test_Tensor{name(i, "ffn_up.weight"), {n, INK_FF}, kind, b.up},
			Test_Tensor{name(i, "ffn_up.bias"), {INK_FF}, .F32, b.up_b},
			Test_Tensor{name(i, "ffn_down.weight"), {INK_FF, n}, kind, b.down},
			Test_Tensor{name(i, "ffn_down.bias"), {n}, .F32, b.down_b},
		)
	}
	append(&tensors,
		Test_Tensor{"mm.1.weight", {4*n, INK_HIDDEN}, kind, w.mm1},
		Test_Tensor{"mm.2.weight", {INK_HIDDEN, INK_PROJ}, kind, w.mm2},
	)
	kvs := []Test_KV{
		{"general.architecture", "clip"},
		{"clip.projector_type", "inkling2v"},
		{"clip.has_vision_encoder", true},
		{"clip.vision.image_size", u32(4)},
		{"clip.vision.patch_size", u32(2)},
		{"clip.vision.embedding_length", u32(INK_N)},
		{"clip.vision.feed_forward_length", u32(INK_FF)},
		{"clip.vision.block_count", u32(INK_LAYERS)},
		{"clip.vision.attention.head_count", u32(INK_HEADS)},
		{"clip.vision.attention.layernorm_epsilon", f32(1e-5)},
		{"clip.vision.spatial_merge_size", u32(2)},
	}
	return build_gguf(kvs, tensors[:])
}

@(private = "file")
open_ink :: proc(t: ^testing.T, name: string, w: Ink_Weights, kind: gguf.GGML_Type) -> (Projector, bool) {
	bytes := ink_projector_bytes(w, kind)
	defer delete(bytes)
	path, ok := write_temp(t, name, bytes[:])
	if !ok {
		return {}, false
	}
	defer {
		_ = os.remove(path)
		delete(path)
	}
	p, err := open(path)
	if !testing.expectf(t, err == .None, "open %s: %v", name, err) {
		return {}, false
	}
	return p, true
}

// ink_reference is a direct, unoptimized inkling2v forward in f64 for a
// `gh x gw` patch grid of normalized patch rows.
@(private = "file")
ink_reference :: proc(w: Ink_Weights, patches: []f32, gh, gw: int) -> []f64 {
	n := INK_N
	hd := n/INK_HEADS
	n_pos := gh*gw + 1
	ta := context.temp_allocator
	matvec :: proc(dst: []f64, m: []f32, bias: []f32, x: []f64, rows, cols: int) {
		for r in 0..<rows {
			acc := bias != nil ? f64(bias[r]) : 0
			for c in 0..<cols {
				acc += f64(m[r*cols + c])*x[c]
			}
			dst[r] = acc
		}
	}
	ln :: proc(dst, src: []f64, wt, b: []f32) {
		mean, var_ := 0.0, 0.0
		for v in src {
			mean += v
		}
		mean /= f64(len(src))
		for v in src {
			var_ += (v - mean)*(v - mean)
		}
		var_ /= f64(len(src))
		for i in 0..<len(src) {
			dst[i] = (src[i] - mean)/math.sqrt(var_ + 1e-5)*f64(wt[i]) + f64(b[i])
		}
	}
	gelu :: proc(x: f64) -> f64 {
		return 0.5*x*(1 + math.erf(x/math.SQRT_TWO))
	}
	x := make([]f64, n_pos*n, ta)
	for d in 0..<n {
		x[d] = f64(w.cls[d]) + f64(w.cls_pos[d])
	}
	pin := make([]f64, 12, ta)
	for py in 0..<gh {
		for px in 0..<gw {
			t := 1 + py*gw + px
			for i in 0..<12 {
				pin[i] = f64(patches[(py*gw + px)*12 + i])
			}
			matvec(x[t*n:][:n], w.patch, nil, pin, n, 12)
			// Half-pixel bilinear from the 2x2 grid.
			src :: proc(i, target: int) -> (int, int, f64) {
				s := (f64(i) + 0.5)*2/f64(target) - 0.5
				lo := int(math.floor(s))
				hi := lo + 1
				lo = clamp(lo, 0, 1)
				hi = clamp(hi, 0, 1)
				return lo, hi, clamp(s - f64(lo), 0, 1)
			}
			y0, y1, fy := src(py, gh)
			x0, x1, fx := src(px, gw)
			for d in 0..<n {
				at :: proc(pos: []f32, gy, gx, d: int) -> f64 {
					return f64(pos[(gy*2 + gx)*INK_N + d])
				}
				x[t*n + d] += at(w.pos, y0, x0, d)*(1 - fx)*(1 - fy) + at(w.pos, y0, x1, d)*fx*(1 - fy) +
					at(w.pos, y1, x0, d)*(1 - fx)*fy + at(w.pos, y1, x1, d)*fx*fy
			}
		}
	}
	for tk in 0..<n_pos {
		ln(x[tk*n:][:n], x[tk*n:][:n], w.pre_w, w.pre_b)
	}
	rope :: proc(v: []f64, pw, ph: int) {
		hd := len(v)
		for d in 0..<hd/2 {
			k := d < hd/4 ? d : d - hd/4
			pos := d < hd/4 ? pw : ph
			angle := f64(pos)*math.pow(10000.0, -f64(2*k)/f64(hd/2))
			a, b := v[2*d], v[2*d + 1]
			v[2*d] = a*math.cos(angle) - b*math.sin(angle)
			v[2*d + 1] = a*math.sin(angle) + b*math.cos(angle)
		}
	}
	h := make([]f64, n, ta)
	q := make([]f64, n_pos*n, ta)
	k := make([]f64, n_pos*n, ta)
	v := make([]f64, n_pos*n, ta)
	att := make([]f64, n, ta)
	tmp := make([]f64, n, ta)
	ffn := make([]f64, INK_FF, ta)
	for b in w.blocks {
		for tk in 0..<n_pos {
			ln(h, x[tk*n:][:n], b.ln1_w, b.ln1_b)
			matvec(q[tk*n:][:n], b.q, b.q_b, h, n, n)
			matvec(k[tk*n:][:n], b.k, b.k_b, h, n, n)
			matvec(v[tk*n:][:n], b.v, b.v_b, h, n, n)
			pw, ph := 0, 0
			if tk > 0 {
				pw, ph = (tk - 1)%gw + 1, (tk - 1)/gw + 1
			}
			for head in 0..<INK_HEADS {
				rope(q[tk*n + head*hd:][:hd], pw, ph)
				rope(k[tk*n + head*hd:][:hd], pw, ph)
			}
		}
		attn_out := make([]f64, n_pos*n, ta)
		for tk in 0..<n_pos {
			for head in 0..<INK_HEADS {
				scores := make([]f64, n_pos, ta)
				peak := -math.F64_MAX
				for j in 0..<n_pos {
					dot := 0.0
					for d in 0..<hd {
						dot += q[tk*n + head*hd + d]*k[j*n + head*hd + d]
					}
					scores[j] = dot/math.sqrt(f64(hd))
					peak = max(peak, scores[j])
				}
				total := 0.0
				for &s in scores {
					s = math.exp(s - peak)
					total += s
				}
				for d in 0..<hd {
					acc := 0.0
					for j in 0..<n_pos {
						acc += scores[j]/total*v[j*n + head*hd + d]
					}
					att[head*hd + d] = acc
				}
			}
			copy(attn_out[tk*n:][:n], att)
		}
		for tk in 0..<n_pos {
			matvec(tmp, b.o, b.o_b, attn_out[tk*n:][:n], n, n)
			for d in 0..<n {
				x[tk*n + d] += tmp[d]*f64(b.ls1[d])
			}
			ln(h, x[tk*n:][:n], b.ln2_w, b.ln2_b)
			matvec(ffn, b.up, b.up_b, h, INK_FF, n)
			for &f in ffn {
				f = gelu(f)
			}
			matvec(tmp, b.down, b.down_b, ffn, n, INK_FF)
			for d in 0..<n {
				x[tk*n + d] += tmp[d]*f64(b.ls2[d])
			}
		}
	}
	mgh, mgw := gh/2, gw/2
	out := make([]f64, mgh*mgw*INK_PROJ, ta)
	merged := make([]f64, 4*n, ta)
	mid := make([]f64, INK_HIDDEN, ta)
	for i in 0..<mgh {
		for j in 0..<mgw {
			order := [4][2]int{{2*i, 2*j}, {2*i, 2*j + 1}, {2*i + 1, 2*j}, {2*i + 1, 2*j + 1}}
			for yx, s in order {
				tk := 1 + yx[0]*gw + yx[1]
				copy(merged[s*n:][:n], x[tk*n:][:n])
			}
			matvec(mid, w.mm1, nil, merged, INK_HIDDEN, 4*n)
			for &m in mid {
				m = gelu(m)
			}
			matvec(out[(i*mgw + j)*INK_PROJ:][:INK_PROJ], w.mm2, nil, mid, INK_PROJ, INK_HIDDEN)
		}
	}
	return out
}

@(test)
test_inkling2v_encode_matches_reference :: proc(t: ^testing.T) {
	w := ink_weights()
	defer free_all(context.temp_allocator)
	p, ok := open_ink(t, "ternshift_mmproj_inkling2v.gguf", w, .F32)
	if !ok {
		return
	}
	defer close(&p)
	testing.expect_value(t, p.vision.projector_type, Projector_Type.Inkling2V)
	// No image_max_pixels in the file: 1024 merged tokens of 4x4 pixels.
	testing.expect_value(t, p.vision.max_pixels, 1024*4*4)
	testing.expect_value(t, p.vision.projection_dim, INK_PROJ)
	testing.expect_value(t, p.inkling2v.pos_grid, 2)
	testing.expect(t, p.inkling2v.mm1_b == nil && p.inkling2v.mm2_b == nil)

	// 5x3 pads to 8x4: a 2x4 patch grid, 1x2 merged tokens.
	img, _ := image_make(5, 3)
	defer image_destroy(&img)
	for &v, i in img.pixels {
		v = u8((i*53 + 7) % 256)
	}
	enc, err := encode_image(&p, img)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer encoded_image_destroy(&enc)
	testing.expect_value(t, enc.n_tokens, 2)
	testing.expect_value(t, enc.n_embd, INK_PROJ)
	testing.expect_value(t, enc.grid_h, 1)
	testing.expect_value(t, enc.grid_w, 2)
	testing.expect_value(t, enc.n_pos, 2)

	patches := make([]f32, 8*12, context.temp_allocator)
	inkling2v_patchify(patches, img, 8, 4, 2, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD)
	want := ink_reference(w, patches, 2, 4)
	max_abs: f64
	for v, i in enc.embeddings {
		max_abs = max(max_abs, abs(want[i]))
		testing.expectf(t, abs(f64(v) - want[i]) < 1e-4, "[%d] %v != %v", i, v, want[i])
	}
	testing.expect(t, max_abs > 1e-2)

	// F16 matrices load as stored and give the same result.
	p16, ok16 := open_ink(t, "ternshift_mmproj_inkling2v_f16.gguf", w, .F16)
	if !ok16 {
		return
	}
	defer close(&p16)
	testing.expect_value(t, p16.inkling2v.blocks[0].attn_q.dtype, tensor.DType.F16)
	enc16, err16 := encode_image(&p16, img)
	if !testing.expect_value(t, err16, Error.None) {
		return
	}
	defer encoded_image_destroy(&enc16)
	for v, i in enc16.embeddings {
		testing.expectf(t, abs(f64(v) - want[i]) < 1e-2, "f16 [%d] %v != %v", i, v, want[i])
	}
}
