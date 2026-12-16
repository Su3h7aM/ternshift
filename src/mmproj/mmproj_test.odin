package mmproj

import "core:encoding/base64"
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
	scores := make([]f32, n_tok)
	defer {
		delete(q)
		delete(k)
		delete(v)
		delete(out)
		delete(scores)
	}
	for &x, i in q {
		x = f32(i % 5)
	}
	for &x, i in v {
		x = f32(i)
	}
	// Equal keys: every query averages the values of its head.
	attention_full(out, q, k, v, scores, n_tok, n_head, hd, nil)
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
	attention_full(out, q, k, v, scores, n_tok, n_head, hd, nil)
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
