package mmproj

import "core:fmt"
import "core:math"
import "core:testing"
import modeldir "../modeldir"

@(test)
test_lfm3vl_sizes :: proc(t: ^testing.T) {
	MIN :: 65536
	MAX :: LFM3VL_MAX_TOKENS*32*32
	// Multiples of 32 inside the budget keep their size: 8x10 merged tokens.
	cw, ch, ow, oh, capped, ok := lfm3vl_sizes(256, 320, 32, MIN, MAX, 0)
	testing.expect(t, ok && !capped)
	testing.expect_value(t, cw, 256)
	testing.expect_value(t, ch, 320)
	testing.expect_value(t, ow, 256)
	testing.expect_value(t, oh, 320)
	testing.expect_value(t, (ow/32)*(oh/32), 80)

	// Sides round half-even to multiples of 32.
	_, _, ow, oh, capped, ok = lfm3vl_sizes(1000, 700, 32, MIN, MAX, 0)
	testing.expect(t, ok && !capped)
	testing.expect_value(t, ow, 992)
	testing.expect_value(t, oh, 704)

	// image_input_max_pixels downscales first (sides truncated), then smart_resize.
	cw, ch, ow, oh, capped, ok = lfm3vl_sizes(1000, 700, 32, MIN, MAX, 100000)
	testing.expect(t, ok && capped)
	testing.expect_value(t, cw, 377)
	testing.expect_value(t, ch, 264)
	testing.expect_value(t, ow, 384)
	testing.expect_value(t, oh, 256)

	// A small image grows to min_pixels.
	_, _, ow, oh, _, ok = lfm3vl_sizes(64, 64, 32, MIN, MAX, 0)
	testing.expect(t, ok)
	testing.expect_value(t, ow, 256)
	testing.expect_value(t, oh, 256)

	// A huge picture stays within 4096 merged tokens.
	_, _, ow, oh, _, ok = lfm3vl_sizes(8000, 6000, 32, MIN, MAX, 0)
	testing.expect(t, ok)
	testing.expect(t, (ow/32)*(oh/32) <= LFM3VL_MAX_TOKENS && (ow/32)*(oh/32) > 3000)
	testing.expect(t, ow%32 == 0 && oh%32 == 0)

	_, _, _, _, _, ok = lfm3vl_sizes(0, 10, 32, MIN, MAX, 0)
	testing.expect(t, !ok)
}

@(test)
test_lfm3vl_depthwise_conv3 :: proc(t: ^testing.T) {
	// 2x3 grid, 2 channels. Channel 0 has only the centre tap (identity),
	// channel 1 only the top-left tap (shift down-right, zero padded).
	src := []f32{1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60}
	kernel: [18]f32
	kernel[0*9 + 4] = 1
	kernel[1*9 + 0] = 2
	dst: [12]f32
	lfm3vl_depthwise_conv3(dst[:], src, kernel[:], 2, 3, 2)
	want := [12]f32{1, 0, 2, 0, 3, 0, 4, 0, 5, 20, 6, 40}
	for v, i in dst {
		testing.expectf(t, v == want[i], "[%d] %v != %v", i, v, want[i])
	}
}

@(test)
test_lfm3vl_rope_angles :: proc(t: ^testing.T) {
	// head_dim 8: pairs 0,1 follow y, pairs 2,3 follow x.
	cos_t, sin_t: [2*3*4]f32
	lfm3vl_rope_angles(cos_t[:], sin_t[:], 2, 3, 8, 100)
	// token 5 = (y 1, x 2).
	row := 5*4
	testing.expect(t, abs(sin_t[row + 0] - f32(math.sin(1.0))) < 1e-6)
	testing.expect(t, abs(sin_t[row + 1] - f32(math.sin(0.1))) < 1e-6)
	testing.expect(t, abs(sin_t[row + 2] - f32(math.sin(2.0))) < 1e-6)
	testing.expect(t, abs(sin_t[row + 3] - f32(math.sin(0.2))) < 1e-6)
}

// lfm3vl_golden_image is the deterministic 256x320 test picture used to dump
// the llama.cpp reference: `(x*7 + y*13 + c*61 + (x*y)%37) % 256`.
@(private = "file")
lfm3vl_golden_image :: proc() -> Image_RGB {
	img, _ := image_make(256, 320)
	for y in 0..<img.height {
		for x in 0..<img.width {
			for c in 0..<3 {
				img.pixels[(y*img.width + x)*3 + c] = u8((x*7 + y*13 + c*61 + (x*y)%37)%256)
			}
		}
	}
	return img
}

// The reference is llama.cpp 2d69dd657 `llama-mtmd-cli` on the CPU with
// `MTMD_DEBUG_EMBEDDINGS`, mmproj-d1-2B-Q8_0.gguf and the image above.
@(test)
test_lfm3vl_encode_matches_llama_cpp :: proc(t: ^testing.T) {
	path := modeldir.d1_mmproj_path()
	if path == "" {
		return
	}
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	testing.expect_value(t, p.vision.projector_type, Projector_Type.LFM3VL)
	testing.expect_value(t, p.vision.n_head_kv, 8)
	testing.expect_value(t, p.vision.eps, f32(1e-5))
	testing.expect_value(t, len(p.lfm3vl.blocks), 14)
	n_conv := 0
	for b in p.lfm3vl.blocks {
		n_conv += b.is_conv ? 1 : 0
	}
	testing.expect_value(t, n_conv, 8)

	img := lfm3vl_golden_image()
	defer image_destroy(&img)
	enc, eerr := encode_image(&p, img)
	if !testing.expect_value(t, eerr, Error.None) {
		return
	}
	defer encoded_image_destroy(&enc)
	testing.expect_value(t, enc.n_tokens, 80)
	testing.expect_value(t, enc.n_embd, 2048)
	testing.expect_value(t, enc.grid_h, 10)
	testing.expect_value(t, enc.grid_w, 8)
	if enc.n_tokens != 80 || enc.n_embd != 2048 {
		return
	}

	WANT_MEAN :: 0.000134
	WANT_STD :: 0.029511
	Probe :: struct {
		token:  int,
		offset: int,
		values: [8]f32,
	}
	probes := [3]Probe{
		{0, 0, {-0.00180, 0.00358, 0.02376, -0.01410, -0.02820, 0.00238, -0.05164, 0.00442}},
		{41, 0, {0.00167, 0.03589, 0.02033, -0.00436, -0.05338, -0.00431, -0.01915, -0.00789}},
		{79, 2040, {0.01976, 0.07456, -0.00646, 0.03190, -0.02585, 0.02524, 0.02116, -0.05638}},
	}
	mean, sq := 0.0, 0.0
	for v in enc.embeddings {
		mean += f64(v)
	}
	mean /= f64(len(enc.embeddings))
	for v in enc.embeddings {
		sq += (f64(v) - mean)*(f64(v) - mean)
	}
	std := math.sqrt(sq/f64(len(enc.embeddings)))
	testing.expectf(t, abs(mean - WANT_MEAN) < 2e-4, "mean %v != %v", mean, WANT_MEAN)
	testing.expectf(t, abs(std - WANT_STD)/WANT_STD < 0.02, "std %v != %v", std, WANT_STD)
	max_err: f32
	for probe in probes {
		row := enc.embeddings[probe.token*enc.n_embd + probe.offset:][:8]
		for want, i in probe.values {
			max_err = max(max_err, abs(row[i] - want))
		}
	}
	fmt.printfln("lfm3vl golden: mean %.6f std %.6f max probe err %.6f", mean, std, max_err)
	testing.expectf(t, max_err < 4e-3, "max probe err %v", max_err)
}
