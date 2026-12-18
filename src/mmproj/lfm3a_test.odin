package mmproj

import "core:math"
import "core:os"
import "core:testing"
import modeldir "../modeldir"

@(test)
test_lfm3a_output_rows :: proc(t: ^testing.T) {
	testing.expect_value(t, lfm3a_output_rows(0), 0)
	testing.expect_value(t, lfm3a_output_rows(1), 1)
	testing.expect_value(t, lfm3a_output_rows(8), 1)
	testing.expect_value(t, lfm3a_output_rows(9), 2)
	testing.expect_value(t, lfm3a_output_rows(1100), 138)
	testing.expect_value(t, lfm3a_output_rows(3000), 375)
}

// A depthwise stage run over two pieces with the left column carried must
// match one pass over the whole input, as llama.cpp's streaming state does.
@(test)
test_lfm3a_conv_down_carries_left_column :: proc(t: ^testing.T) {
	FRAMES :: 8
	FREQ :: 6
	CH :: 3
	src: [FRAMES*FREQ*CH]f32
	for &v, i in src {
		v = f32((i*37)%23) - 11
	}
	w: [9*CH]f32
	for &v, i in w {
		v = f32((i*13)%7) - 3
	}
	b := [CH]f32{0.5, -1, 2}
	FO :: (FREQ - 1)/2 + 1
	whole: [FRAMES/2*FO*CH]f32
	left: [FREQ*CH]f32
	lfm3a_conv_down(whole[:], src[:], left[:], w[:], b[:], FRAMES, FREQ, CH, CH, true)

	pieces: [FRAMES/2*FO*CH]f32
	carried: [FREQ*CH]f32
	half := FRAMES/2
	lfm3a_conv_down(pieces[:], src[:half*FREQ*CH], carried[:], w[:], b[:], half, FREQ, CH, CH, true)
	lfm3a_conv_down(pieces[half/2*FO*CH:], src[half*FREQ*CH:], carried[:], w[:], b[:], half, FREQ, CH, CH, true)
	testing.expect(t, whole == pieces)
	testing.expect(t, left == carried)

	// Output (t=0, f=0, c=0) by hand: zero left column, frequency pad at -1.
	want := b[0]
	for kt in 1..<3 {
		for kf in 1..<3 {
			want += w[kf*3 + kt]*src[((kt - 1)*FREQ + (kf - 1))*CH]
		}
	}
	testing.expect_value(t, whole[0], want)
}

// Golden from llama.cpp 2d69dd657e5e (CPU, `mtmd_encode_chunk` on
// testdata/audio/jfk.wav with mmproj-LFM3-Audio-2B-Q8_0.gguf).
@(private = "file")
LFM3A_JFK_ROWS :: 138
@(private = "file")
LFM3A_JFK_MEAN :: f64(-0.00080200)
@(private = "file")
LFM3A_JFK_STD :: f64(0.04947399)
@(private = "file")
LFM3A_JFK_GOLDEN := [3]struct {
	row:    int,
	values: [8]f32,
}{
	{0, {-0.055978, -0.232105, -0.010356, -0.009463, -0.087224, -0.104365, -0.055096, -0.156188}},
	{69, {0.059964, 0.003979, 0.072713, -0.020322, 0.023973, -0.007555, -0.047052, 0.045162}},
	{137, {0.017154, -0.002161, 0.063661, 0.120081, 0.026501, -0.009867, -0.045813, 0.057886}},
}

@(test)
test_lfm3a_encoder_matches_llama_cpp :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return
	}
	data, read_err := os.read_entire_file_from_path("testdata/audio/jfk.wav", context.allocator)
	if !testing.expect(t, read_err == nil, "testdata/audio/jfk.wav is missing") {
		return
	}
	defer delete(data)
	pcm, wav_err := decode_wav(data)
	testing.expect_value(t, wav_err, Audio_Error.None)
	defer pcm_destroy(&pcm)
	testing.expect_value(t, pcm.sample_rate, 16000)

	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	testing.expect_value(t, p.audio.n_head_kv, 4)
	testing.expect_value(t, p.audio.window_size, 32)
	testing.expect_value(t, p.audio.eps, f32(1e-5))

	enc, enc_err := encode_audio(&p, pcm.samples)
	if !testing.expect_value(t, enc_err, Error.None) {
		return
	}
	defer encoded_audio_destroy(&enc)
	testing.expect_value(t, enc.n_tokens, LFM3A_JFK_ROWS)
	testing.expect_value(t, enc.n_embd, 2048)
	sum, sum2: f64
	for v in enc.embeddings {
		sum += f64(v)
		sum2 += f64(v)*f64(v)
	}
	count := f64(len(enc.embeddings))
	mean := sum/count
	std := math.sqrt(sum2/count - mean*mean)
	testing.expectf(t, abs(mean - LFM3A_JFK_MEAN) < 2e-3, "mean %v, llama.cpp %v", mean, LFM3A_JFK_MEAN)
	testing.expectf(t, abs(std - LFM3A_JFK_STD) < 0.01*LFM3A_JFK_STD, "std %v, llama.cpp %v", std, LFM3A_JFK_STD)
	for golden in LFM3A_JFK_GOLDEN {
		row := enc.embeddings[golden.row*enc.n_embd:][:8]
		for want, i in golden.values {
			testing.expectf(t, abs(row[i] - want) < 0.01, "row %d[%d] = %v, llama.cpp %v", golden.row, i, row[i], want)
		}
	}
}
