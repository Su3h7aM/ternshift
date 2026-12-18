package mmproj

import "core:math"
import "core:os"
import "core:path/filepath"
import "core:testing"
import modeldir "../modeldir"

@(test)
test_lfm3a_codec_shape_counts :: proc(t: ^testing.T) {
	testing.expect_value(t, lfm3a_codec_stft_frames(0), 0)
	testing.expect_value(t, lfm3a_codec_stft_frames(1), 6)
	testing.expect_value(t, lfm3a_codec_stft_frames(7), 42)
	testing.expect_value(t, lfm3a_codec_pcm_samples(0), 0)
	testing.expect_value(t, lfm3a_codec_pcm_samples(1), 1920)
	testing.expect_value(t, lfm3a_codec_pcm_samples(7), 7*1920)
	testing.expect_value(t, lfm3a_codec_stft_frames(7)*ISTFT_HOP, lfm3a_codec_pcm_samples(7))
}

@(private = "file")
Codec_KV :: struct {
	key:   string,
	value: union {
		u32,
		bool,
		string,
	},
}

@(private = "file")
Codec_Tensor :: struct {
	name:   string,
	dims:   []u64,
	values: []f32,
}

@(private = "file")
codec_put :: proc(w: ^[dynamic]u8, value: u64, size: int) {
	for i in 0 ..< size {
		append(w, u8(value >> (8*u64(i))))
	}
}

@(private = "file")
codec_put_text :: proc(w: ^[dynamic]u8, text: string) {
	codec_put(w, u64(len(text)), 8)
	append(w, ..transmute([]u8)text)
}

@(private = "file")
codec_pad :: proc(w: ^[dynamic]u8, align: int) {
	for len(w)%align != 0 {
		append(w, 0)
	}
}

@(private = "file")
codec_gguf_bytes :: proc(kvs: []Codec_KV, tensors: []Codec_Tensor) -> [dynamic]u8 {
	w: [dynamic]u8
	append(&w, ..transmute([]u8)string("GGUF"))
	codec_put(&w, 3, 4)
	codec_put(&w, u64(len(tensors)), 8)
	codec_put(&w, u64(len(kvs)), 8)
	for kv in kvs {
		codec_put_text(&w, kv.key)
		switch v in kv.value {
		case u32:
			codec_put(&w, 4, 4)
			codec_put(&w, u64(v), 4)
		case bool:
			codec_put(&w, 7, 4)
			codec_put(&w, v ? 1 : 0, 1)
		case string:
			codec_put(&w, 8, 4)
			codec_put_text(&w, v)
		}
	}
	offset := 0
	for tensor in tensors {
		codec_put_text(&w, tensor.name)
		codec_put(&w, u64(len(tensor.dims)), 4)
		for dim in tensor.dims {
			codec_put(&w, dim, 8)
		}
		codec_put(&w, 0, 4) // F32
		codec_put(&w, u64(offset), 8)
		offset += len(tensor.values)*4
		offset = (offset + 31) & ~int(31)
	}
	codec_pad(&w, 32)
	for tensor in tensors {
		for value in tensor.values {
			codec_put(&w, u64(transmute(u32)value), 4)
		}
		codec_pad(&w, 32)
	}
	return w
}

@(private = "file")
codec_write_temp :: proc(t: ^testing.T, name: string, data: []u8) -> (string, bool) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return "", false
	}
	defer delete(dir)
	path, join_err := filepath.join([]string{dir, name}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join: %v", join_err) {
		return "", false
	}
	if err := os.write_entire_file(path, data); err != nil {
		testing.expectf(t, false, "write %s: %v", path, err)
		delete(path)
		return "", false
	}
	return path, true
}

@(test)
test_lfm3a_codec_loader_rejects_missing_and_bad_shape :: proc(t: ^testing.T) {
	kvs := []Codec_KV{
		{"general.architecture", "clip"},
		{"clip.audio.projector_type", "lfm3a"},
		{"clip.gen.audio.projector_type", "lfm3a_gen"},
		{"clip.has_gen_audio_encoder", true},
	}
	empty := codec_gguf_bytes(kvs, nil)
	defer delete(empty)
	path, ok := codec_write_temp(t, "lfm3a_codec_missing.gguf", empty[:])
	if !ok {
		return
	}
	p1, err1 := open(path)
	_ = os.remove(path)
	delete(path)
	testing.expect_value(t, err1, Error.Missing_Tensor)
	close(&p1)

	// The FSQ level table must be [4, 2016]; a short table is rejected by the
	// checked tensor view before any other codec tensor is read.
	values := make([]f32, 4*2015, context.temp_allocator)
	tensors := []Codec_Tensor{
		{"a.gen.wav.quant.first.codebook.weight", {4, FSQ_N_CODES - 1}, values},
	}
	bad := codec_gguf_bytes(kvs, tensors)
	defer delete(bad)
	path, ok = codec_write_temp(t, "lfm3a_codec_bad_shape.gguf", bad[:])
	if !ok {
		return
	}
	p2, err2 := open(path)
	_ = os.remove(path)
	delete(path)
	testing.expect_value(t, err2, Error.Bad_Tensor_Shape)
	close(&p2)

	// A file whose generator projector type is not lfm3a_gen still opens for
	// inspection but has no codec weights.
	other_kvs := []Codec_KV{
		{"general.architecture", "clip"},
		{"clip.audio.projector_type", "lfm3a"},
		{"clip.gen.audio.projector_type", "other_gen"},
		{"clip.has_gen_audio_encoder", true},
	}
	other := codec_gguf_bytes(other_kvs, nil)
	defer delete(other)
	path, ok = codec_write_temp(t, "lfm3a_codec_other_gen.gguf", other[:])
	if !ok {
		return
	}
	p3, err3 := open(path)
	_ = os.remove(path)
	delete(path)
	testing.expect_value(t, err3, Error.None)
	defer close(&p3)
	testing.expect(t, p3.lfm3a_codec.blocks == nil)
	_, dec_err := lfm3a_codec_decode(&p3, []i32{0})
	testing.expect_value(t, dec_err, Error.Unsupported_Encoder)
}

@(test)
test_lfm3a_codec_decode_rejects_without_weights :: proc(t: ^testing.T) {
	_, err := lfm3a_codec_decode(nil, []i32{0})
	testing.expect_value(t, err, Error.Unsupported_Encoder)
	empty: Projector
	_, err = lfm3a_codec_decode(&empty, []i32{0})
	testing.expect_value(t, err, Error.Unsupported_Encoder)
}

// Golden from llama.cpp 2d69dd657e5e (CPU, `mtmd_gen_audio_process` GEN_WAV,
// one codec frame per call then flush) on mmproj-LFM3-Audio-2B-Q8_0.gguf:
// 4 frames of codes `(frame*131 + cb*47 + 11) % 2016`, 12 codes per frame.
@(private = "file")
LFM3A_CODEC_GOLDEN_FRAMES :: 4
@(private = "file")
LFM3A_CODEC_GOLDEN_MEAN :: f64(0.000218499077389)
@(private = "file")
LFM3A_CODEC_GOLDEN_RMS :: f64(0.0315552031973)
@(private = "file")
LFM3A_CODEC_GOLDEN_MIN :: f64(-0.126297131181)
@(private = "file")
LFM3A_CODEC_GOLDEN_MAX :: f64(0.116807311773)
@(private = "file")
LFM3A_CODEC_GOLDEN := []struct {
	index: int,
	value: f32,
}{
	{0, -0.012018289417},
	{1, -0.00980060175061},
	{319, -0.0535789169371},
	{320, -0.051277346909},
	{1066, 0.0481051392853},
	{1440, 0.0371544547379},
	{1919, -0.0185898654163},
	{1920, -0.0200551152229},
	{2880, -0.0267652310431},
	{3839, -0.0187176428735},
	{5000, -0.0354847759008},
	{7000, -0.00122924742755},
}

@(test)
test_lfm3a_codec_decoder_matches_llama_cpp :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return
	}
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	testing.expect(t, .Gen_Audio in p.modalities)
	testing.expect_value(t, len(p.lfm3a_codec.blocks), 8)
	testing.expect_value(t, len(p.lfm3a_codec.fsq_codebook), FSQ_LEVELS*FSQ_N_CODES)
	testing.expect_value(t, p.lfm3a_codec.out_proj.rows, 2*ISTFT_BINS)
	testing.expect_value(t, p.lfm3a_codec.out_proj.cols, LFM3A_CODEC_EMBD)
	testing.expect(t, p.lfm3a_codec.blocks[0].is_conv)
	testing.expect(t, !p.lfm3a_codec.blocks[2].is_conv)
	testing.expect_value(t, len(p.lfm3a_codec.blocks[0].conv_dw), LFM3A_CODEC_L_CACHE*LFM3A_CODEC_EMBD)

	codes := make([]i32, LFM3A_CODEC_GOLDEN_FRAMES*LFM3A_CODEC_CODEBOOKS, context.temp_allocator)
	for frame in 0..<LFM3A_CODEC_GOLDEN_FRAMES {
		for cb in 0..<LFM3A_CODEC_CODEBOOKS {
			codes[frame*LFM3A_CODEC_CODEBOOKS + cb] = i32((frame*131 + cb*47 + 11) % 2016)
		}
	}
	pcm, dec_err := lfm3a_codec_decode(&p, codes)
	if !testing.expect_value(t, dec_err, Error.None) {
		return
	}
	defer pcm_destroy(&pcm)
	testing.expect_value(t, pcm.sample_rate, AUDIO_OUT_SAMPLE_RATE)
	testing.expect_value(t, len(pcm.samples), lfm3a_codec_pcm_samples(LFM3A_CODEC_GOLDEN_FRAMES))

	sum, sum2, low, high: f64
	for sample in pcm.samples {
		v := f64(sample)
		sum += v
		sum2 += v*v
		low = min(low, v)
		high = max(high, v)
	}
	count := f64(len(pcm.samples))
	mean := sum/count
	rms := math.sqrt(sum2/count)
	testing.expectf(t, abs(mean - LFM3A_CODEC_GOLDEN_MEAN) < 1e-4, "mean %v, llama.cpp %v", mean, LFM3A_CODEC_GOLDEN_MEAN)
	testing.expectf(t, abs(rms - LFM3A_CODEC_GOLDEN_RMS) < 2e-4, "rms %v, llama.cpp %v", rms, LFM3A_CODEC_GOLDEN_RMS)
	testing.expectf(t, abs(low - LFM3A_CODEC_GOLDEN_MIN) < 1e-3, "min %v, llama.cpp %v", low, LFM3A_CODEC_GOLDEN_MIN)
	testing.expectf(t, abs(high - LFM3A_CODEC_GOLDEN_MAX) < 1e-3, "max %v, llama.cpp %v", high, LFM3A_CODEC_GOLDEN_MAX)
	for point in LFM3A_CODEC_GOLDEN {
		got := pcm.samples[point.index]
		testing.expectf(t, abs(got - point.value) < 1e-3, "sample[%d] = %v, llama.cpp %v", point.index, got, point.value)
	}

	wav, wav_err := lfm3a_codec_decode_wav(&p, codes)
	if !testing.expect_value(t, wav_err, Error.None) {
		return
	}
	defer delete(wav)
	testing.expect(t, len(wav) == 44 + 2*len(pcm.samples))
	decoded, decode_err := decode_wav(wav)
	if !testing.expect_value(t, decode_err, Audio_Error.None) {
		return
	}
	defer pcm_destroy(&decoded)
	testing.expect_value(t, decoded.sample_rate, AUDIO_OUT_SAMPLE_RATE)
	testing.expect_value(t, len(decoded.samples), len(pcm.samples))
	for point in LFM3A_CODEC_GOLDEN {
		testing.expectf(t, abs(decoded.samples[point.index] - point.value) < 1e-3,
			"wav sample[%d] = %v, llama.cpp %v", point.index, decoded.samples[point.index], point.value)
	}
}

@(test)
test_lfm3a_codec_stream_matches_batch_decode :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return
	}
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	codes := make([]i32, LFM3A_CODEC_GOLDEN_FRAMES*LFM3A_CODEC_CODEBOOKS, context.temp_allocator)
	for frame in 0..<LFM3A_CODEC_GOLDEN_FRAMES {
		for cb in 0..<LFM3A_CODEC_CODEBOOKS {
			codes[frame*LFM3A_CODEC_CODEBOOKS + cb] = i32((frame*131 + cb*47 + 11) % 2016)
		}
	}
	batch, berr := lfm3a_codec_decode(&p, codes, context.temp_allocator)
	if !testing.expect_value(t, berr, Error.None) {
		return
	}
	defer pcm_destroy(&batch)
	stream: LFM3A_Codec_Stream
	serr := lfm3a_codec_stream_init(&stream, &p, LFM3A_CODEC_GOLDEN_FRAMES*LFM3A_CODEC_FRAME_STACK, context.temp_allocator)
	if !testing.expect_value(t, serr, Error.None) {
		return
	}
	defer lfm3a_codec_stream_destroy(&stream)
	out: [dynamic]f32
	defer delete(out)
	frame_out: [ISTFT_HOP*LFM3A_CODEC_FRAME_STACK]f32
	for frame in 0..<LFM3A_CODEC_GOLDEN_FRAMES {
		written, ferr := lfm3a_codec_stream_frame(&stream, codes[frame*LFM3A_CODEC_CODEBOOKS:][:LFM3A_CODEC_CODEBOOKS], frame_out[:])
		if !testing.expect_value(t, ferr, Error.None) {
			return
		}
		append(&out, ..frame_out[:written])
	}
	tail: [ISTFT_N_FFT - ISTFT_HOP]f32
	tail_written, tail_ok := lfm3a_codec_stream_finish(&stream, tail[:])
	if !testing.expect(t, tail_ok) {
		return
	}
	append(&out, ..tail[:tail_written])
	if !testing.expect_value(t, len(out), len(batch.samples)) {
		return
	}
	worst: f32
	for index in 0..<len(out) {
		worst = max(worst, abs(out[index] - batch.samples[index]))
	}
	testing.expectf(t, worst < 1e-5, "streaming codec differs from batch decode by %v", worst)
}
