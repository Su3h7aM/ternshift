package model

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import "../mmproj"
import gguf "../gguf"
import "../modeldir"
import "../vk"

@(private = "file")
Lfm3a_Vk_Fixture :: struct {
	ctx:       vk.Compute_Context,
	projector: mmproj.Projector,
	depth:     mmproj.LFM3A_Depth,
	engine:    LFM3A_Vk_Engine,
	opened:    bool,
}

@(private = "file")
lfm3a_vk_fixture_open :: proc(t: ^testing.T, f: ^Lfm3a_Vk_Fixture) -> bool {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return false
	}
	if err := vk.vk_init(&f.ctx); err != .None {
		return false
	}
	proj, err := mmproj.open(path)
	if !testing.expect_value(t, err, mmproj.Error.None) {
		vk.vk_destroy(&f.ctx)
		return false
	}
	f.projector = proj
	depth, derr := mmproj.lfm3a_depth_load(&f.projector)
	if !testing.expect_value(t, derr, mmproj.Error.None) {
		mmproj.close(&f.projector)
		f.projector = {}
		vk.vk_destroy(&f.ctx)
		return false
	}
	f.depth = depth
	if ierr := lfm3a_vk_init(&f.engine, &f.ctx, &f.projector, &f.depth); ierr != .None {
		testing.expectf(t, false, "lfm3a vk init: %s", vk.vk_error_string(ierr))
		mmproj.lfm3a_depth_destroy(&f.depth)
		mmproj.close(&f.projector)
		f.projector = {}
		vk.vk_destroy(&f.ctx)
		return false
	}
	f.opened = true
	return true
}

@(private = "file")
lfm3a_vk_fixture_close :: proc(f: ^Lfm3a_Vk_Fixture) {
	if !f.opened {
		return
	}
	lfm3a_vk_destroy(&f.engine)
	mmproj.lfm3a_depth_destroy(&f.depth)
	mmproj.close(&f.projector)
	vk.vk_destroy(&f.ctx)
	f^ = {}
}

@(test)
test_lfm3a_vk_depth_matches_cpu :: proc(t: ^testing.T) {
	f: Lfm3a_Vk_Fixture
	if !lfm3a_vk_fixture_open(t, &f) {
		return
	}
	defer lfm3a_vk_fixture_close(&f)
	hidden := make([]f32, f.depth.n_llm)
	defer delete(hidden)
	for &v, i in hidden {
		v = math.sin(f32(i)*0.37)
	}
	codes := [mmproj.LFM3A_DEPTH_CODEBOOKS]i32{11, -1, 300, -1, -1, 77, -1, -1, -1, 1000, -1, 5}
	count := f.depth.n_cb*f.depth.n_vocab
	want := make([]f32, count)
	defer delete(want)
	got := make([]f32, count)
	defer delete(got)
	if !testing.expect_value(t, mmproj.lfm3a_depth_logits(&f.depth, hidden, codes[:], want), mmproj.Error.None) {
		return
	}
	if !testing.expect_value(t, lfm3a_vk_depth_logits(&f.engine, hidden, codes[:], got), vk.Vk_Error.None) {
		return
	}
	dot, norm_got, norm_want, scale: f64
	for v, index in got {
		w := want[index]
		dot += f64(v)*f64(w)
		norm_got += f64(v)*f64(v)
		norm_want += f64(w)*f64(w)
		scale = max(scale, math.abs(f64(w)))
		if !testing.expectf(t, !math.is_nan(v) && !math.is_inf(v), "logit %d is not finite: %v", index, v) {
			return
		}
	}
	cosine := dot/math.sqrt(norm_got*norm_want)
	worst: f64
	for v, index in got {
		worst = max(worst, math.abs(f64(v - want[index]))/max(scale, 1))
	}
	testing.expectf(t, cosine >= 0.999, "vk/cpu depthformer logits cosine %v worst %v", cosine, worst)
}

@(test)
test_lfm3a_vk_depth_teacher_forced_matches_golden :: proc(t: ^testing.T) {
	f: Lfm3a_Vk_Fixture
	if !lfm3a_vk_fixture_open(t, &f) {
		return
	}
	defer lfm3a_vk_fixture_close(&f)
	raw, read_err := os.read_entire_file_from_path("testdata/audio/lfm3a_tts_hidden0.f32", context.allocator)
	if !testing.expect(t, read_err == nil && len(raw) == 2048*4, "testdata/audio/lfm3a_tts_hidden0.f32 is missing") {
		return
	}
	defer delete(raw)
	hidden := slice.reinterpret([]f32, raw)
	greedy := f.depth.sampling
	greedy.temp = 0
	rng: mmproj.MT19937
	mmproj.mt19937_seed(&rng, 42)
	codes: [12]i32
	is_eos, serr := lfm3a_vk_depth_sample_frame(&f.engine, &rng, greedy, hidden, nil, codes[:], nil)
	if !testing.expect_value(t, serr, vk.Vk_Error.None) {
		return
	}
	testing.expect(t, !is_eos)
	want := [12]i32{591, 603, 1632, 689, 1200, 399, 98, 1621, 1080, 1044, 1460, 1753}
	testing.expectf(t, codes == want, "got %v, golden %v", codes, want)
}

@(test)
test_lfm3a_vk_codec_matches_cpu :: proc(t: ^testing.T) {
	f: Lfm3a_Vk_Fixture
	if !lfm3a_vk_fixture_open(t, &f) {
		return
	}
	defer lfm3a_vk_fixture_close(&f)
	frames := 4
	codes := make([]i32, frames*mmproj.LFM3A_CODEC_CODEBOOKS, context.temp_allocator)
	// A steady high-amplitude frame keeps the recurrent codec stable enough
	// for sample parity while wrapping the 64-row K/V ring many times.
	for frame in 0 ..< frames {
		for cb in 0 ..< mmproj.LFM3A_CODEC_CODEBOOKS {
			codes[frame*mmproj.LFM3A_CODEC_CODEBOOKS + cb] = i32((cb*17 + 3) % 2016)
		}
	}
	cpu_polar, cerr := mmproj.lfm3a_codec_polar(&f.projector, codes)
	if !testing.expect_value(t, cerr, mmproj.Error.None) {
		return
	}
	defer delete(cpu_polar)
	vk_polar, verr := lfm3a_vk_codec_polar(&f.engine, codes)
	if !testing.expect_value(t, verr, vk.Vk_Error.None) {
		return
	}
	defer delete(vk_polar)
	if !testing.expect_value(t, len(vk_polar), len(cpu_polar)) {
		return
	}
	cpu_pcm, pok := mmproj.lfm3a_istft(cpu_polar)
	if !testing.expect(t, pok) {
		return
	}
	defer mmproj.pcm_destroy(&cpu_pcm)
	vk_pcm, vok := mmproj.lfm3a_istft(vk_polar)
	if !testing.expect(t, vok) {
		return
	}
	defer mmproj.pcm_destroy(&vk_pcm)
	pcm_err: f32
	for v, index in vk_pcm.samples {
		pcm_err = max(pcm_err, abs(v - cpu_pcm.samples[index]))
	}
	// Both backends quantize codec activations to Q8 with different rounding
	// order; measured max 0.0219 on these frames (PCM range +-1).
	testing.expectf(t, pcm_err < 3e-2, "vk/cpu codec pcm max error %g", pcm_err)
}

// The GPU codec stream state advances across calls: decoding one frame at a
// time matches a single batch call for the same frame sequence.
@(test)
test_lfm3a_vk_codec_stream_matches_batch :: proc(t: ^testing.T) {
	f: Lfm3a_Vk_Fixture
	if !lfm3a_vk_fixture_open(t, &f) {
		return
	}
	defer lfm3a_vk_fixture_close(&f)
	frames := 3
	codes := make([]i32, frames*mmproj.LFM3A_CODEC_CODEBOOKS, context.temp_allocator)
	for frame in 0 ..< frames {
		for cb in 0 ..< mmproj.LFM3A_CODEC_CODEBOOKS {
			codes[frame*mmproj.LFM3A_CODEC_CODEBOOKS + cb] = i32((frame*97 + cb*31 + 5) % 2016)
		}
	}
	batch, berr := lfm3a_vk_codec_polar(&f.engine, codes)
	if !testing.expect_value(t, berr, vk.Vk_Error.None) {
		return
	}
	defer delete(batch)
	per_frame := mmproj.LFM3A_CODEC_FRAME_STACK*2*mmproj.ISTFT_BINS
	stream := make([]f32, len(batch))
	defer delete(stream)
	if rerr := lfm3a_vk_codec_reset(&f.engine); rerr != .None {
		testing.expectf(t, false, "codec reset: %s", vk.vk_error_string(rerr))
		return
	}
	for frame in 0 ..< frames {
		code_slice := codes[frame*mmproj.LFM3A_CODEC_CODEBOOKS:][:mmproj.LFM3A_CODEC_CODEBOOKS]
		out_slice := stream[frame*per_frame:][:per_frame]
		if serr := lfm3a_vk_codec_chunk(&f.engine, code_slice, out_slice); serr != .None {
			testing.expectf(t, false, "codec stream frame %d: %s", frame, vk.vk_error_string(serr))
			return
		}
	}
	max_err: f32
	for v, index in stream {
		max_err = max(max_err, abs(v - batch[index]))
	}
	testing.expectf(t, max_err < 1e-2, "codec stream vs batch max error %g", max_err)
}

// The Vulkan encoder must match the CPU encoder at cosine > 0.999: the same
// stored Q8_0/F32 weights, downsampler, 17-layer LFM stack and projector, with
// only the F16 encoder KV cache rounding between them.
@(test)
test_lfm3a_vk_encoder_matches_cpu :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	data, read_err := os.read_entire_file_from_path("testdata/audio/jfk.wav", context.allocator)
	if !testing.expect(t, read_err == nil) {
		return
	}
	defer delete(data)
	pcm, wav_err := mmproj.decode_wav(data)
	if !testing.expect_value(t, wav_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&pcm)
	projector, proj_err := mmproj.open(mmproj_path)
	if !testing.expect_value(t, proj_err, mmproj.Error.None) {
		return
	}
	defer mmproj.close(&projector)
	cpu, cpu_err := mmproj.encode_audio(&projector, pcm.samples)
	if !testing.expect_value(t, cpu_err, mmproj.Error.None) {
		return
	}
	defer mmproj.encoded_audio_destroy(&cpu)

	file, open_err := gguf.open(path, .Auto)
	if !testing.expect_value(t, open_err, gguf.Error.None) {
		return
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if !testing.expect_value(t, load_err, LFM3_Error.None) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	ex: LFM3_Vk_Executor
	if err := lfm3_vk_init(&ex, &weights, LFM3_Vk_Options{max_seq = 512, max_batch = 512}); err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return
	}
	defer lfm3_vk_destroy(&ex)
	if err := lfm3a_vk_init_audio(&ex, &projector); err != .None {
		fmt.printfln("audio encoder init failed: %s", lfm3_vk_error_string(err))
		return
	}
	rows, enc_err := lfm3a_vk_encode_audio_device(&ex, &projector, pcm.samples)
	if !testing.expect_value(t, enc_err, LFM3_Vk_Error.None) {
		return
	}
	got, got_rows, dl_err := lfm3a_vk_download_embeddings(&ex, context.allocator)
	if !testing.expect_value(t, dl_err, LFM3_Vk_Error.None) {
		return
	}
	defer delete(got, context.allocator)
	testing.expect_value(t, rows, cpu.n_tokens)
	testing.expect_value(t, got_rows, cpu.n_tokens)
	if len(got) != len(cpu.embeddings) {
		return
	}
	dot, na, nb: f64
	for v, i in got {
		c := cpu.embeddings[i]
		dot += f64(v) * f64(c)
		na += f64(v) * f64(v)
		nb += f64(c) * f64(c)
	}
	cos := dot / math.sqrt(na * nb)
	testing.expectf(t, cos > 0.999, "encoder cosine %v below 0.999", cos)
}

// Long TTS audio (>30 s, >2048 STFT positions) decodes through the streaming
// codec ring on both CPU and Vulkan and agrees over the whole stream.
@(test)
test_lfm3a_vk_codec_long_audio_matches_cpu :: proc(t: ^testing.T) {
	f: Lfm3a_Vk_Fixture
	if !lfm3a_vk_fixture_open(t, &f) {
		return
	}
	defer lfm3a_vk_fixture_close(&f)
	frames := 400 // 32 s at 80 ms per codec frame.
	codes := make([]i32, frames*mmproj.LFM3A_CODEC_CODEBOOKS, context.temp_allocator)
	// A steady high-amplitude frame keeps the recurrent codec stable enough
	// for sample parity while wrapping the 64-row K/V ring many times.
	for frame in 0 ..< frames {
		for cb in 0 ..< mmproj.LFM3A_CODEC_CODEBOOKS {
			codes[frame*mmproj.LFM3A_CODEC_CODEBOOKS + cb] = i32((cb*17 + 3) % 2016)
		}
	}
	frame_codes :: proc(codes: []i32, frame: int) -> []i32 {
		return codes[frame*mmproj.LFM3A_CODEC_CODEBOOKS:][:mmproj.LFM3A_CODEC_CODEBOOKS]
	}
	cpu_sink: LFM3A_Codec_Sink
	lfm3a_codec_sink_init(&cpu_sink, &f.projector)
	defer lfm3a_codec_sink_destroy(&cpu_sink)
	for frame in 0 ..< frames {
		if !testing.expect(t, lfm3a_codec_sink_handle(&cpu_sink, frame_codes(codes, frame), false)) {
			return
		}
	}
	if !testing.expect(t, lfm3a_codec_sink_finish(&cpu_sink)) {
		return
	}
	testing.expect_value(t, len(cpu_sink.samples), frames*1920)
	testing.expect(t, roundtrip_rms_long(cpu_sink.samples[:]) > 0.001)

	vk_sink: LFM3A_Codec_Sink
	lfm3a_codec_sink_init(&vk_sink, &f.projector)
	defer lfm3a_codec_sink_destroy(&vk_sink)
	vk_sink.vk_engine = &f.engine
	for frame in 0 ..< frames {
		if !testing.expect(t, lfm3a_codec_sink_handle(&vk_sink, frame_codes(codes, frame), false)) {
			return
		}
	}
	if !testing.expect(t, lfm3a_codec_sink_finish(&vk_sink)) {
		return
	}
	testing.expect_value(t, len(vk_sink.samples), frames*1920)
	if !testing.expect_value(t, len(vk_sink.samples), len(cpu_sink.samples)) {
		return
	}
	testing.expect(t, roundtrip_rms_long(vk_sink.samples[:]) > 0.001)
	worst: f32
	for v, idx in vk_sink.samples {
		worst = max(worst, abs(v - cpu_sink.samples[idx]))
	}
	testing.expectf(t, worst < 5e-2, "long vk/cpu codec pcm max error %g", worst)
	for v in vk_sink.samples {
		if !testing.expectf(t, !math.is_nan(v) && !math.is_inf(v), "long vk codec produced a non-finite sample") {
			return
		}
	}
}

@(private = "file")
roundtrip_rms_long :: proc(samples: []f32) -> f64 {
	sum2: f64
	for sample in samples {
		v := f64(sample)
		sum2 += v*v
	}
	return math.sqrt(sum2 / f64(max(len(samples), 1)))
}
