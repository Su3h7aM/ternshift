package mmproj

import "core:math"
import "core:testing"

@(private = "file")
test_put_u16 :: proc(w: ^[dynamic]u8, v: u16) {
	append(w, u8(v), u8(v >> 8))
}

@(private = "file")
test_put_u32 :: proc(w: ^[dynamic]u8, v: u32) {
	append(w, u8(v), u8(v >> 8), u8(v >> 16), u8(v >> 24))
}

@(private = "file")
test_wav_chunk :: proc(w: ^[dynamic]u8, id: string, payload: []u8) {
	append(w, ..transmute([]u8)id)
	test_put_u32(w, u32(len(payload)))
	append(w, ..payload)
	if len(payload) % 2 == 1 {
		append(w, 0)
	}
}

@(private = "file")
test_wav_fmt :: proc(format_tag: u16, channels: int, rate: int, bits: int, extensible: bool) -> []u8 {
	b: [dynamic]u8
	b.allocator = context.temp_allocator
	test_put_u16(&b, 0xFFFE if extensible else format_tag)
	test_put_u16(&b, u16(channels))
	test_put_u32(&b, u32(rate))
	align := channels * (bits / 8)
	test_put_u32(&b, u32(rate * align))
	test_put_u16(&b, u16(align))
	test_put_u16(&b, u16(bits))
	if extensible {
		test_put_u16(&b, 22)
		test_put_u16(&b, u16(bits))
		test_put_u32(&b, 3) // channel mask
		test_put_u16(&b, format_tag)
		append(&b, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71)
	}
	return b[:]
}

@(private = "file")
test_build_wav :: proc(format_tag: u16, channels: int, rate: int, bits: int, frames: int, payload: []u8, extensible := false, odd_chunks := false) -> [dynamic]u8 {
	w: [dynamic]u8
	append(&w, ..transmute([]u8)string("RIFF"))
	test_put_u32(&w, 0) // patched below
	append(&w, ..transmute([]u8)string("WAVE"))
	if odd_chunks {
		junk := [3]u8{1, 2, 3}
		test_wav_chunk(&w, "JUNK", junk[:])
	}
	fmt := test_wav_fmt(format_tag, channels, rate, bits, extensible)
	test_wav_chunk(&w, "fmt ", fmt)
	if odd_chunks {
		info := [5]u8{9, 8, 7, 6, 5}
		test_wav_chunk(&w, "LIST", info[:])
	}
	test_wav_chunk(&w, "data", payload)
	sz := u32(len(w) - 8)
	w[4] = u8(sz)
	w[5] = u8(sz >> 8)
	w[6] = u8(sz >> 16)
	w[7] = u8(sz >> 24)
	_ = frames
	return w
}

@(private = "file")
test_expect_pcm :: proc(t: ^testing.T, pcm: Pcm, expected: []f32) {
	g := f32(0.02)
	if len(pcm.samples) != len(expected) {
		testing.fail_now(t, "length mismatch")
	}
	for i in 0..<len(expected) {
		testing.expectf(t, math.abs(pcm.samples[i] - expected[i]) <= g, "sample %d: got %f want %f", i, pcm.samples[i], expected[i])
	}
}

@(private = "file")
test_pack_pcm :: proc(bits: int, values: []f32, channels: int) -> []u8 {
	n := len(values) * (bits / 8)
	b := make([]u8, n, context.temp_allocator)
	pos := 0
	for v in values {
		scale := f64(u64(1) << u32(bits - 1)) - 1.0
		iv := i32(math.round_f64(f64(v) * scale))
		switch bits {
		case 16:
			b[pos] = u8(iv)
			b[pos + 1] = u8(iv >> 8)
		case 24:
			b[pos] = u8(iv)
			b[pos + 1] = u8(iv >> 8)
			b[pos + 2] = u8(iv >> 16)
		case 32:
			b[pos] = u8(iv)
			b[pos + 1] = u8(iv >> 8)
			b[pos + 2] = u8(iv >> 16)
			b[pos + 3] = u8(iv >> 24)
		}
		pos += bits / 8
	}
	_ = channels
	return b
}

@(test)
audio_wav_decode_formats :: proc(t: ^testing.T) {
	// mono PCM16, with odd extra chunks between fmt and data
	vals := []f32{0, 0.5, -0.5, 1.0, -1.0}
	w := test_build_wav(1, 1, 16000, 16, len(vals), test_pack_pcm(16, vals, 1), odd_chunks = true)
	pcm, err := decode_wav(w[:])
	testing.expect_value(t, err, Audio_Error.None)
	testing.expect_value(t, pcm.sample_rate, 16000)
	test_expect_pcm(t, pcm, vals)
	pcm_destroy(&pcm)
	delete(w)

	// stereo PCM16 averaged to mono
	stereo := []f32{0, 0, 1, -1, 0.5, 0.25}
	w2 := test_build_wav(1, 2, 8000, 16, 3, test_pack_pcm(16, stereo, 2))
	pcm2, err2 := decode_wav(w2[:])
	testing.expect_value(t, err2, Audio_Error.None)
	testing.expect_value(t, pcm2.sample_rate, 8000)
	test_expect_pcm(t, pcm2, []f32{0, 0, 0.375})
	pcm_destroy(&pcm2)
	delete(w2)

	// PCM24
	vals24 := []f32{0, 0.5, -0.5}
	w3 := test_build_wav(1, 1, 44100, 24, len(vals24), test_pack_pcm(24, vals24, 1))
	pcm3, err3 := decode_wav(w3[:])
	testing.expect_value(t, err3, Audio_Error.None)
	test_expect_pcm(t, pcm3, vals24)
	pcm_destroy(&pcm3)
	delete(w3)

	// PCM32
	w4 := test_build_wav(1, 1, 44100, 32, len(vals24), test_pack_pcm(32, vals24, 1))
	pcm4, err4 := decode_wav(w4[:])
	testing.expect_value(t, err4, Audio_Error.None)
	test_expect_pcm(t, pcm4, vals24)
	pcm_destroy(&pcm4)
	delete(w4)

	// IEEE float32
	f32_vals := []f32{0.25, -0.75, 1.5}
	raw := make([]u8, len(f32_vals)*4, context.temp_allocator)
	for v, i in f32_vals {
		bits := transmute(u32)f32(v)
		w16 := raw[i*4:i*4 + 4]
		w16[0] = u8(bits)
		w16[1] = u8(bits >> 8)
		w16[2] = u8(bits >> 16)
		w16[3] = u8(bits >> 24)
	}
	w5 := test_build_wav(3, 1, 24000, 32, len(f32_vals), raw)
	pcm5, err5 := decode_wav(w5[:])
	testing.expect_value(t, err5, Audio_Error.None)
	test_expect_pcm(t, pcm5, f32_vals)
	pcm_destroy(&pcm5)
	delete(w5)


	// WAVE_FORMAT_EXTENSIBLE PCM16
	w6 := test_build_wav(1, 1, 16000, 16, len(vals), test_pack_pcm(16, vals, 1), extensible = true)
	pcm6, err6 := decode_wav(w6[:])
	testing.expect_value(t, err6, Audio_Error.None)
	test_expect_pcm(t, pcm6, vals)
	pcm_destroy(&pcm6)
	delete(w6)
}

@(test)
audio_wav_decode_errors :: proc(t: ^testing.T) {
	vals := []f32{0.1, 0.2}
	payload := test_pack_pcm(16, vals, 1)
	w := test_build_wav(1, 1, 16000, 16, len(vals), payload)

	// truncated data
	_, err := decode_wav(w[:len(w) - 1])
	testing.expect_value(t, err, Audio_Error.Bad_Wav)

	// bad magic
	bad := make([]u8, len(w))
	copy(bad, w[:])
	bad[0] = 'X'
	_, err2 := decode_wav(bad)
	testing.expect_value(t, err2, Audio_Error.Bad_Wav)
	delete(bad)

	// garbage chunk size that runs past the end
	corrupt := make([]u8, len(w))
	copy(corrupt, w[:])
	c := corrupt[12 + 4:12 + 8]
	c[0] = 0
	c[1] = 0
	c[2] = 0xFF
	c[3] = 0xFF
	_, err3 := decode_wav(corrupt)
	testing.expect_value(t, err3, Audio_Error.Bad_Wav)
	delete(corrupt)

	// unsupported format tag
	unsupported := test_build_wav(2, 1, 16000, 16, len(vals), payload)
	_, err4 := decode_wav(unsupported[:])
	testing.expect_value(t, err4, Audio_Error.Unsupported_Format)
	delete(unsupported)

	// CEA-format tag (0xFFFE with subformat 2) is rejected
	not_pcm := test_build_wav(2, 1, 16000, 16, len(vals), payload, extensible = true)
	_, err5 := decode_wav(not_pcm[:])
	testing.expect_value(t, err5, Audio_Error.Unsupported_Format)
	delete(not_pcm)

	// data chunk length not a multiple of block_align
	bad_align_payload := []u8{1, 2, 3}
	wrong_align := test_build_wav(1, 2, 16000, 16, 1, bad_align_payload)
	_, err6 := decode_wav(wrong_align[:])
	testing.expect_value(t, err6, Audio_Error.Bad_Wav)
	delete(wrong_align)

	// channel count 0 rejected
	zero_ch := test_build_wav(1, 0, 16000, 16, 0, nil)
	_, err7 := decode_wav(zero_ch[:])
	testing.expect_value(t, err7, Audio_Error.Unsupported_Format)
	delete(zero_ch)

	delete(w)

}

@(test)
audio_resample_sinc_sine :: proc(t: ^testing.T) {
	in_rate := 48000
	out_rate := 16000
	n_in := 4800
	src := make([]f32, n_in)
	for i in 0..<n_in {
		src[i] = f32(math.sin(2 * math.PI * 440.0 * f64(i) / f64(in_rate)))
	}
	out, err := resample_sinc(src, in_rate, out_rate)
	testing.expect_value(t, err, Audio_Error.None)
	expected_len := n_in * out_rate / in_rate
	testing.expectf(t, abs(len(out) - expected_len) <= 1, "len %d expected ~%d", len(out), expected_len)

	// frequency check via zero crossings, skipping edges
	crossings := 0
	peak: f32 = 0
	for i in 1..<len(out) {
		if (out[i - 1] < 0 && out[i] >= 0) || (out[i - 1] >= 0 && out[i] < 0) {
			crossings += 1
		}
		if math.abs(out[i]) > peak {
			peak = math.abs(out[i])
		}
	}
	duration := f64(len(out)) / f64(out_rate)
	freq := f64(crossings) / 2.0 / duration
	testing.expectf(t, abs(freq - 440.0) < 15.0, "freq %f", freq)
	testing.expectf(t, abs(peak - 1.0) < 0.1, "peak %f", peak)
	delete(out)
	delete(src)

	// same-rate copy
	same, same_err := resample_sinc(src[:8], in_rate, in_rate)
	testing.expect_value(t, same_err, Audio_Error.None)
	testing.expect_value(t, len(same), 8)
	delete(same)
}

@(test)
audio_wav_pcm16_roundtrip :: proc(t: ^testing.T) {
	rate := 24000
	n := 400
	src := make([]f32, n)
	for i in 0..<n {
		src[i] = f32(0.8 * math.sin(2 * math.PI * 300.0 * f64(i) / f64(rate)))
	}
	encoded, err := encode_wav_pcm16(src, rate)
	testing.expect_value(t, err, Audio_Error.None)
	testing.expect_value(t, len(encoded), 44 + n * 2)
	decoded, derr := decode_wav(encoded)
	testing.expect_value(t, derr, Audio_Error.None)
	testing.expect_value(t, decoded.sample_rate, rate)
	testing.expect_value(t, len(decoded.samples), n)
	max_err: f32 = 0
	for i in 0..<n {
		d := math.abs(decoded.samples[i] - src[i])
		if d > max_err {
			max_err = d
		}
	}
	testing.expectf(t, max_err < 1.0 / 16000.0, "roundtrip max error %f", max_err)
	pcm_destroy(&decoded)
	delete(encoded)
	delete(src)
}
