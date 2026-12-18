package mmproj

import "core:math"
import "core:mem"

// Audio sample rate the LFM3-Audio encoder expects.
AUDIO_TARGET_SAMPLE_RATE :: 16000

// MAX_AUDIO_SAMPLES bounds decoded mono samples so a hostile header cannot
// request an unbounded buffer (about 11.5 minutes at 16 kHz or ~67M frames).
MAX_AUDIO_SAMPLES :: 1 << 26

// MAX_WAV_CHANNELS bounds the channel count accepted from a WAV header.
MAX_WAV_CHANNELS :: 32

// RESAMPLE_SINC_MAX_KERNEL matches llama.cpp's cap on the precomputed kernel
// size (rates with a small common divisor would make it huge).
RESAMPLE_SINC_MAX_KERNEL :: 1 << 22

// RESAMPLE_SINC_ZEROS is the number of zero crossings on each side of the
// Hann-windowed sinc kernel, as in torchaudio and llama.cpp mtmd.
RESAMPLE_SINC_ZEROS :: 6

// Audio_Error is the closed set of failures from WAV parsing/encoding or
// resampling.
Audio_Error :: enum {
	None,
	Bad_Wav,
	Unsupported_Format,
	Too_Large,
	Bad_Sample_Rate,
	Out_Of_Memory,
}

// Pcm is mono f32 audio at `sample_rate` Hz. It owns `samples`; release it
// with `pcm_destroy`.
Pcm :: struct {
	samples:     []f32,
	sample_rate: int,
	allocator:   mem.Allocator,
}

// pcm_destroy releases the sample buffer. Destroying a zero value is a no-op.
pcm_destroy :: proc(pcm: ^Pcm) {
	if pcm == nil {
		return
	}
	if pcm.samples != nil {
		delete(pcm.samples, pcm.allocator)
		pcm.samples = nil
	}
}

@(private = "file")
le_u16 :: proc(b: []u8) -> u16 {
	return u16(b[0]) | (u16(b[1]) << 8)
}

@(private = "file")
le_u32 :: proc(b: []u8) -> u32 {
	return u32(b[0]) | (u32(b[1]) << 8) | (u32(b[2]) << 16) | (u32(b[3]) << 24)
}

@(private = "file")
put_le16 :: proc(dst: []u8, v: u16) {
	dst[0] = u8(v)
	dst[1] = u8(v >> 8)
}

@(private = "file")
put_le32 :: proc(dst: []u8, v: u32) {
	dst[0] = u8(v)
	dst[1] = u8(v >> 8)
	dst[2] = u8(v >> 16)
	dst[3] = u8(v >> 24)
}

@(private = "file")
Wav_Format :: struct {
	format_tag:   u16,
	channels:     int,
	sample_rate:  int,
	bits:         int,
	block_align:  int,
}

@(private = "file")
parse_fmt :: proc(chunk: []u8) -> (fmt: Wav_Format, err: Audio_Error) {
	if len(chunk) < 16 {
		return {}, .Bad_Wav
	}
	tag := le_u16(chunk[0:2])
	channels := int(le_u16(chunk[2:4]))
	rate := int(le_u32(chunk[4:8]))
	block_align := int(le_u16(chunk[12:14]))
	bits := int(le_u16(chunk[14:16]))
	if tag == 0xFFFE {
		// WAVE_FORMAT_EXTENSIBLE: cbSize >= 22 and the first 2 bytes of the
		// SubFormat GUID hold the effective format tag; the rest is the fixed
		// KSDATAFORMAT_SUBTYPE tail.
		if len(chunk) < 40 || le_u16(chunk[16:18]) < 22 {
			return {}, .Bad_Wav
		}
		tag = le_u16(chunk[24:26])
		guid_tail := chunk[26:40]
		expected := [14]u8{0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}
		for i in 0..<14 {
			if guid_tail[i] != expected[i] {
				return {}, .Unsupported_Format
			}
		}
	}
	if tag != 1 && tag != 3 {
		return {}, .Unsupported_Format
	}
	if channels < 1 || channels > MAX_WAV_CHANNELS {
		return {}, .Unsupported_Format
	}
	if rate < 1 || rate > 192000 {
		return {}, .Bad_Sample_Rate
	}
	if tag == 1 {
		if bits != 16 && bits != 24 && bits != 32 {
			return {}, .Unsupported_Format
		}
	} else {
		if bits != 32 {
			return {}, .Unsupported_Format
		}
	}
	expected_align := channels * (bits / 8)
	if block_align != expected_align {
		return {}, .Bad_Wav
	}
	return Wav_Format{
		format_tag = tag,
		channels = channels,
		sample_rate = rate,
		bits = bits,
		block_align = block_align,
	}, .None
}

@(private = "file")
decode_sample :: proc(bytes: []u8, format_tag: u16, bits: int) -> f32 {
	if format_tag == 3 {
		return transmute(f32)le_u32(bytes)
	}
	switch bits {
	case 16:
		v := i16(le_u16(bytes))
		return f32(v) / 32768.0
	case 24:
		raw := i32(bytes[0]) | (i32(bytes[1]) << 8) | (i32(bytes[2]) << 16)
		if raw & 0x800000 != 0 {
			raw |= i32(-16777216)
		}
		return f32(raw) / 8388608.0
	case 32:
		v := i32(le_u32(bytes))
		return f32(v) / 2147483648.0
	}
	return 0
}

// decode_wav parses a RIFF/WAVE buffer into mono f32 samples: PCM 16/24/32,
// IEEE float 32 and WAVE_FORMAT_EXTENSIBLE carrying those formats. Extra
// chunks (with odd-size padding) are skipped. Multiple channels are averaged
// to mono.
decode_wav :: proc(data: []u8, allocator := context.allocator) -> (pcm: Pcm, err: Audio_Error) {
	if len(data) < 12 {
		return {}, .Bad_Wav
	}
	if string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return {}, .Bad_Wav
	}
	riff_size := int(le_u32(data[4:8]))
	if riff_size < 4 {
		return {}, .Bad_Wav
	}
	riff_end := 8 + riff_size
	if riff_end > len(data) {
		return {}, .Bad_Wav
	}

	have_fmt := false
	have_data := false
	fmt: Wav_Format
	data_chunk: []u8

	pos := 12
	for pos < riff_end {
		if riff_end - pos < 8 {
			// Trailing padding byte is fine only when empty.
			if riff_end - pos == 1 && data[pos] == 0 {
				break
			}
			return {}, .Bad_Wav
		}
		id := string(data[pos:pos + 4])
		size := int(le_u32(data[pos + 4:pos + 8]))
		pos += 8
		if size < 0 || size > riff_end - pos {
			return {}, .Bad_Wav
		}
		chunk := data[pos:pos + size]
		pos += size
		if size % 2 == 1 && pos < riff_end {
			pos += 1
		}
		switch id {
		case "fmt ":
			if have_fmt {
				return {}, .Bad_Wav
			}
			fmt, err = parse_fmt(chunk)
			if err != .None {
				return {}, err
			}
			have_fmt = true
		case "data":
			if have_data {
				// Concatenate nothing; reject repeated data chunks.
				return {}, .Bad_Wav
			}
			data_chunk = chunk
			have_data = true
		}
	}
	if !have_fmt || !have_data {
		return {}, .Bad_Wav
	}
	if len(data_chunk) % fmt.block_align != 0 {
		return {}, .Bad_Wav
	}
	n_frames := len(data_chunk) / fmt.block_align
	if n_frames > MAX_AUDIO_SAMPLES {
		return {}, .Too_Large
	}

	samples, oom := make([]f32, n_frames, allocator)
	if oom != nil {
		return {}, .Out_Of_Memory
	}
	bytes_per_sample := fmt.bits / 8
	inv_channels := f32(1.0) / f32(fmt.channels)
	for f in 0..<n_frames {
		frame := data_chunk[f*fmt.block_align:(f + 1)*fmt.block_align]
		sum := f32(0)
		for c in 0..<fmt.channels {
			off := c * bytes_per_sample
			sum += decode_sample(frame[off:off + bytes_per_sample], fmt.format_tag, fmt.bits)
		}
		samples[f] = sum * inv_channels
	}
	return Pcm{samples = samples, sample_rate = fmt.sample_rate, allocator = allocator}, .None
}

@(private = "file")
gcd :: proc(a, b: int) -> int {
	x, y := a, b
	for y != 0 {
		x, y = y, x % y
	}
	return x
}

@(private = "file")
resample_sinc_width :: proc(n_old, n_new: int) -> int {
	lo := min(n_old, n_new)
	return int(math.ceil(f64(RESAMPLE_SINC_ZEROS) * f64(n_old) / (f64(lo) * 0.99)))
}

// resample_sinc resamples mono audio from `rate` to `target`, matching
// llama.cpp's torchaudio-compatible resampler: a Hann-windowed sinc over 6
// zero crossings cut at 0.99 of the lower Nyquist, one kernel per output
// phase, periodic with n_old/n_new.
resample_sinc :: proc(pcm: []f32, rate, target: int, allocator := context.allocator) -> (out: []f32, err: Audio_Error) {
	if rate < 1 || target < 1 {
		return nil, .Bad_Sample_Rate
	}
	if len(pcm) == 0 {
		return make([]f32, 0, allocator), .None
	}
	if rate == target {
		dup, oom := make([]f32, len(pcm), allocator)
		if oom != nil {
			return nil, .Out_Of_Memory
		}
		copy(dup, pcm)
		return dup, .None
	}

	g := gcd(rate, target)
	n_old := rate / g
	n_new := target / g
	zeros := f64(RESAMPLE_SINC_ZEROS)
	cut := f64(min(n_old, n_new)) * 0.99
	width := resample_sinc_width(n_old, n_new)
	n_tap := 2*width + n_old

	if n_new < 0 || n_tap < 0 || f64(n_new) * f64(n_tap) > f64(RESAMPLE_SINC_MAX_KERNEL) {
		return nil, .Too_Large
	}
	kernel, koom := make([]f32, n_new*n_tap, context.temp_allocator)
	if koom != nil {
		return nil, .Out_Of_Memory
	}
	defer delete(kernel, context.temp_allocator)

	pi := f64(3.14159265358979323846)
	for j in 0..<n_new {
		for k in 0..<n_tap {
			t := (-f64(j)/f64(n_new) + f64(k-width)/f64(n_old)) * cut
			t = max(-zeros, min(zeros, t))
			window := math.pow(math.cos(t * pi / zeros / 2), 2)
			t *= pi
			sinc := f64(1.0)
			if t != 0 {
				sinc = math.sin(t) / t
			}
			kernel[j*n_tap + k] = f32(sinc * window * cut / f64(n_old))
		}
	}

	n_out := int(math.ceil(f64(n_new) * f64(len(pcm)) / f64(n_old)))
	if n_out < 0 || n_out > MAX_AUDIO_SAMPLES {
		return nil, .Too_Large
	}
	made, oom := make([]f32, n_out, allocator)
	if oom != nil {
		return nil, .Out_Of_Memory
	}
	out = made
	n_frames := len(pcm)/n_old + 1
	n_in := len(pcm)
	for f in 0..<n_frames {
		for j in 0..<n_new {
			idx_out := f*n_new + j
			if idx_out >= n_out {
				break
			}
			sum := f64(0)
			for k in 0..<n_tap {
				i := f*n_old + k - width
				if i >= 0 && i < n_in {
					sum += f64(pcm[i]) * f64(kernel[j*n_tap + k])
				}
			}
			out[idx_out] = f32(sum)
		}
	}
	return out, .None
}

// encode_pcm16 encodes mono f32 samples as raw little-endian signed 16-bit
// PCM (the `pcm` response format of the speech endpoint). It owns the returned
// bytes with `allocator`.
encode_pcm16 :: proc(samples: []f32, allocator := context.allocator) -> (out: []u8, err: Audio_Error) {
	if len(samples) > MAX_AUDIO_SAMPLES {
		return nil, .Too_Large
	}
	made, oom := make([]u8, len(samples)*2, allocator)
	if oom != nil {
		return nil, .Out_Of_Memory
	}
	out = made
	for i in 0..<len(samples) {
		s := samples[i]
		if math.is_nan(s) {
			s = 0
		}
		s = max(-1.0, min(1.0, s))
		v := i32(math.round_f64(f64(s) * 32767.0))
		v = max(-32768, min(32767, v))
		put_le16(out[2*i:2*i + 2], u16(i16(v)))
	}
	return out, .None
}

// encode_wav_pcm16 encodes mono f32 samples as a 16-bit PCM WAV in memory
// (the format used for TTS output at 24 kHz). It owns the returned bytes with
// `allocator`.
encode_wav_pcm16 :: proc(samples: []f32, sample_rate: int, allocator := context.allocator) -> (out: []u8, err: Audio_Error) {
	if sample_rate < 1 || sample_rate > 192000 {
		return nil, .Bad_Sample_Rate
	}
	if len(samples) > MAX_AUDIO_SAMPLES {
		return nil, .Too_Large
	}
	data_bytes := u64(len(samples)) * 2
	total := u64(44) + data_bytes
	if total > u64(max(u32)) {
		return nil, .Too_Large
	}
	made, oom := make([]u8, int(total), allocator)
	if oom != nil {
		return nil, .Out_Of_Memory
	}
	out = made
	copy(out[0:4], "RIFF")
	put_le32(out[4:8], u32(total - 8))
	copy(out[8:12], "WAVE")
	copy(out[12:16], "fmt ")
	put_le32(out[16:20], 16)
	put_le16(out[20:22], 1)
	put_le16(out[22:24], 1)
	put_le32(out[24:28], u32(sample_rate))
	put_le32(out[28:32], u32(sample_rate * 2))
	put_le16(out[32:34], 2)
	put_le16(out[34:36], 16)
	copy(out[36:40], "data")
	put_le32(out[40:44], u32(data_bytes))
	for i in 0..<len(samples) {
		s := samples[i]
		if math.is_nan(s) {
			s = 0
		}
		s = max(-1.0, min(1.0, s))
		v := i32(math.round_f64(f64(s) * 32767.0))
		v = max(-32768, min(32767, v))
		put_le16(out[44 + 2*i:46 + 2*i], u16(i16(v)))
	}
	return out, .None
}
