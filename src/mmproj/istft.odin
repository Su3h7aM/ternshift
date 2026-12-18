package mmproj

import "core:math"

// LFM3-Audio speech output math: FSQ table lookup, polar STFT decoding and
// the host ISTFT of LiquidCodec, following llama.cpp
// `tools/mtmd/models/lfm3a-gen.cpp` (`build_gen_wav`), `mtmd_gen_wav_lfm3a`
// and `mtmd_audio_streaming_istft` in `tools/mtmd/mtmd.cpp` /
// `mtmd-audio.cpp` at commit 2d69dd657e5e.

// Sample rate of the speech decoder output.
AUDIO_OUT_SAMPLE_RATE :: 24000
// STFT geometry of the speech codec: 1280-point Hann frames, 320-sample hop
// (6 STFT frames per 12.5 Hz codec frame, 24 kHz / 320 = 75 frames/s).
ISTFT_N_FFT :: 1280
ISTFT_HOP :: 320
ISTFT_BINS :: ISTFT_N_FFT / 2 + 1
// Centered-STFT padding dropped from the head and the flushed tail.
ISTFT_TRIM :: (ISTFT_N_FFT - ISTFT_HOP) / 2
// FSQ level table: one shared table of `FSQ_N_CODES` code vectors of
// `FSQ_LEVELS` levels each (codes 0..2015; 2016 is end-of-audio).
FSQ_LEVELS :: 4
FSQ_N_CODES :: 2016

// lfm3a_fsq_dequant writes the 4-level vector of `code` from a
// `[FSQ_LEVELS, FSQ_N_CODES]` table (GGML ne order: 4 contiguous values per
// code, code-major). Out-of-range codes and wrong shapes are rejected.
lfm3a_fsq_dequant :: proc(codebook: []f32, code: int, dst: []f32) -> bool {
	if len(codebook) != FSQ_LEVELS * FSQ_N_CODES || len(dst) != FSQ_LEVELS {
		return false
	}
	if code < 0 || code >= FSQ_N_CODES {
		return false
	}
	copy(dst, codebook[code * FSQ_LEVELS:][:FSQ_LEVELS])
	return true
}

// lfm3a_fsq_frame dequantizes one frame of codes into `len(codes) * 4` values
// (12 codes -> 48 values per codec frame).
lfm3a_fsq_frame :: proc(codebook: []f32, codes: []int, dst: []f32) -> bool {
	if len(dst) != len(codes) * FSQ_LEVELS {
		return false
	}
	for code, index in codes {
		if !lfm3a_fsq_dequant(codebook, code, dst[index * FSQ_LEVELS:][:FSQ_LEVELS]) {
			return false
		}
	}
	return true
}

// lfm3a_polar_to_spectrum turns one codec output frame of `2 * ISTFT_BINS`
// values (log-magnitude bins followed by phase bins) into the complex positive
// half-spectrum `exp(mag) * exp(i * phase)`.
lfm3a_polar_to_spectrum :: proc(polar: []f32, spectrum: []complex128) -> bool {
	if len(polar) != 2 * ISTFT_BINS || len(spectrum) != ISTFT_BINS {
		return false
	}
	for bin in 0 ..< ISTFT_BINS {
		mag := math.exp(f64(polar[bin]))
		phase := f64(polar[ISTFT_BINS + bin])
		spectrum[bin] = complex(mag * math.cos(phase), mag * math.sin(phase))
	}
	return true
}

// Istft is the streaming overlap-add inverse STFT state, matching
// llama.cpp's `mtmd_audio_streaming_istft`. Repeat `istft_process_polar_frame`
// for each frame, then `istft_flush` for the tail; call `istft_reset` before
// reusing it for a new utterance.
Istft :: struct {
	initialized: bool,
	overlap:     [ISTFT_N_FFT]f32,
	window_sum:  [ISTFT_N_FFT]f32,
	hann:        [ISTFT_N_FFT]f32,
	roots:       [ISTFT_N_FFT]complex128,
	fft_in:      [ISTFT_N_FFT]complex128,
	fft_out:     [ISTFT_N_FFT]complex128,
	spectrum:    [ISTFT_BINS]complex128,
	padding:     int,
}

// istft_init prepares the periodic Hann window, twiddles and zero state.
istft_init :: proc(state: ^Istft) {
	state.initialized = true
	state.padding = ISTFT_TRIM
	for index in 0 ..< ISTFT_N_FFT {
		angle := 2 * math.PI * f64(index) / ISTFT_N_FFT
		state.hann[index] = f32(0.5 * (1 - math.cos(angle)))
	}
	fft_roots(state.roots[:])
	istft_reset(state)
}

// istft_reset clears the overlap and window-sum buffers and restores the head
// padding counter.
istft_reset :: proc(state: ^Istft) {
	state.overlap = {}
	state.window_sum = {}
	state.padding = ISTFT_TRIM
}

@(private = "file")
istft_normalize :: proc(state: ^Istft, index: int) -> f32 {
	if state.window_sum[index] > 1e-8 {
		return state.overlap[index] / state.window_sum[index]
	}
	return state.overlap[index]
}

// istft_process_polar_frame consumes one `2 * ISTFT_BINS` polar frame and
// writes up to `ISTFT_HOP` output samples to `out` (which must hold at least
// `ISTFT_HOP`). The first frames return fewer samples while the centered-STFT
// head padding is removed. Returns the sample count and whether the arguments
// were valid.
istft_process_polar_frame :: proc(state: ^Istft, polar: []f32, out: []f32) -> (written: int, ok: bool) {
	if !state.initialized || len(polar) != 2 * ISTFT_BINS || len(out) < ISTFT_HOP {
		return 0, false
	}
	if !lfm3a_polar_to_spectrum(polar, state.spectrum[:]) {
		return 0, false
	}
	// IFFT(X) = conj(DFT(conj(X))) / N; only the real part is kept, so the
	// final conjugation is unnecessary. Negative frequencies are the
	// conjugates of the positive bins, as in mtmd_audio_streaming_istft.
	for bin in 0 ..< ISTFT_BINS {
		state.fft_in[bin] = complex(real(state.spectrum[bin]), -imag(state.spectrum[bin]))
	}
	for bin in 1 ..< ISTFT_BINS - 1 {
		state.fft_in[ISTFT_N_FFT - bin] = state.spectrum[bin]
	}
	fft_complex(state.fft_in[:], state.fft_out[:], state.roots[:], 1)

	for index in 0 ..< ISTFT_N_FFT {
		window := state.hann[index]
		state.window_sum[index] += window * window
		state.overlap[index] += f32(real(state.fft_out[index]) / f64(ISTFT_N_FFT)) * window
	}

	remove := min(state.padding, ISTFT_HOP)
	state.padding -= remove
	for index in remove ..< ISTFT_HOP {
		out[written] = istft_normalize(state, index)
		written += 1
	}

	copy(state.overlap[:], state.overlap[ISTFT_HOP:])
	for index in ISTFT_N_FFT - ISTFT_HOP ..< ISTFT_N_FFT {
		state.overlap[index] = 0
	}
	copy(state.window_sum[:], state.window_sum[ISTFT_HOP:])
	for index in ISTFT_N_FFT - ISTFT_HOP ..< ISTFT_N_FFT {
		state.window_sum[index] = 0
	}
	return written, true
}

// istft_flush drains the remaining overlap tail in chunks of at most
// `ISTFT_HOP` samples (so `out` must hold `ISTFT_N_FFT - ISTFT_HOP`).
istft_flush :: proc(state: ^Istft, out: []f32) -> (written: int, ok: bool) {
	tail := ISTFT_N_FFT - ISTFT_HOP
	if !state.initialized || len(out) < tail {
		return 0, false
	}
	remaining := tail
	for remaining > 0 {
		chunk := min(remaining, ISTFT_HOP)
		for index in 0 ..< chunk {
			out[written] = istft_normalize(state, index)
			written += 1
		}
		copy(state.overlap[:], state.overlap[chunk:])
		for index in ISTFT_N_FFT - chunk ..< ISTFT_N_FFT {
			state.overlap[index] = 0
		}
		copy(state.window_sum[:], state.window_sum[chunk:])
		for index in ISTFT_N_FFT - chunk ..< ISTFT_N_FFT {
			state.window_sum[index] = 0
		}
		remaining -= chunk
	}
	return written, true
}

// lfm3a_istft decodes `n_frames` frame-major polar frames (`2 * ISTFT_BINS`
// values each) to 24 kHz mono PCM, removing the centered-STFT head padding
// during frames and the `ISTFT_TRIM` tail after flush, as llama.cpp's
// `mtmd_gen_wav_lfm3a`. The returned `Pcm` owns its buffer under `allocator`.
lfm3a_istft :: proc(polar: []f32, allocator := context.allocator) -> (pcm: Pcm, ok: bool) {
	frame_values := 2 * ISTFT_BINS
	if len(polar) == 0 || len(polar) % frame_values != 0 {
		return {}, false
	}
	frames := len(polar) / frame_values
	max_samples := frames * ISTFT_HOP + (ISTFT_N_FFT - ISTFT_HOP)
	buf, err := make([]f32, max_samples, allocator)
	if err != nil {
		return {}, false
	}
	state: Istft
	istft_init(&state)
	total := 0
	frame_buf: [ISTFT_HOP]f32
	for frame in 0 ..< frames {
		count, processed := istft_process_polar_frame(&state,
			polar[frame * frame_values:][:frame_values], frame_buf[:])
		if !processed {
			delete(buf, allocator)
			return {}, false
		}
		copy(buf[total:], frame_buf[:count])
		total += count
	}
	flush_buf: [ISTFT_N_FFT - ISTFT_HOP]f32
	count, flushed := istft_flush(&state, flush_buf[:])
	if !flushed {
		delete(buf, allocator)
		return {}, false
	}
	copy(buf[total:], flush_buf[:count])
	total += count
	total -= min(total, ISTFT_TRIM)
	samples := buf[:total]
	return Pcm{samples = samples, sample_rate = AUDIO_OUT_SAMPLE_RATE, allocator = allocator}, true
}
