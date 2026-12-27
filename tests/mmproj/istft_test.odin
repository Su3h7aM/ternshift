package mmproj

import "core:math"
import "core:testing"

@(test)
lfm3a_fsq_dequant_table :: proc(t: ^testing.T) {
	// LiquidCodec FSQ levels [8, 7, 6, 6] (product 2016), as converted by
	// llama.cpp conversion/lfm3.py: value = ((code / basis) % level - level/2)
	// / (level/2) with integer division.
	levels := [FSQ_LEVELS]int{8, 7, 6, 6}
	basis := [FSQ_LEVELS]int{1, 8, 56, 336}
	codebook := make([]f32, FSQ_LEVELS * FSQ_N_CODES)
	defer delete(codebook)
	for code in 0 ..< FSQ_N_CODES {
		for dim in 0 ..< FSQ_LEVELS {
			level := levels[dim]
			half := level / 2
			codebook[code * FSQ_LEVELS + dim] = f32(f64((code / basis[dim]) % level - half) / f64(half))
		}
	}
	value: [4]f32
	testing.expect(t, lfm3a_fsq_dequant(codebook[:], 0, value[:]))
	for v in value {
		testing.expect_value(t, v, -1)
	}
	testing.expect(t, lfm3a_fsq_dequant(codebook[:], 1, value[:]))
	testing.expect_value(t, value[0], -0.75)
	testing.expect_value(t, value[1], -1)
	testing.expect(t, lfm3a_fsq_dequant(codebook[:], 2015, value[:]))
	testing.expect_value(t, value[0], 0.75)
	testing.expect_value(t, value[1], 1)
	testing.expect_value(t, value[2], f32(2.0 / 3.0))
	testing.expect_value(t, value[3], f32(2.0 / 3.0))
	testing.expect(t, !lfm3a_fsq_dequant(codebook[:], -1, value[:]))
	testing.expect(t, !lfm3a_fsq_dequant(codebook[:], FSQ_N_CODES, value[:]))
	testing.expect(t, !lfm3a_fsq_dequant(codebook[:len(codebook) - 1], 0, value[:]))
	testing.expect(t, !lfm3a_fsq_dequant(codebook[:], 0, value[:3]))

	codes := []int{0, 1, 2015}
	frame: [12]f32
	testing.expect(t, lfm3a_fsq_frame(codebook[:], codes, frame[:]))
	testing.expect_value(t, frame[0], -1)
	testing.expect_value(t, frame[4], -0.75)
	testing.expect_value(t, frame[8], 0.75)
	testing.expect(t, !lfm3a_fsq_frame(codebook[:], codes, frame[:8]))
	testing.expect(t, !lfm3a_fsq_frame(codebook[:], []int{0, 2016, 1}, frame[:]))
}

@(private = "file")
fft_complex :: proc(input: []complex128, output: []complex128, roots: []complex128, stride: int) {
	size := len(output)
	if size == 5 || size == 25 {
		for &value, bin in output {
			value = 0
			for sample in 0 ..< size {
				value += input[sample * stride] * roots[(sample * bin % size) * stride]
			}
		}
		return
	}
	half := size / 2
	fft_complex(input, output[:half], roots, stride * 2)
	fft_complex(input[stride:], output[half:], roots, stride * 2)
	for bin in 0 ..< half {
		even := output[bin]
		odd := output[bin + half] * roots[bin * stride]
		output[bin], output[bin + half] = even + odd, even - odd
	}
}

@(private = "file")
fft_roots :: proc(roots: []complex128) {
	for &root, index in roots {
		angle := 2 * math.PI * f64(index) / f64(len(roots))
		root = complex(math.cos(angle), -math.sin(angle))
	}
}

@(private = "file")
test_fft_roots :: proc() -> [ISTFT_N_FFT]complex128 {
	roots: [ISTFT_N_FFT]complex128
	fft_roots(roots[:])
	return roots
}

@(test)
lfm3a_istft_golden :: proc(t: ^testing.T) {
	frames := 8
	frame_values := 2 * ISTFT_BINS
	polar := make([]f32, frames * frame_values)
	defer delete(polar)
	for frame in 0 ..< frames {
		base := frame * frame_values
		for bin in 0 ..< ISTFT_BINS {
			mag_index := (frame * 7919 + bin * 104729) % 1009
			phase_index := (frame * 3571 + bin * 65537) % 997
			polar[base + bin] = f32(-2.0 + 2.5 * f64(mag_index) / 1009.0)
			polar[base + ISTFT_BINS + bin] = f32(-math.PI + 2 * math.PI * f64(phase_index) / 997.0)
		}
	}
	pcm, ok := lfm3a_istft(polar)
	testing.expect(t, ok)
	defer pcm_destroy(&pcm)
	testing.expect_value(t, pcm.sample_rate, AUDIO_OUT_SAMPLE_RATE)
	testing.expect_value(t, len(pcm.samples), frames * ISTFT_HOP)

	golden := []struct {
		index: int,
		value: f32,
	}{
		{0, 0.000987495295703411},
		{1, 0.0013853136915713549},
		{319, 0.006623995024710894},
		{320, -0.014079681597650051},
		{479, -0.004092009272426367},
		{480, -0.002892104210332036},
		{600, -0.007482117507606745},
		{1000, 0.001899818074889481},
		{1500, -0.0033917499240487814},
		{2000, 0.002551720943301916},
		{2559, -0.014247773215174675},
	}
	max_err: f32
	for point in golden {
		max_err = max(max_err, abs(pcm.samples[point.index] - point.value))
	}
	testing.expectf(t, max_err < 1e-4, "max error %g", max_err)

	sum: f64
	rms: f64
	low, high := pcm.samples[0], pcm.samples[0]
	for sample in pcm.samples {
		low, high = min(low, sample), max(high, sample)
		sum += f64(sample)
		rms += f64(sample) * f64(sample)
	}
	rms = math.sqrt(rms / f64(len(pcm.samples)))
	testing.expect(t, abs(f32(rms) - 0.015852518379688263) < 1e-4)
	testing.expect(t, abs(low - -0.2127922773361206) < 1e-4)
	testing.expect(t, abs(high - 0.25178852677345276) < 1e-4)
	testing.expect(t, abs(sum - 0.10696208073613889) < 1e-3)
}

@(test)
lfm3a_istft_roundtrip :: proc(t: ^testing.T) {
	length := 6 * ISTFT_HOP
	samples := make([]f32, length)
	defer delete(samples)
	for &sample, index in samples {
		pos := f64(index)
		sample = f32(0.4 * math.sin(2 * math.PI * 440 * pos / 24000) +
		             0.2 * math.cos(2 * math.PI * 1234 * pos / 24000) + 0.05)
	}
	roots := test_fft_roots()
	window: [ISTFT_N_FFT]f32
	for index in 0 ..< ISTFT_N_FFT {
		angle := 2 * math.PI * f64(index) / ISTFT_N_FFT
		window[index] = f32(0.5 * (1 - math.cos(angle)))
	}
	frames := (length + ISTFT_HOP - 1) / ISTFT_HOP
	frame_values := 2 * ISTFT_BINS
	polar := make([]f32, frames * frame_values)
	defer delete(polar)
	for frame in 0 ..< frames {
		input: [ISTFT_N_FFT]complex128
		start := frame * ISTFT_HOP - ISTFT_TRIM
		for index in 0 ..< ISTFT_N_FFT {
			source := start + index
			if source >= 0 && source < length {
				input[index] = complex(f64(samples[source]) * f64(window[index]), 0)
			}
		}
		spectrum: [ISTFT_N_FFT]complex128
		fft_complex(input[:], spectrum[:], roots[:], 1)
		base := frame * frame_values
		for bin in 0 ..< ISTFT_BINS {
			value := spectrum[bin]
			mag := max(math.sqrt(real(value) * real(value) + imag(value) * imag(value)), 1e-30)
			polar[base + bin] = f32(math.ln(mag))
			polar[base + ISTFT_BINS + bin] = f32(math.atan2(imag(value), real(value)))
		}
	}
	pcm, ok := lfm3a_istft(polar)
	testing.expect(t, ok)
	defer pcm_destroy(&pcm)
	testing.expect_value(t, len(pcm.samples), frames * ISTFT_HOP)
	max_err: f32
	for sample, index in samples {
		max_err = max(max_err, abs(pcm.samples[index] - sample))
	}
	testing.expectf(t, max_err < 1e-4, "roundtrip max error %g", max_err)

	// Streaming calls remove the head padding across the first two frames and
	// flush emits the tail; a reset starts a fresh utterance identical to a
	// fresh state.
	state: Istft
	istft_init(&state)
	out: [ISTFT_HOP]f32
	counts: [8]int
	for frame in 0 ..< frames {
		count, processed := istft_process_polar_frame(&state,
			polar[frame * frame_values:][:frame_values], out[:])
		testing.expect(t, processed)
		counts[frame] = count
	}
	testing.expect_value(t, counts[0], 0)
	testing.expect_value(t, counts[1], ISTFT_HOP - (ISTFT_TRIM - ISTFT_HOP))
	for frame in 2 ..< frames {
		testing.expect_value(t, counts[frame], ISTFT_HOP)
	}
	tail: [ISTFT_N_FFT - ISTFT_HOP]f32
	flushed, ok_flush := istft_flush(&state, tail[:])
	testing.expect(t, ok_flush)
	testing.expect_value(t, flushed, ISTFT_N_FFT - ISTFT_HOP)
	istft_reset(&state)
	testing.expect_value(t, state.padding, ISTFT_TRIM)
	for index in 0 ..< ISTFT_N_FFT {
		testing.expect_value(t, state.overlap[index], 0)
		testing.expect_value(t, state.window_sum[index], 0)
	}

	// Invalid input shapes and output storage are rejected.
	_, empty_ok := lfm3a_istft(nil)
	testing.expect(t, !empty_ok)
	_, partial_ok := lfm3a_istft(polar[:frame_values - 1])
	testing.expect(t, !partial_ok)
	_, small_out := istft_process_polar_frame(&state, polar[:frame_values], out[:3])
	testing.expect(t, !small_out)
	_, bad_polar := istft_process_polar_frame(&state, polar[:3], out[:])
	testing.expect(t, !bad_polar)
	_, small_tail := istft_flush(&state, tail[:3])
	testing.expect(t, !small_tail)
}
