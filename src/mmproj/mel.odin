package mmproj

import "core:math"

MEL_BINS :: 128
MEL_WINDOW :: 400
MEL_HOP :: 160
MEL_FREQS :: MEL_WINDOW / 2 + 1

mel_frame_count :: proc(samples: int) -> int {
	if samples <= 0 {
		return 0
	}
	return 1 + (max(samples - MEL_WINDOW, 0) + MEL_HOP - 1) / MEL_HOP
}

// fft_complex computes an unscaled forward DFT of `size` complex values read
// with `stride` from `input`. `size` must factor as a power of two times 5 or
// 25 (400 = 16*25 for the mel front-end, 1280 = 256*5 for the speech ISTFT);
// `roots` holds exp(-2*pi*i*k/len(roots)).
@(private)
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

@(private)
fft_roots :: proc(roots: []complex128) {
	for &root, index in roots {
		angle := 2 * math.PI * f64(index) / f64(len(roots))
		root = complex(math.cos(angle), -math.sin(angle))
	}
}

@(private)
mel_edges :: proc() -> (edges: [MEL_BINS + 2]f64) {
	step := math.ln(6.4) / 27
	upper := 15 + math.ln(8.0) / step
	for &hz, index in edges {
		mel := upper * f64(index) / (MEL_BINS + 1)
		hz = mel * (1000.0 / 15) if mel < 15 else 1000 * math.exp((mel - 15) * step)
	}
	return
}

lfm3_audio_mel :: proc(samples, dst: []f32) -> bool {
	frames := mel_frame_count(len(samples))
	if frames == 0 || len(dst) != MEL_BINS * frames {
		return false
	}
	window: [MEL_WINDOW]f64
	roots: [MEL_WINDOW]complex128
	for &weight, index in window {
		angle := 2 * math.PI * f64(index) / MEL_WINDOW
		weight = 0.5 * (1 - f64(math.cos(f32(angle))))
	}
	fft_roots(roots[:])
	edges := mel_edges()
	Filter :: struct {
		first: int,
		count: int,
		weights: [10]f64,
	}
	filters: [MEL_BINS]Filter
	for &row, band in filters {
		left, center, right := edges[band], edges[band + 1], edges[band + 2]
		BIN_HZ :: 16000 / MEL_WINDOW
		row.first = int(left / BIN_HZ) + 1
		row.count = min(MEL_FREQS, int(math.ceil(right / BIN_HZ))) - row.first
		for &weight, offset in row.weights[:row.count] {
			hz := f64(row.first + offset) * BIN_HZ
			rise := (hz - left) / (center - left)
			fall := (right - hz) / (right - center)
			weight = max(0, min(rise, fall)) * 2 / (right - left)
		}
	}
	for frame in 0 ..< frames {
		start := frame * MEL_HOP
		input: [MEL_WINDOW]complex128
		for sample, index in samples[start:][:min(MEL_WINDOW, len(samples) - start)] {
			input[index] = complex(f64(sample) * window[index], 0)
		}
		spectrum: [MEL_WINDOW]complex128
		fft_complex(input[:], spectrum[:], roots[:], 1)
		power: [MEL_FREQS]f64
		for &value, bin in power {
			coef := spectrum[bin]
			value = real(coef) * real(coef) + imag(coef) * imag(coef)
		}
		for &row, band in filters {
			energy: f64
			for weight, offset in row.weights[:row.count] {
				energy += weight * power[row.first + offset]
			}
			dst[band * frames + frame] = f32((math.log10(max(energy, 1e-12)) + 4) / 4)
		}
	}
	return true
}
