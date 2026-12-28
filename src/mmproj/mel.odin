package mmproj

import "core:math"
import "core:simd"
import "core:sync"
import tensor "../tensor"
import tracy "../tracy"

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

@(private = "file")
Mel_Filter :: struct {
	first:   int,
	count:   int,
	weights: [10]f64,
}

@(private = "file")
MEL_COS: [MEL_FREQS][MEL_WINDOW]f64
@(private = "file")
MEL_SIN: [MEL_FREQS][MEL_WINDOW]f64
@(private = "file")
MEL_WINDOW_F64: [MEL_WINDOW]f64
@(private = "file")
MEL_FILTERS: [MEL_BINS]Mel_Filter

@(private = "file")
MEL_TABLES_READY: u32
@(private = "file")
MEL_TABLES_MUTEX: sync.Mutex

@(private = "file")
mel_tables_init :: proc() {
	if sync.atomic_load(&MEL_TABLES_READY) != 0 {
		return
	}
	sync.mutex_lock(&MEL_TABLES_MUTEX)
	defer sync.mutex_unlock(&MEL_TABLES_MUTEX)
	if MEL_TABLES_READY != 0 {
		return
	}
	for index in 0 ..< MEL_WINDOW {
		angle := 2 * math.PI * f64(index) / MEL_WINDOW
		MEL_WINDOW_F64[index] = 0.5 * (1 - math.cos(angle))
	}
	for bin in 0 ..< MEL_FREQS {
		for sample in 0 ..< MEL_WINDOW {
			angle := 2 * math.PI * f64(bin * sample) / MEL_WINDOW
			MEL_COS[bin][sample] = math.cos(angle)
			MEL_SIN[bin][sample] = -math.sin(angle)
		}
	}
	edges := mel_edges()
	for &row, band in MEL_FILTERS {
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
	sync.atomic_store(&MEL_TABLES_READY, 1)
}

@(private = "file")
Mel_Job :: struct {
	samples: []f32,
	dst:     []f32,
	frames:  int,
}

@(private = "file")
mel_frames_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mel_Job)(user_data)
	frames := job.frames
	for frame in start ..< end {
		sample_start := frame * MEL_HOP
		x: [MEL_WINDOW]f64
		for n in 0 ..< MEL_WINDOW {
			index := sample_start + n
			value := f64(job.samples[index]) if index < len(job.samples) else f64(0)
			x[n] = value * MEL_WINDOW_F64[n]
		}
		power: [MEL_FREQS]f64
		for bin in 0 ..< MEL_FREQS {
			re_acc := simd.f64x4(0)
			im_acc := simd.f64x4(0)
			for n := 0; n < MEL_WINDOW; n += 4 {
				xv := simd.from_slice(simd.f64x4, x[n:])
				cv := simd.from_slice(simd.f64x4, MEL_COS[bin][n:])
				sv := simd.from_slice(simd.f64x4, MEL_SIN[bin][n:])
				re_acc = simd.fma(xv, cv, re_acc)
				im_acc = simd.fma(xv, sv, im_acc)
			}
			re := simd.reduce_add_bisect(re_acc)
			im := simd.reduce_add_bisect(im_acc)
			power[bin] = re*re + im*im
		}
		for &row, band in MEL_FILTERS {
			energy: f64
			for weight, offset in row.weights[:row.count] {
				energy += weight * power[row.first + offset]
			}
			job.dst[band*frames + frame] = f32((math.log10(max(energy, 1e-12)) + 4) / 4)
		}
	}
}

// lfm3_audio_mel computes the 128-bin Slaney log-mel spectrogram of 16 kHz
// mono samples into `dst[band*frames + frame]`. It uses a SIMD real DFT
// (201 bins against the 400-point periodic Hann window) and spreads frames
// over `pool` when one is given.
lfm3_audio_mel_pooled :: proc(samples, dst: []f32, pool: ^tensor.Thread_Pool) -> bool {
	tracy.zone("encoder.mel")
	frames := mel_frame_count(len(samples))
	if frames == 0 || len(dst) != MEL_BINS * frames {
		return false
	}
	mel_tables_init()
	job := Mel_Job{samples = samples, dst = dst, frames = frames}
	tensor.parallel_for(pool, frames, rawptr(&job), mel_frames_body)
	return true
}

lfm3_audio_mel :: proc(samples, dst: []f32) -> bool {
	return lfm3_audio_mel_pooled(samples, dst, nil)
}
