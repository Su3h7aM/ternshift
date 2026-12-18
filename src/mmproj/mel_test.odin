package mmproj

import "core:math"
import "core:testing"

@(test)
mel_padding :: proc(t: ^testing.T) {
	testing.expect(t, !lfm3_audio_mel(nil, nil))
	samples: [561]f32
	output: [3 * MEL_BINS]f32
	cases := [][2]int{{1, 1}, {399, 1}, {400, 1}, {401, 2}, {560, 2}, {561, 3}}
	for pair in cases {
		size, frames := pair[0], pair[1]
		testing.expect_value(t, mel_frame_count(size), frames)
		dst := output[:frames * MEL_BINS]
		testing.expect(t, !lfm3_audio_mel(samples[:size], dst[1:]))
		testing.expect(t, lfm3_audio_mel(samples[:size], dst))
		for value in dst {
			testing.expect_value(t, value, -2)
		}
	}
}

@(test)
mel_llama_cpp_2d69dd657 :: proc(t: ^testing.T) {
	samples: [801]f32
	for &sample, index in samples {
		pos := f64(index)
		sample = f32(0.5 * math.sin(pos * 0.003 * pos) + 0.2 * math.sin(pos * 0.17) +
		             0.01 * f64(index * index * 13 % 37 - 18))
	}
	output: [4 * MEL_BINS]f32
	testing.expect(t, lfm3_audio_mel(samples[:], output[:]))
	low, high := output[0], output[0]
	sum: f64
	for value in output {
		low, high = min(low, value), max(high, value)
		sum += f64(value)
	}
	testing.expect(t, abs(low - -0.846407056) < 1e-4)
	testing.expect(t, abs(high - 1.28902769) < 1e-4)
	testing.expect(t, abs(sum / len(output) - 0.480127358) < 1e-4)
	golden := []struct {index: int, value: f32}{
		{0, -0.0918023586}, {1, -0.61082077}, {6, -0.748842716}, {22, -0.514559507},
		{31, 0.339493692}, {52, 0.417090595}, {125, -0.147161722}, {208, 1.00588226},
		{291, 0.407914042}, {332, 1.04055476}, {399, 0.851559043}, {480, 0.772413909},
		{510, 1.15652525}, {511, 0.769439042},
	}
	max_err: f32
	for point in golden {
		max_err = max(max_err, abs(output[point.index] - point.value))
	}
	testing.expectf(t, max_err < 1e-4, "max error %g", max_err)
}
