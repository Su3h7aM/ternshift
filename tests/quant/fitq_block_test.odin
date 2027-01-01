package quant

import "core:testing"

@(test)
test_fitq_a8_block_size_rules :: proc(t: ^testing.T) {
	// Whole-token mode uses the full width, also for a non-power-of-two width.
	testing.expect_value(t, fitq_a8_effective_block_size(256, FITQ_A8_WHOLE_TOKEN), 256)
	testing.expect_value(t, fitq_a8_effective_block_size(384, FITQ_A8_WHOLE_TOKEN), 384)
	// Explicit block sizes keep the requested size and cap the largest power-of-two divisor.
	testing.expect_value(t, fitq_a8_effective_block_size(256, 64), 64)
	testing.expect_value(t, fitq_a8_effective_block_size(256, 16), 16)
	testing.expect_value(t, fitq_a8_effective_block_size(48, 128), 16)
	// Zero uses the default of 128.
	testing.expect_value(t, fitq_a8_effective_block_size(256, 0), 128)

	words := make([]u32, 4 * 16 * FITQ_SPECS[.FQ4].words_per_tile)
	defer delete(words)
	s_row := make([]f32, 64)
	defer delete(s_row)
	for &s in s_row {
		s = 1.0
	}
	mat := Fitq_Matrix{
		code          = .FQ4,
		n             = 64,
		k             = 256,
		unit          = 0.5,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = FITQ_A8_WHOLE_TOKEN,
		streams       = words,
		s_row         = s_row,
	}
	testing.expect(t, fitq_valid_matrix(&mat))

	mat.a8_block_size = 32
	testing.expect(t, fitq_valid_matrix(&mat))
	for bad in ([]int{-2, 8, 12, 24}) {
		mat.a8_block_size = bad
		testing.expectf(t, !fitq_valid_matrix(&mat), "block size %d must be invalid", bad)
	}
}
