package cpu

// Row-major `plain8` linear matrix (`u` in [0, 255], `q = u - 128`).
Fitq_Plain8 :: struct {
	n:         int,
	k:         int,
	s_row:     []f32,
	rot_in:    int,
	rot_out:   int,
	sign_in:   []u32,
	out_signs: []u32,
	q:         []u8,
}
