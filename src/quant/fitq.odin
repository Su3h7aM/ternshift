package quant

import "core:math"

// Shared FITQ 2.0 constants for the packed 16x16 tile format.
FITQ_TILE_SIDE             :: 16
FITQ_TILE_ELEMENTS         :: FITQ_TILE_SIDE * FITQ_TILE_SIDE
FITQ_FQ2P5_WORDS           :: 20
FITQ_FQ2P5_TILE_BYTES      :: FITQ_FQ2P5_WORDS * 4
FITQ_FQ3_WORDS             :: 24
FITQ_FQ3_TILE_BYTES        :: FITQ_FQ3_WORDS * 4
FITQ_A8_DEFAULT_BLOCK_SIZE :: 128
FITQ_A8_FLOOR              :: f32(1e-8)

// Frozen 32-bit hash multiplier tables shared by every FITQ 2.0 code.
@(rodata)
FITQ_K0 := [4]u32{0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423}

@(rodata)
FITQ_K1 := [4]u32{0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37}

// Fitq_Family selects the coarse decode formula.
Fitq_Family :: enum u8 {
	Q2,
	Q3,
}

// Fitq_Code identifies one immutable FITQ 2.0 code definition.
Fitq_Code :: enum u8 {
	FQ2P5,
	FQ3,
}

// Fitq_Spec holds the fixed properties of one code.
Fitq_Spec :: struct {
	name:           string,
	family:         Fitq_Family,
	v:              int,
	l:              int,
	ks_c:           int,
	f_bits:         int,
	sc:             u32,
	delta:          u32,
	words_per_tile: int,
	coarse_words:   int,
	fine_words:     int,
	q_max:          u8,
	centre:         f32,
	default_unit:   f32,
}

@(rodata)
FITQ_SPECS := [Fitq_Code]Fitq_Spec {
	.FQ2P5 = {
		name           = "fq2p5",
		family         = .Q3,
		v              = 4,
		l              = 32,
		ks_c           = 10,
		f_bits         = 0,
		sc             = 1,
		delta          = 0,
		words_per_tile = 20,
		coarse_words   = 20,
		fine_words     = 0,
		q_max          = 45,
		centre         = 22.5,
		default_unit   = 0.13025465607643127, // IEEE-754 binary32 0x3E05617A
	},
	.FQ3 = {
		name           = "fq3",
		family         = .Q2,
		v              = 4,
		l              = 32,
		ks_c           = 8,
		f_bits         = 1,
		sc             = 1,
		delta          = 8,
		words_per_tile = 24,
		coarse_words   = 16,
		fine_words     = 8,
		q_max          = 38,
		centre         = 19.0,
		default_unit   = 0.14904826879501343, // IEEE-754 binary32 0x3E18A01C
	},
}

// Fitq_Matrix describes one packed FITQ 2.0 matrix. `streams` is in canonical
// input-major tile order `[K/16, N/16, W]`.
Fitq_Matrix :: struct {
	code:          Fitq_Code,
	n:             int,
	k:             int,
	unit:          f32,
	rot_in:        int,
	rot_out:       int,
	a8_block_size: int, // 0 uses FITQ_A8_DEFAULT_BLOCK_SIZE
	streams:       []u32,
	s_row:         []f32,
	sign_in:       []u32,
	out_signs:     []u32,
}

// Fitq_A8_Block holds the per-block scale and integer activation sum used by
// the factored-centre epilogue.
Fitq_A8_Block :: struct {
	scale: f32,
	sum:   i32,
}

@(private)
fitq_power_of_two :: proc "contextless" (value: int) -> bool {
	return value > 0 && (value & (value - 1)) == 0
}

// fitq_tile_offset returns the u32 word offset of tile (k_tile, n_tile) in
// input-major order `[K/16, N/16, W]`.
fitq_tile_offset :: proc "contextless" (k_tile, n_tile, n_tiles, words_per_tile: int) -> int {
	return (k_tile * n_tiles + n_tile) * words_per_tile
}

// fitq_valid_matrix checks shape, buffer lengths, rotation divisors and A8
// block-size invariants.
fitq_valid_matrix :: proc "contextless" (mat: ^Fitq_Matrix) -> bool {
	if mat == nil || mat.n <= 0 || mat.k <= 0 {
		return false
	}
	if mat.n % FITQ_TILE_SIDE != 0 || mat.k % FITQ_TILE_SIDE != 0 {
		return false
	}
	spec := FITQ_SPECS[mat.code]
	n_tiles := mat.n / FITQ_TILE_SIDE
	k_tiles := mat.k / FITQ_TILE_SIDE
	if len(mat.streams) != k_tiles * n_tiles * spec.words_per_tile {
		return false
	}
	if len(mat.s_row) < mat.n {
		return false
	}
	if !fitq_power_of_two(mat.rot_in) || mat.k % mat.rot_in != 0 {
		return false
	}
	if mat.rot_in > 1 && len(mat.sign_in) < (mat.k + 31) / 32 {
		return false
	}
	if !fitq_power_of_two(mat.rot_out) || mat.n % mat.rot_out != 0 {
		return false
	}
	if mat.rot_out > 1 && len(mat.out_signs) < (mat.n + 31) / 32 {
		return false
	}
	if mat.a8_block_size != 0 && (!fitq_power_of_two(mat.a8_block_size) || mat.a8_block_size < 16) {
		return false
	}
	return true
}

// fitq_extract_window extracts one L-bit MSB-first circular window from a
// coarse word ring of `n_steps * ks_c` bits.
fitq_extract_window :: proc "contextless" (words: []u32, step, ks_c, l: int) -> u32 {
	nw := len(words)
	total_bits := nw * 32
	s0 := ((step + 1) * ks_c - l) % total_bits
	if s0 < 0 {
		s0 += total_bits
	}
	j := s0 >> 5
	off := uint(s0 & 31)
	res: u32
	if off == 0 {
		res = words[j]
	} else {
		w1 := words[(j + 1) % nw]
		res = (words[j] << off) | (w1 >> (32 - off))
	}
	if l < 32 {
		res &= (u32(1) << uint(l)) - 1
	}
	return res
}

// fitq_decode_coarse_word decodes one packed 4-lane coarse step.
fitq_decode_coarse_word :: proc "contextless" (family: Fitq_Family, state: u32, phase: int) -> u32 {
	ph := phase & 3
	a := state * FITQ_K0[ph]
	q2 := (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
	if family == .Q2 {
		return q2
	}
	b := state * FITQ_K1[ph]
	return q2 + (b & 0x0F0F0F0F)
}

// fitq_decode_q3_word computes 4 packed unsigned byte codes (0..45) for one
// Q3 trellis step.
fitq_decode_q3_word :: proc "contextless" (state: u32, phase: int) -> u32 {
	return fitq_decode_coarse_word(.Q3, state, phase)
}

// fitq_fine_word extracts the 4-lane planar fine code word for one step.
fitq_fine_word :: proc "contextless" (fine: []u32, step, f_bits: int) -> u32 {
	switch f_bits {
	case 0:
		return 0
	case 1:
		wf := fine[step >> 3]
		return (wf >> uint(step & 7)) & 0x01010101
	case 2:
		wf := fine[step >> 2]
		return (wf >> uint(2 * (step & 3))) & 0x03030303
	case 3:
		g := step >> 3
		s := step & 7
		u0 := fine[3 * g]
		u1 := fine[3 * g + 1]
		u2 := fine[3 * g + 2] if s >= 4 else 0
		switch s {
		case 0:
			return u0 & 0x07070707
		case 1:
			return (u0 >> 3) & 0x07070707
		case 2:
			return u1 & 0x07070707
		case 3:
			return (u1 >> 3) & 0x07070707
		case 4:
			return u2 & 0x07070707
		case 5:
			return (u2 >> 3) & 0x07070707
		case 6:
			return ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
		case:
			return ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
		}
	case 4:
		wf := fine[step >> 1]
		return (wf >> uint(4 * (step & 1))) & 0x0F0F0F0F
	}
	return 0
}

// fitq_decode_tile_fq2p5 decodes one 16x16 fq2p5 tile (20 u32 words) into 256
// unsigned codes in internal row-major order.
fitq_decode_tile_fq2p5 :: proc(words: []u32, dst: ^[FITQ_TILE_ELEMENTS]u8) {
	assert(len(words) >= FITQ_FQ2P5_WORDS)
	tile := words[:FITQ_FQ2P5_WORDS]
	for t in 0 ..< 64 {
		state := fitq_extract_window(tile, t, 10, 32)
		cw := fitq_decode_q3_word(state, t & 3)
		base := t * 4
		dst[base + 0] = u8(cw & 0xFF)
		dst[base + 1] = u8((cw >> 8) & 0xFF)
		dst[base + 2] = u8((cw >> 16) & 0xFF)
		dst[base + 3] = u8((cw >> 24) & 0xFF)
	}
}

// fitq_dequant_tile_fq2p5 decodes one 16x16 fq2p5 tile to FP32 with the exact
// chain `((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row[row])`.
fitq_dequant_tile_fq2p5 :: proc(
	words: []u32,
	s_row: []f32,
	unit: f32,
	row_base: int,
	dst: ^[FITQ_TILE_ELEMENTS]f32,
) {
	q: [FITQ_TILE_ELEMENTS]u8
	fitq_decode_tile_fq2p5(words, &q)
	centre := FITQ_SPECS[.FQ2P5].centre
	for r in 0 ..< FITQ_TILE_SIDE {
		sr := s_row[row_base + r]
		off := r * FITQ_TILE_SIDE
		for c in 0 ..< FITQ_TILE_SIDE {
			dst[off + c] = ((f32(q[off + c]) - centre) * unit) * sr
		}
	}
}

// fitq_decode_row_fq2p5 decodes one matrix row of K values from input-major
// `[K/16, N/16, 20]` streams into `dst_q`.
fitq_decode_row_fq2p5 :: proc(mat: ^Fitq_Matrix, row: int, dst_q: []u8) {
	assert(fitq_valid_matrix(mat) && mat.code == .FQ2P5)
	assert(row >= 0 && row < mat.n && len(dst_q) >= mat.k)
	n_tiles := mat.n / FITQ_TILE_SIDE
	k_tiles := mat.k / FITQ_TILE_SIDE
	n_tile := row / FITQ_TILE_SIDE
	r_local := row % FITQ_TILE_SIDE
	t_base := r_local * 4
	for k_tile in 0 ..< k_tiles {
		off := fitq_tile_offset(k_tile, n_tile, n_tiles, FITQ_FQ2P5_WORDS)
		tile := mat.streams[off : off + FITQ_FQ2P5_WORDS]
		col_base := k_tile * FITQ_TILE_SIDE
		for q_idx in 0 ..< 4 {
			state := fitq_extract_window(tile, t_base + q_idx, 10, 32)
			cw := fitq_decode_q3_word(state, q_idx)
			c := col_base + q_idx * 4
			dst_q[c + 0] = u8(cw & 0xFF)
			dst_q[c + 1] = u8((cw >> 8) & 0xFF)
			dst_q[c + 2] = u8((cw >> 16) & 0xFF)
			dst_q[c + 3] = u8((cw >> 24) & 0xFF)
		}
	}
}

// fitq_dot_fq2p5_tile_row_i32 computes the integer dot product for one row
// (16 elements = 4 Q3 steps) of one fq2p5 tile.
fitq_dot_fq2p5_tile_row_i32 :: proc(
	tile_words: []u32,
	r_local: int,
	a_q: []i8,
) -> i32 {
	assert(len(tile_words) >= FITQ_FQ2P5_WORDS && len(a_q) >= FITQ_TILE_SIDE)
	t_base := r_local * 4
	acc: i32
	for q_idx in 0 ..< 4 {
		state := fitq_extract_window(tile_words[:FITQ_FQ2P5_WORDS], t_base + q_idx, 10, 32)
		cw := fitq_decode_q3_word(state, q_idx)
		c := q_idx * 4
		acc += i32(cw & 0xFF) * i32(a_q[c + 0])
		acc += i32((cw >> 8) & 0xFF) * i32(a_q[c + 1])
		acc += i32((cw >> 16) & 0xFF) * i32(a_q[c + 2])
		acc += i32((cw >> 24) & 0xFF) * i32(a_q[c + 3])
	}
	return acc
}

// fitq_matvec_fq2p5_a8_ref computes `y = W_tilde * a` with pre-quantized A8
// activations, input-major fq2p5 tiles and the factored-centre epilogue.
fitq_matvec_fq2p5_a8_ref :: proc(
	mat: ^Fitq_Matrix,
	a_q: []i8,
	a_blocks: []Fitq_A8_Block,
	block_size: int,
	y: []f32,
) {
	assert(fitq_valid_matrix(mat) && mat.code == .FQ2P5)
	assert(len(a_q) >= mat.k && len(y) >= mat.n)
	assert(block_size >= FITQ_TILE_SIDE && block_size % FITQ_TILE_SIDE == 0)
	assert(mat.k % block_size == 0)

	n_tiles := mat.n / FITQ_TILE_SIDE
	tiles_per_block := block_size / FITQ_TILE_SIDE
	n_blocks := mat.k / block_size
	assert(len(a_blocks) >= n_blocks)

	weighted_sum_a: f32
	for b in 0 ..< n_blocks {
		weighted_sum_a += a_blocks[b].scale * f32(a_blocks[b].sum)
	}
	centre_term := FITQ_SPECS[.FQ2P5].centre * weighted_sum_a
	unit := mat.unit

	for r in 0 ..< mat.n {
		n_tile := r / FITQ_TILE_SIDE
		r_local := r % FITQ_TILE_SIDE
		weighted_dot: f32
		for b in 0 ..< n_blocks {
			acc: i32
			kt_base := b * tiles_per_block
			for lt in 0 ..< tiles_per_block {
				k_tile := kt_base + lt
				off := fitq_tile_offset(k_tile, n_tile, n_tiles, FITQ_FQ2P5_WORDS)
				col := k_tile * FITQ_TILE_SIDE
				acc += fitq_dot_fq2p5_tile_row_i32(
					mat.streams[off : off + FITQ_FQ2P5_WORDS],
					r_local,
					a_q[col : col + FITQ_TILE_SIDE],
				)
			}
			weighted_dot += a_blocks[b].scale * f32(acc)
		}
		y[r] = mat.s_row[r] * unit * (weighted_dot - centre_term)
	}
}

// fitq_matvec_a8_ref dispatches the A8 reference matvec by `mat.code`.
fitq_matvec_a8_ref :: proc(
	mat: ^Fitq_Matrix,
	a_q: []i8,
	a_blocks: []Fitq_A8_Block,
	block_size: int,
	y: []f32,
) {
	switch mat.code {
	case .FQ2P5:
		fitq_matvec_fq2p5_a8_ref(mat, a_q, a_blocks, block_size, y)
	case .FQ3:
		fitq_matvec_fq3_a8_ref(mat, a_q, a_blocks, block_size, y)
	}
}

// fitq_decode_step_fq3 decodes one step (4 values) of an fq3 tile.
fitq_decode_step_fq3 :: proc(words: []u32, step: int) -> u32 {
	assert(len(words) >= 24)
	spec := FITQ_SPECS[.FQ3]
	state := fitq_extract_window(words[:16], step, spec.ks_c, spec.l)
	raw := fitq_decode_coarse_word(spec.family, state, step & 3)
	fine := fitq_fine_word(words[16:24], step, spec.f_bits)
	return spec.sc * raw + spec.delta * fine
}

// fitq_decode_tile_fq3 decodes one 16x16 fq3 tile (24 u32 words) into 256
// unsigned codes in internal row-major order.
fitq_decode_tile_fq3 :: proc(words: []u32, dst: ^[FITQ_TILE_ELEMENTS]u8) {
	assert(len(words) >= 24)
	for t in 0 ..< 64 {
		cw := fitq_decode_step_fq3(words, t)
		base := t * 4
		dst[base + 0] = u8(cw & 0xFF)
		dst[base + 1] = u8((cw >> 8) & 0xFF)
		dst[base + 2] = u8((cw >> 16) & 0xFF)
		dst[base + 3] = u8((cw >> 24) & 0xFF)
	}
}

// fitq_dequant_tile_fq3 decodes one 16x16 fq3 tile to FP32 with the exact
// chain `((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row[row])`.
fitq_dequant_tile_fq3 :: proc(
	words: []u32,
	s_row: []f32,
	unit: f32,
	row_base: int,
	dst: ^[FITQ_TILE_ELEMENTS]f32,
) {
	q: [FITQ_TILE_ELEMENTS]u8
	fitq_decode_tile_fq3(words, &q)
	centre := FITQ_SPECS[.FQ3].centre
	for r in 0 ..< FITQ_TILE_SIDE {
		sr := s_row[row_base + r]
		off := r * FITQ_TILE_SIDE
		for c in 0 ..< FITQ_TILE_SIDE {
			dst[off + c] = ((f32(q[off + c]) - centre) * unit) * sr
		}
	}
}

// fitq_decode_row_fq3 decodes one matrix row of K values from input-major
// `[K/16, N/16, 24]` streams into `dst_q`.
fitq_decode_row_fq3 :: proc(mat: ^Fitq_Matrix, row: int, dst_q: []u8) {
	assert(fitq_valid_matrix(mat) && mat.code == .FQ3)
	assert(row >= 0 && row < mat.n && len(dst_q) >= mat.k)
	n_tiles := mat.n / FITQ_TILE_SIDE
	k_tiles := mat.k / FITQ_TILE_SIDE
	n_tile := row / FITQ_TILE_SIDE
	r_local := row % FITQ_TILE_SIDE
	for k_tile in 0 ..< k_tiles {
		off := fitq_tile_offset(k_tile, n_tile, n_tiles, 24)
		tile := mat.streams[off : off + 24]
		col_base := k_tile * FITQ_TILE_SIDE
		for q_idx in 0 ..< 4 {
			t := r_local * 4 + q_idx
			cw := fitq_decode_step_fq3(tile, t)
			c := col_base + q_idx * 4
			dst_q[c + 0] = u8(cw & 0xFF)
			dst_q[c + 1] = u8((cw >> 8) & 0xFF)
			dst_q[c + 2] = u8((cw >> 16) & 0xFF)
			dst_q[c + 3] = u8((cw >> 24) & 0xFF)
		}
	}
}

// fitq_sign_bit_to_f32 reads one LSB-first packed sign bit (`bit 1 = -1.0`).
fitq_sign_bit_to_f32 :: proc "contextless" (bits: []u32, index: int) -> f32 {
	word := bits[index >> 5]
	if ((word >> uint(index & 31)) & 1) != 0 {
		return -1.0
	}
	return 1.0
}

// fitq_a8_effective_block_size returns `min(requested, largest_pow2_divisor(k))`.
// A zero `requested` value selects FITQ_A8_DEFAULT_BLOCK_SIZE.
fitq_a8_effective_block_size :: proc "contextless" (k, requested: int) -> int {
	req := requested
	if req <= 0 {
		req = FITQ_A8_DEFAULT_BLOCK_SIZE
	}
	if k <= 0 {
		return req
	}
	largest_pow2 := k & -k
	return min(req, largest_pow2)
}

@(private)
rint_even_f32 :: proc "contextless" (x: f32) -> i32 {
	if x >= 127.0 {
		return 127
	}
	if x <= -127.0 {
		return -127
	}
	t := math.trunc_f32(x)
	frac := x - t
	if frac > 0.5 {
		t += 1.0
	} else if frac < -0.5 {
		t -= 1.0
	} else if frac == 0.5 || frac == -0.5 {
		ti := i32(t)
		if (ti & 1) != 0 {
			t += frac > 0 ? 1.0 : -1.0
		}
	}
	return clamp(i32(t), -127, 127)
}

// fitq_quantize_a8 applies FITQ 2.0 block-A8 quantization with FP32
// ties-to-even rounding and a 1e-8 amax floor.
fitq_quantize_a8 :: proc(
	src: []f32,
	dst_q: []i8,
	dst_blocks: []Fitq_A8_Block,
	block_size: int,
) {
	assert(block_size > 0 && len(src) % block_size == 0)
	n_blocks := len(src) / block_size
	assert(len(dst_q) >= len(src) && len(dst_blocks) >= n_blocks)
	for b in 0 ..< n_blocks {
		base := b * block_size
		amax := FITQ_A8_FLOOR
		for i in 0 ..< block_size {
			v := math.abs(src[base + i])
			if v > amax {
				amax = v
			}
		}
		s_inv := f32(127.0) / amax
		scale := amax / f32(127.0)
		sum_a: i32
		for i in 0 ..< block_size {
			q := rint_even_f32(src[base + i] * s_inv)
			dst_q[base + i] = i8(q)
			sum_a += q
		}
		dst_blocks[b] = {scale = scale, sum = sum_a}
	}
}

// fitq_dot_factored_centre_i8 computes one row of the factored-centre epilogue
// for unsigned codes that fit in signed i8 (`q <= 127`). Codes above 127 must
// use `q ^ 0x80` and `centre - 128.0` instead.
fitq_dot_factored_centre_i8 :: proc(
	q_row: []u8,
	a_q: []i8,
	a_blocks: []Fitq_A8_Block,
	block_size: int,
	s_row: f32,
	unit: f32,
	centre: f32,
) -> f32 {
	assert(block_size > 0 && len(q_row) == len(a_q) && len(a_q) % block_size == 0)
	n_blocks := len(a_q) / block_size
	assert(len(a_blocks) >= n_blocks)
	weighted_dot: f32
	weighted_sum_a: f32
	for b in 0 ..< n_blocks {
		base := b * block_size
		acc: i32
		for i in 0 ..< block_size {
			acc += i32(q_row[base + i]) * i32(a_q[base + i])
		}
		blk := a_blocks[b]
		weighted_dot += blk.scale * f32(acc)
		weighted_sum_a += blk.scale * f32(blk.sum)
	}
	return s_row * unit * (weighted_dot - centre * weighted_sum_a)
}

// fitq_dot_fq3_tile_row_i32 computes the integer dot product for one row
// (16 elements = 4 steps) of one fq3 tile. Each row's four coarse windows use
// two adjacent coarse words; its four fine bits use one planar fine word.
fitq_dot_fq3_tile_row_i32 :: proc(
	tile_words: []u32,
	r_local: int,
	a_q: []i8,
) -> i32 {
	assert(len(tile_words) >= 24 && len(a_q) >= FITQ_TILE_SIDE)
	prev := tile_words[(r_local + 15) & 15]
	cur := tile_words[r_local]
	fine_word := tile_words[16 + (r_local >> 1)]
	fine_shift := uint((r_local & 1) * 4)
	states := [4]u32{
		(prev << 8) | (cur >> 24),
		(prev << 16) | (cur >> 16),
		(prev << 24) | (cur >> 8),
		cur,
	}
	acc: i32
	for q_idx in 0 ..< 4 {
		raw := fitq_decode_coarse_word(.Q2, states[q_idx], q_idx)
		fine := (fine_word >> (fine_shift + uint(q_idx))) & 0x01010101
		cw := raw + 8 * fine
		c := q_idx * 4
		acc += i32(cw & 0xFF) * i32(a_q[c + 0])
		acc += i32((cw >> 8) & 0xFF) * i32(a_q[c + 1])
		acc += i32((cw >> 16) & 0xFF) * i32(a_q[c + 2])
		acc += i32((cw >> 24) & 0xFF) * i32(a_q[c + 3])
	}
	return acc
}

// fitq_matvec_fq3_a8_ref computes `y = W_tilde * a` with pre-quantized A8
// activations, input-major fq3 tiles and the factored-centre epilogue.
fitq_matvec_fq3_a8_ref :: proc(
	mat: ^Fitq_Matrix,
	a_q: []i8,
	a_blocks: []Fitq_A8_Block,
	block_size: int,
	y: []f32,
) {
	assert(fitq_valid_matrix(mat) && mat.code == .FQ3)
	assert(len(a_q) >= mat.k && len(y) >= mat.n)
	assert(block_size >= FITQ_TILE_SIDE && block_size % FITQ_TILE_SIDE == 0)
	assert(mat.k % block_size == 0)

	n_tiles := mat.n / FITQ_TILE_SIDE
	tiles_per_block := block_size / FITQ_TILE_SIDE
	n_blocks := mat.k / block_size
	assert(len(a_blocks) >= n_blocks)

	weighted_sum_a: f32
	for b in 0 ..< n_blocks {
		weighted_sum_a += a_blocks[b].scale * f32(a_blocks[b].sum)
	}
	centre_term := FITQ_SPECS[.FQ3].centre * weighted_sum_a
	unit := mat.unit

	for r in 0 ..< mat.n {
		n_tile := r / FITQ_TILE_SIDE
		r_local := r % FITQ_TILE_SIDE
		weighted_dot: f32
		for b in 0 ..< n_blocks {
			acc: i32
			kt_base := b * tiles_per_block
			for lt in 0 ..< tiles_per_block {
				k_tile := kt_base + lt
				off := fitq_tile_offset(k_tile, n_tile, n_tiles, 24)
				col := k_tile * FITQ_TILE_SIDE
				acc += fitq_dot_fq3_tile_row_i32(
					mat.streams[off : off + 24],
					r_local,
					a_q[col : col + FITQ_TILE_SIDE],
				)
			}
			weighted_dot += a_blocks[b].scale * f32(acc)
		}
		y[r] = mat.s_row[r] * unit * (weighted_dot - centre_term)
	}
}
