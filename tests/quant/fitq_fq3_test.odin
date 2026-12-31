package quant

import "core:math"
import "core:testing"

@(private)
make_test_fq3_streams :: proc(n, k: int, allocator := context.allocator) -> []u32 {
	n_tiles := n / FITQ_TILE_SIDE
	k_tiles := k / FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * 24, allocator)
	for kt in 0 ..< k_tiles {
		for nt in 0 ..< n_tiles {
			base := fitq_tile_offset(kt, nt, n_tiles, 24)
			seed := u32(kt * 0x9E3779B1 + nt * 0x85EBCA6B + 0x12345678)
			for w in 0 ..< 24 {
				seed = seed * 1664525 + 1013904223
				streams[base + w] = seed ~ (u32(w) * 0x45D9F3B)
			}
		}
	}
	return streams
}

@(private)
ref_fq3_tile :: proc(words: []u32, dst: ^[FITQ_TILE_ELEMENTS]u8) {
	k0 := FITQ_K0
	for t in 0 ..< 64 {
		s0 := ((t + 1) * 8 - 32) % 512
		if s0 < 0 {
			s0 += 512
		}
		j := s0 >> 5
		off := uint(s0 & 31)
		state: u32
		if off == 0 {
			state = words[j]
		} else {
			state = (words[j] << off) | (words[(j + 1) % 16] >> (32 - off))
		}
		a := state * k0[t & 3]
		cw := a - 15 * ((a >> 4) & 0x0F0F0F0F)
		wf := words[16 + (t >> 3)]
		fine := (wf >> uint(t & 7)) & 0x01010101
		qw := cw + 8 * fine
		for v in 0 ..< 4 {
			dst[t * 4 + v] = u8((qw >> uint(8 * v)) & 0xFF)
		}
	}
}

@(test)
test_fq3_decode_planar_fine_and_input_major_layout :: proc(t: ^testing.T) {
	spec := FITQ_SPECS[.FQ3]
	testing.expect_value(t, spec.words_per_tile, 24)
	testing.expect_value(t, spec.centre, f32(19.0))
	testing.expect_value(t, transmute(u32)spec.default_unit, u32(0x3E18A01C))

	// Zero coarse words isolate the f_bits=1 planar fine stream. Byte lane e
	// holds steps 0..7 in bits 0..7 of word 16.
	tile: [24]u32
	tile[16] = 0x55F00FAA
	q_ref: [FITQ_TILE_ELEMENTS]u8
	q_got: [FITQ_TILE_ELEMENTS]u8
	ref_fq3_tile(tile[:], &q_ref)
	fitq_decode_tile_fq3(tile[:], &q_got)
	testing.expect_value(t, q_got, q_ref)
	expect_row0 := [16]u8{0, 8, 0, 8, 8, 8, 0, 0, 0, 8, 0, 8, 8, 8, 0, 0}
	expect_row1 := [16]u8{0, 0, 8, 8, 8, 0, 8, 0, 0, 0, 8, 8, 8, 0, 8, 0}
	for v in 0 ..< 16 {
		testing.expect_value(t, q_got[v], expect_row0[v])
		testing.expect_value(t, q_got[16 + v], expect_row1[v])
	}
	for i in 32 ..< FITQ_TILE_ELEMENTS {
		testing.expect_value(t, q_got[i], u8(0))
	}
	testing.expect_value(t, fitq_fine_word(tile[16:24], 0, 1), u32(0x01000100))
	testing.expect_value(t, fitq_fine_word(tile[16:24], 1, 1), u32(0x00000101))
	testing.expect_value(t, fitq_fine_word(tile[16:24], 4, 1), u32(0x01010000))

	// Place the same tile at input-major (k_tile=2, n_tile=1) and prove that
	// only rows 16..31 and columns 32..47 observe it.
	n :: 32
	k :: 64
	n_tiles := n / FITQ_TILE_SIDE
	streams := make([]u32, (k / FITQ_TILE_SIDE) * n_tiles * 24)
	defer delete(streams)
	off_placed := fitq_tile_offset(2, 1, n_tiles, 24)
	copy(streams[off_placed:off_placed + 24], tile[:])
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32(r) * 0.01
	}
	mat := Fitq_Matrix {
		code          = .FQ3,
		n             = n,
		k             = k,
		unit          = 0.11,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = 128,
		streams       = streams,
		s_row         = s_row,
	}
	testing.expect(t, fitq_valid_matrix(&mat), "matrix metadata must be valid")
	q_row := make([]u8, k)
	defer delete(q_row)
	for r in 0 ..< n {
		fitq_decode_row_fq3(&mat, r, q_row)
		for c in 0 ..< k {
			want: u8
			if r >= 16 && r < 32 && c >= 32 && c < 48 {
				want = q_got[(r - 16) * 16 + (c - 32)]
			}
			testing.expectf(t, q_row[c] == want, "row %d col %d: got %d want %d", r, c, q_row[c], want)
		}
	}

	// Random full tiles: tile decode, row decode, input-major addressing and
	// exact dequant chain must agree.
	random_streams := make_test_fq3_streams(n, k)
	defer delete(random_streams)
	mat.streams = random_streams
	mat.unit = 0.14904826879501343
	w_tile: [FITQ_TILE_ELEMENTS]f32
	q_tile: [FITQ_TILE_ELEMENTS]u8
	for nt in 0 ..< 2 {
		for kt in 0 ..< 4 {
			off := fitq_tile_offset(kt, nt, n_tiles, 24)
			ref_fq3_tile(random_streams[off:off + 24], &q_ref)
			fitq_decode_tile_fq3(random_streams[off:off + 24], &q_tile)
			testing.expect_value(t, q_tile, q_ref)
			fitq_dequant_tile_fq3(random_streams[off:off + 24], s_row, mat.unit, nt * 16, &w_tile)
			for v, i in q_tile {
				testing.expectf(t, v <= spec.q_max, "decoded q=%d exceeds %d", v, spec.q_max)
				r := i / 16
				want_w := ((f32(v) - spec.centre) * mat.unit) * s_row[nt * 16 + r]
				testing.expect_value(t, w_tile[i], want_w)
			}
		}
	}
	for r in 0 ..< n {
		fitq_decode_row_fq3(&mat, r, q_row)
		nt := r / 16
		rl := r % 16
		for kt in 0 ..< 4 {
			off := fitq_tile_offset(kt, nt, n_tiles, 24)
			fitq_decode_tile_fq3(random_streams[off:off + 24], &q_tile)
			for c in 0 ..< 16 {
				testing.expect_value(t, q_row[kt * 16 + c], q_tile[rl * 16 + c])
			}
		}
	}

	// Proves the two-word window reduction in the dot path matches the generic
	// per-step decode for every row offset.
	a_q: [16]i8
	for &value, i in a_q {
		value = i8((i * 5) % 31 - 15)
	}
	for rl in 0 ..< 16 {
		fitq_decode_tile_fq3(tile[:], &q_got)
		want: i32
		for c in 0 ..< 16 {
			want += i32(q_got[rl * 16 + c]) * i32(a_q[c])
		}
		got := fitq_dot_fq3_tile_row_i32(tile[:], rl, a_q[:])
		testing.expect_value(t, got, want)
	}
}

@(test)
test_fq3_a8_and_factored_centre_dot :: proc(t: ^testing.T) {
	// Ties-to-even rounding and the 1e-8 floor in block A8 quantization.
	zero_src: [16]f32
	zero_q: [16]i8
	zero_blk: [1]Fitq_A8_Block
	fitq_quantize_a8(zero_src[:], zero_q[:], zero_blk[:], 16)
	testing.expect_value(t, zero_blk[0].scale, f32(1e-8) / 127.0)
	testing.expect_value(t, zero_blk[0].sum, i32(0))

	tie_src: [16]f32
	tie_src[0] = 127.0
	tie_src[1] = 2.5
	tie_src[2] = 3.5
	tie_src[3] = -2.5
	tie_src[4] = -3.5
	tie_q: [16]i8
	tie_blk: [1]Fitq_A8_Block
	fitq_quantize_a8(tie_src[:], tie_q[:], tie_blk[:], 16)
	testing.expect_value(t, tie_q[1], i8(2))
	testing.expect_value(t, tie_q[2], i8(4))
	testing.expect_value(t, tie_q[3], i8(-2))
	testing.expect_value(t, tie_q[4], i8(-4))

	n :: 48
	k :: 256
	block_size :: 128
	streams := make_test_fq3_streams(n, k)
	defer delete(streams)
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.08 + f32((r * 7) % 13) * 0.015
	}
	unit := f32(0.11)
	mat := Fitq_Matrix {
		code          = .FQ3,
		n             = n,
		k             = k,
		unit          = unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = streams,
		s_row         = s_row,
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.17) * 2.5
	}
	n_blocks := k / block_size
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	fitq_quantize_a8(x, a_q, a_blocks, block_size)

	y_got := make([]f32, n)
	defer delete(y_got)
	fitq_matvec_fq3_a8_ref(&mat, a_q, a_blocks, block_size, y_got)

	q_row := make([]u8, k)
	defer delete(q_row)
	for r in 0 ..< n {
		fitq_decode_row_fq3(&mat, r, q_row)
		want_factored := fitq_dot_factored_centre_i8(q_row, a_q, a_blocks, block_size, s_row[r], unit, 19.0)
		want_direct: f32
		wrong_dropped: f32
		for b in 0 ..< n_blocks {
			acc: i32
			for i in 0 ..< block_size {
				c := b * block_size + i
				acc += i32(q_row[c]) * i32(a_q[c])
				w_val := ((f32(q_row[c]) - 19.0) * unit) * s_row[r]
				a_val := a_blocks[b].scale * f32(a_q[c])
				want_direct += w_val * a_val
			}
			wrong_dropped += a_blocks[b].scale * f32(acc)
		}
		wrong_dropped = s_row[r] * unit * wrong_dropped
		tol := f32(1e-4) * (1.0 + math.abs(want_direct))
		testing.expectf(t, math.abs(y_got[r] - want_factored) <= tol, "row %d factored mismatch: got %f want %f", r, y_got[r], want_factored)
		testing.expectf(t, math.abs(y_got[r] - want_direct) <= tol, "row %d direct mismatch: got %f want %f", r, y_got[r], want_direct)
		testing.expectf(t, math.abs(wrong_dropped - y_got[r]) > tol, "row %d dropped-centre epilogue must differ", r)
	}
}
