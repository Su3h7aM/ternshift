package quant

import "core:math"
import "core:testing"

@(private)
make_test_fq2p5_streams :: proc(n, k: int, allocator := context.allocator) -> []u32 {
	n_tiles := n / FITQ_TILE_SIDE
	k_tiles := k / FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * 20, allocator)
	for kt in 0 ..< k_tiles {
		for nt in 0 ..< n_tiles {
			base := fitq_tile_offset(kt, nt, n_tiles, 20)
			seed := u32(kt * 0x9E3779B1 + nt * 0x85EBCA6B + 0x12345678)
			for w in 0 ..< 20 {
				seed = seed * 1664525 + 1013904223
				streams[base + w] = seed ~ (u32(w) * 0x45D9F3B)
			}
		}
	}
	return streams
}

@(test)
test_fq2p5_decode_and_input_major_layout :: proc(t: ^testing.T) {
	n :: 32
	k :: 64
	streams := make_test_fq2p5_streams(n, k)
	defer delete(streams)
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32(r) * 0.01
	}

	unit := FITQ_SPECS[.FQ2P5].default_unit
	testing.expect_value(t, transmute(u32)unit, u32(0x3E05617A))
	mat := Fitq_Matrix {
		code          = .FQ2P5,
		n             = n,
		k             = k,
		unit          = unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = 128,
		streams       = streams,
		s_row         = s_row,
	}
	testing.expect(t, fitq_valid_matrix(&mat), "matrix metadata must be valid")

	// Verify circular wrap on step 0 (s0 = 618 -> words 19 and 0, off = 10).
	t0 := streams[:20]
	want_s0 := (t0[19] << 10) | (t0[0] >> 22)
	got_s0 := fitq_extract_window(t0, 0, 10, 32)
	testing.expect_value(t, got_s0, want_s0)

	// Verify all decoded codes are in 0..45 and input-major tile addressing matches row decode.
	n_tiles := n / FITQ_TILE_SIDE
	k_tiles := k / FITQ_TILE_SIDE
	q_tile: [FITQ_TILE_ELEMENTS]u8
	w_tile: [FITQ_TILE_ELEMENTS]f32
	q_row := make([]u8, k)
	defer delete(q_row)

	for nt in 0 ..< n_tiles {
		for kt in 0 ..< k_tiles {
			off := fitq_tile_offset(kt, nt, n_tiles, 20)
			fitq_decode_tile_fq2p5(streams[off : off + 20], &q_tile)
			fitq_dequant_tile_fq2p5(streams[off : off + 20], s_row, unit, nt * FITQ_TILE_SIDE, &w_tile)
			for v, i in q_tile {
				testing.expectf(t, v <= 45, "decoded q=%d exceeds fq2p5 max 45", v)
				r_local := i / FITQ_TILE_SIDE
				want_w := ((f32(v) - 22.5) * unit) * s_row[nt * FITQ_TILE_SIDE + r_local]
				testing.expect_value(t, w_tile[i], want_w)
			}
		}
	}

	for r in 0 ..< n {
		fitq_decode_row_fq2p5(&mat, r, q_row)
		nt := r / FITQ_TILE_SIDE
		r_local := r % FITQ_TILE_SIDE
		for kt in 0 ..< k_tiles {
			off := fitq_tile_offset(kt, nt, n_tiles, 20)
			fitq_decode_tile_fq2p5(streams[off : off + 20], &q_tile)
			for c in 0 ..< FITQ_TILE_SIDE {
				testing.expect_value(t, q_row[kt * FITQ_TILE_SIDE + c], q_tile[r_local * FITQ_TILE_SIDE + c])
			}
		}
	}
}

@(test)
test_fitq_extract_window_l24 :: proc(t: ^testing.T) {
	words: [12]u32
	seed := u32(0x13579BDF)
	for &w in words {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	for step in 0 ..< 64 {
		got := fitq_extract_window(words[:], step, 6, 24)
		s0 := ((step + 1) * 6 + 384 - 24) % 384
		want: u32
		for bit in 0 ..< 24 {
			pos := (s0 + bit) % 384
			want = (want << 1) | ((words[pos >> 5] >> uint(31 - (pos & 31))) & 1)
		}
		testing.expect_value(t, got, want)
	}
}

@(test)
test_fq2p5_a8_and_factored_centre_dot :: proc(t: ^testing.T) {
	// Verify ties-to-even rounding and 1e-8 floor in block A8 quantization.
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

	// Verify factored-centre matvec matches naive dequant dot with A8 activations.
	n :: 48
	k :: 256
	streams := make_test_fq2p5_streams(n, k)
	defer delete(streams)
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.08 + f32((r * 7) % 13) * 0.015
	}
	unit := f32(0.11) // non-default stored unit proves decoder does not hardcode default
	mat := Fitq_Matrix {
		code          = .FQ2P5,
		n             = n,
		k             = k,
		unit          = unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = 128,
		streams       = streams,
		s_row         = s_row,
	}

	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.17) * 2.5
	}
	block_size := fitq_a8_effective_block_size(k, mat.a8_block_size)
	n_blocks := k / block_size
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	fitq_quantize_a8(x, a_q, a_blocks, block_size)

	y_got := make([]f32, n)
	defer delete(y_got)
	fitq_matvec_fq2p5_a8_ref(&mat, a_q, a_blocks, block_size, y_got)

	q_row := make([]u8, k)
	defer delete(q_row)
	for r in 0 ..< n {
		fitq_decode_row_fq2p5(&mat, r, q_row)
		want_factored := fitq_dot_factored_centre_i8(q_row, a_q, a_blocks, block_size, s_row[r], unit, 22.5)
		want_direct: f32
		for c in 0 ..< k {
			blk := c / block_size
			w_val := ((f32(q_row[c]) - 22.5) * unit) * s_row[r]
			a_val := a_blocks[blk].scale * f32(a_q[c])
			want_direct += w_val * a_val
		}
		tol := f32(1e-4) * (1.0 + math.abs(want_direct))
		testing.expectf(t, math.abs(y_got[r] - want_factored) <= tol, "row %d factored mismatch: got %f want %f", r, y_got[r], want_factored)
		testing.expectf(t, math.abs(y_got[r] - want_direct) <= tol, "row %d direct mismatch: got %f want %f", r, y_got[r], want_direct)
	}
}
