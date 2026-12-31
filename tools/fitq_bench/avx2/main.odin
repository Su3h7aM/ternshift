// CPU FITQ 2.0 AVX2 benchmark for one Qwen4 expert: gate_up 1024x2048 and
// down 2048x512, including input preparation and output rotation. Run with:
//   odin run tools/fitq_bench/avx2 -o:speed -microarch:native
package main

import "core:fmt"
import "core:math"
import "core:mem"
import "core:time"
import cpu "../../../src/cpu"
import quant "../../../src/quant"
import tensor "../../../src/tensor"

CODES :: [?]quant.Fitq_Code{.FQ2, .FQ2P5, .FQ3, .FQ3P5}
N_UP :: 1024
K_UP :: 2048
N_DOWN :: 2048
K_DOWN :: 512
ROT_IN :: 128
ROT_OUT :: 32
BLOCK :: 128
ROUNDS :: 5
ITERS :: 20

Expert :: struct {
	up, down:        quant.Fitq_Matrix,
	x:               []f32,
	y_up:            []f32,
	y_down:          []f32,
	x_rot:           []f32,
	a_q:             [2][]i8,
	a_blocks:        [2][]quant.Fitq_A8_Block,
	y_rot:           []f32,
	sign_scratch:    []f32,
	up_in_signs:     []u32,
	up_out_signs:    []u32,
	down_in_signs:   []u32,
	down_out_signs:  []u32,
	up_scratch:      cpu.Scratch,
	down_scratch:    cpu.Scratch,
	q3_up_w:         cpu.Mat_Weight,
	q3_down_w:       cpu.Mat_Weight,
	q3_up_data:      []u8,
	q3_down_data:    []u8,
}

fill_u32 :: proc(buf: []u32, seed: ^u32) {
	for &w in buf {
		seed^ = seed^ * 1664525 + 1013904223
		w = seed^
	}
}

make_matrix :: proc(n, k: int, code: quant.Fitq_Code, seed: ^u32, signs_in, signs_out: []u32) -> quant.Fitq_Matrix {
	spec := quant.FITQ_SPECS[code]
	streams := make([]u32, (n / 16) * (k / 16) * spec.words_per_tile)
	fill_u32(streams, seed)
	s_row := make([]f32, n)
	for &s in s_row {
		s = 0.02 + f32(seed^ & 31) * 0.003
		seed^ = seed^ * 1664525 + 1013904223
	}
	return {
		code          = code,
		n             = n,
		k             = k,
		unit          = spec.default_unit,
		rot_in        = ROT_IN,
		rot_out       = ROT_OUT,
		a8_block_size = BLOCK,
		streams       = streams,
		s_row         = s_row,
		sign_in       = signs_in,
		out_signs     = signs_out,
	}
}

make_q3 :: proc(n, k: int, seed: ^u32) -> ([]u8, cpu.Scratch) {
	blocks := (n * k) / quant.QK_K
	data := make([]u8, blocks * size_of(quant.Block_Q3_K))
	bs := mem.slice_data_cast([]quant.Block_Q3_K, data)
	raw := seed^
	for &b in bs {
		for &v in b.hmask {
			raw = raw * 1664525 + 1013904223
			v = u8(raw >> 24)
		}
		for &v in b.qs {
			raw = raw * 1664525 + 1013904223
			v = u8(raw >> 24)
		}
		for &v in b.scales {
			raw = raw * 1664525 + 1013904223
			v = u8(raw >> 24)
		}
		b.d = quant.f32_to_f16(0.05)
	}
	seed^ = raw
	scratch: cpu.Scratch
	_ = cpu.scratch_init(&scratch, 2048, 1)
	return data, scratch
}

Stage_Ctx :: struct {
	mat:      ^quant.Fitq_Matrix,
	a_q:      []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y:        []f32,
}

run_stage_avx2 :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32,
	pool: ^tensor.Thread_Pool,
) {
	_ = cpu.fitq_avx2_prepare(x, 1, mat.k, BLOCK, mat.rot_in, mat.sign_in, x_rot, a_q, a_blocks)
	ctx := Stage_Ctx{mat = mat, a_q = a_q, a_blocks = a_blocks, y = y}
	fn := proc(start, end, idx: int, data: rawptr) {
		c := cast(^Stage_Ctx)data
		cpu.fitq_avx2_gemv_tiles(c.mat, c.a_q, c.a_blocks, 1, BLOCK, start * 16, end * 16, c.y)
	}
	n_tiles := mat.n / 16
	if pool == nil {
		fn(0, n_tiles, 0, &ctx)
	} else {
		tensor.parallel_for(pool, n_tiles, transmute(rawptr)&ctx, fn)
	}
	_ = cpu.fitq_avx2_finish(y, 1, mat.n, mat.rot_out, mat.out_signs)
}

run_expert_avx2 :: proc(e: ^Expert, pool: ^tensor.Thread_Pool) {
	run_stage_avx2(&e.up, e.x, e.y_up, e.x_rot,
		e.a_q[0], e.a_blocks[0], e.y_rot, pool)
	run_stage_avx2(&e.down, e.y_up, e.y_down, e.x_rot,
		e.a_q[0], e.a_blocks[0], e.y_rot, pool)
}

run_stage_scalar :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32,
	sign_scratch: []f32,
) {
	cpu.fitq_rotate_in(x_rot, x, mat.k, mat.rot_in, mat.sign_in, sign_scratch)
	quant.fitq_quantize_a8(x_rot[:mat.k], a_q[:mat.k], a_blocks[:mat.k / BLOCK], BLOCK)
	quant.fitq_matvec_generic_a8_ref(mat, a_q[:mat.k], a_blocks[:mat.k / BLOCK], BLOCK, y_rot)
	cpu.fitq_unrotate_out(y, y_rot, mat.n, mat.rot_out, mat.out_signs, sign_scratch)
}

run_expert_scalar :: proc(e: ^Expert) {
	run_stage_scalar(&e.up, e.x, e.y_up, e.x_rot, e.a_q[0], e.a_blocks[0], e.y_rot, e.sign_scratch)
	run_stage_scalar(&e.down, e.y_up, e.y_down, e.x_rot, e.a_q[0], e.a_blocks[0], e.y_rot, e.sign_scratch)
}

run_expert_q3 :: proc(e: ^Expert, pool: ^tensor.Thread_Pool) {
	_ = cpu.mat_mul(e.y_up[:N_UP], e.q3_up_w, e.x, 1, &e.up_scratch, pool)
	_ = cpu.mat_mul(e.y_down[:N_DOWN], e.q3_down_w, e.y_up[:N_UP], 1, &e.down_scratch, pool)
}

// One expert input rotation for down: mat_mul's Q3_K path also quantizes, so no
// extra preparation is added for Q3_K.
main :: proc() {
	if !cpu.fitq_avx2_available() {
		fmt.println("AVX2 unavailable")
		return
	}
	seed := u32(0x9E3779B9)
	up_in := make([]u32, K_UP / 32); defer delete(up_in); fill_u32(up_in, &seed)
	up_out := make([]u32, N_UP / 32); defer delete(up_out); fill_u32(up_out, &seed)
	down_in := make([]u32, K_UP / 32); defer delete(down_in); fill_u32(down_in, &seed)
	down_out := make([]u32, N_DOWN / 32); defer delete(down_out); fill_u32(down_out, &seed)

	x := make([]f32, K_UP); defer delete(x)
	for &v, i in x { v = math.sin(f32(i) * 0.13) * 1.7 }
	y_up := make([]f32, N_UP); defer delete(y_up)
	y_down := make([]f32, N_DOWN); defer delete(y_down)
	x_rot := make([]f32, K_UP); defer delete(x_rot)
	a_q0 := make([]i8, K_UP); defer delete(a_q0)
	a_q1 := make([]i8, N_UP); defer delete(a_q1)
	ab0 := make([]quant.Fitq_A8_Block, K_UP / BLOCK); defer delete(ab0)
	ab1 := make([]quant.Fitq_A8_Block, N_UP / BLOCK); defer delete(ab1)
	y_rot := make([]f32, N_DOWN); defer delete(y_rot)
	sign_scratch := make([]f32, N_DOWN); defer delete(sign_scratch)

	q3_up_data, up_scratch := make_q3(N_UP, K_UP, &seed)
	defer { delete(q3_up_data); cpu.scratch_destroy(&up_scratch) }
	q3_down_data, down_scratch := make_q3(N_DOWN, K_DOWN, &seed)
	defer { delete(q3_down_data); cpu.scratch_destroy(&down_scratch) }

	pool8: tensor.Thread_Pool
	_ = tensor.thread_pool_init(&pool8, 8)
	defer tensor.thread_pool_destroy(&pool8)

	up_w := cpu.Mat_Weight {
		data  = q3_up_data,
		dtype = .Q3_K,
		rows  = N_UP,
		cols  = K_UP,
	}
	down_w := cpu.Mat_Weight {
		data  = q3_down_data,
		dtype = .Q3_K,
		rows  = N_DOWN,
		cols  = K_DOWN,
	}

	min_us := [len(CODES)][3]f64{}
	min_q3 := [2]f64{}
	for &m in min_us { for &v in m { v = 1e30 } }
	for &v in min_q3 { v = 1e30 }

	for round in 0 ..< ROUNDS {
		for code, ci in CODES {
			up := make_matrix(N_UP, K_UP, code, &seed, up_in, up_out); defer delete(up.streams); defer delete(up.s_row)
			down := make_matrix(N_DOWN, K_DOWN, code, &seed, down_in, down_out); defer delete(down.streams); defer delete(down.s_row)
			e := Expert {
				up = up, down = down, x = x, y_up = y_up, y_down = y_down,
				x_rot = x_rot, a_q = {a_q0, a_q1}, a_blocks = {ab0, ab1},
				y_rot = y_rot, sign_scratch = sign_scratch,
				up_in_signs = up_in, up_out_signs = up_out,
				down_in_signs = down_in, down_out_signs = down_out,
				q3_up_w = up_w, q3_down_w = down_w,
				up_scratch = up_scratch, down_scratch = down_scratch,
			}
			// warmup
			run_expert_avx2(&e, nil)
			run_expert_avx2(&e, &pool8)
			run_expert_scalar(&e)
			run_expert_q3(&e, nil)
			run_expert_q3(&e, &pool8)

			// single thread AVX2
			t0 := time.now()
			for _ in 0 ..< ITERS { run_expert_avx2(&e, nil) }
			us := f64(time.duration_nanoseconds(time.since(t0))) / f64(ITERS) / 1000.0
			if us < min_us[ci][0] { min_us[ci][0] = us }
			// 8 threads AVX2
			t0 = time.now()
			for _ in 0 ..< ITERS { run_expert_avx2(&e, &pool8) }
			us = f64(time.duration_nanoseconds(time.since(t0))) / f64(ITERS) / 1000.0
			if us < min_us[ci][1] { min_us[ci][1] = us }
			// scalar single thread
			t0 = time.now()
			for _ in 0 ..< max(1, ITERS / 4) { run_expert_scalar(&e) }
			us = f64(time.duration_nanoseconds(time.since(t0))) / f64(max(1, ITERS / 4)) / 1000.0
			if us < min_us[ci][2] { min_us[ci][2] = us }
			// Q3_K 1T
			t0 = time.now()
			for _ in 0 ..< ITERS { run_expert_q3(&e, nil) }
			us = f64(time.duration_nanoseconds(time.since(t0))) / f64(ITERS) / 1000.0
			if us < min_q3[0] { min_q3[0] = us }
			// Q3_K 8T
			t0 = time.now()
			for _ in 0 ..< ITERS { run_expert_q3(&e, &pool8) }
			us = f64(time.duration_nanoseconds(time.since(t0))) / f64(ITERS) / 1000.0
			if us < min_q3[1] { min_q3[1] = us }
		}
	}

	fmt.println("expert gate_up 1024x2048 + down 2048x512, us (min of 5 rounds, 20 iters)")
	fmt.printf("%-8s %10s %10s %10s %10s %10s\n", "code", "avx2 1T", "avx2 8T", "scalar", "Q3_K 1T", "Q3_K 8T")
	for code, ci in CODES {
		fmt.printf("%-8s %10.1f %10.1f %10.1f %10.1f %10.1f\n",
			quant.FITQ_SPECS[code].name, min_us[ci][0], min_us[ci][1], min_us[ci][2], min_q3[0], min_q3[1])
	}
}
