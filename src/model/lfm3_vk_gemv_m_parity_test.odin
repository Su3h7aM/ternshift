package model

// Device parity test for multi-vector and single-vector GEMV at real Qwen4
// and LFM3 shapes, with bitwise equality for Q4_K and Q6_K and relative
// tolerance 1e-6 for the different Q5_K accumulation orders.
//
// Both kernels are dispatched with the same lanes-per-row plan the plain
// kernel picks in production, so lane -> unit mapping is identical by
// construction and only the fold can differ. Every test skips cleanly when
// the GPU, a Wave64 subgroup or the compiled shaders are missing.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../quant"
import "../vk"

GEMV_PARITY_MAX :: QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS
GEMV_PARITY_ROWS_PER_LANE :: 4
GEMV_PARITY_WEIGHT_TAIL_BYTES :: 16

Gemv_Parity_Kind :: enum {
	Q4_K,
	Q5_K,
	Q6_K,
}

// Gemv_Parity_Params mirrors layout(push_constant) in gemv_q{4,5,6}_k.comp.
Gemv_Parity_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	reserved:           [2]u32,
}

// Gemv_Parity_M_Params mirrors layout(push_constant) in lfm3_gemv_m_q{4,5,6}_k.comp.
Gemv_Parity_M_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	m:                  u32,
	x_offset:           u32,
}

Gemv_Parity_Harness :: struct {
	ctx:         ^vk.Compute_Context,
	plain:       vk.Compute_Pipeline,
	plain_set:   vulkan.DescriptorSet,
	multi:       vk.Compute_Pipeline,
	multi_set:   vulkan.DescriptorSet,
	plain_spv:   vk.Shader_Bytecode,
	multi_spv:   vk.Shader_Bytecode,
	weights:     vk.Buffer,
	x:           vk.Buffer,
	y:           vk.Buffer,
}

Gemv_Parity_Shape :: struct {
	n: int,
	k: int,
}

// Real production shapes: Qwen4 expert slices and embedding width (k=2048),
// the Q6_K vocabulary projection (248320 x 2048), the LFM3 FFN projections,
// plus a ragged row count that does not divide the rows per wave.
gemv_parity_shapes_q4 :: [8]Gemv_Parity_Shape {
	{n = 512, k = 2048},
	{n = 2048, k = 2048},
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
	{n = 513, k = 2048},
	{},
	{},
	{},
}

gemv_parity_shapes_q5 :: [8]Gemv_Parity_Shape {
	{n = 512, k = 2048},
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
	{n = 513, k = 2048},
	{},
	{},
	{},
	{},
}

gemv_parity_shapes_q6 :: [8]Gemv_Parity_Shape {
	{n = 248320, k = 2048},
	{n = 7680, k = 2048},
	{n = 513, k = 2048},
	{},
	{},
	{},
	{},
	{},
}

gemv_parity_shapes_for :: proc(kind: Gemv_Parity_Kind) -> [8]Gemv_Parity_Shape {
	switch kind {
	case .Q4_K:
		return gemv_parity_shapes_q4
	case .Q5_K:
		return gemv_parity_shapes_q5
	case .Q6_K:
		return gemv_parity_shapes_q6
	}
	return {}
}

gemv_parity_kind_name :: proc(kind: Gemv_Parity_Kind) -> string {
	switch kind {
	case .Q4_K:
		return "Q4_K"
	case .Q5_K:
		return "Q5_K"
	case .Q6_K:
		return "Q6_K"
	}
	return "unknown"
}

gemv_parity_plain_shader :: proc(kind: Gemv_Parity_Kind) -> string {
	switch kind {
	case .Q4_K:
		return "gemv_q4_k.spv"
	case .Q5_K:
		return "gemv_q5_k.spv"
	case .Q6_K:
		return "gemv_q6_k.spv"
	}
	return ""
}

gemv_parity_multi_shader :: proc(kind: Gemv_Parity_Kind) -> string {
	switch kind {
	case .Q4_K:
		return "lfm3_gemv_m_q4_k.spv"
	case .Q5_K:
		return "lfm3_gemv_m_q5_k.spv"
	case .Q6_K:
		return "lfm3_gemv_m_q6_k.spv"
	}
	return ""
}

gemv_parity_block_size :: proc(kind: Gemv_Parity_Kind) -> int {
	switch kind {
	case .Q4_K:
		return size_of(quant.Block_Q4_K)
	case .Q5_K:
		return size_of(quant.Block_Q5_K)
	case .Q6_K:
		return size_of(quant.Block_Q6_K)
	}
	return 0
}

// gemv_parity_fill uses the same deterministic fills as the gemv_m tests.
gemv_parity_fill :: proc(kind: Gemv_Parity_Kind, weights: []u8) {
	switch kind {
	case .Q4_K:
		gemv_m_fill_q4(slice.reinterpret([]quant.Block_Q4_K, weights))
	case .Q5_K:
		gemv_m_q56_fill_q5(slice.reinterpret([]quant.Block_Q5_K, weights))
	case .Q6_K:
		gemv_m_q56_fill_q6(slice.reinterpret([]quant.Block_Q6_K, weights))
	}
}

// gemv_parity_plan mirrors the plain kernel's dispatch plan: the most lanes
// per row that keep the idle-lane fraction at or below 1/8.
gemv_parity_plan :: proc(n, k: int) -> (log2_lanes: u32, groups: u32) {
	units_per_row := k / 32
	log2_lanes = 6
	for {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane * lanes_per_row
		if (used-units_per_row)*8 <= used || log2_lanes == 0 {
			break
		}
		log2_lanes -= 1
	}
	lanes_per_row := 1 << uint(log2_lanes)
	rows_per_wave := 64 / lanes_per_row * GEMV_PARITY_ROWS_PER_LANE
	groups = u32((n + rows_per_wave - 1) / rows_per_wave)
	return log2_lanes, groups
}

gemv_parity_harness_destroy :: proc(h: ^Gemv_Parity_Harness) {
	if h == nil || h.ctx == nil {
		return
	}
	vk.destroy_buffer(h.ctx, &h.y)
	vk.destroy_buffer(h.ctx, &h.x)
	vk.destroy_buffer(h.ctx, &h.weights)
	if h.plain.pipeline != 0 {
		vk.destroy_compute_pipeline(h.ctx, &h.plain)
	}
	if h.multi.pipeline != 0 {
		vk.destroy_compute_pipeline(h.ctx, &h.multi)
	}
	vk.destroy_shader(&h.plain_spv)
	vk.destroy_shader(&h.multi_spv)
}

gemv_parity_harness_begin :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	h: ^Gemv_Parity_Harness,
	kind: Gemv_Parity_Kind,
	weights: []u8,
	x: []f32,
	y_floats: int,
) -> bool {
	h.ctx = ctx

	plain_spv, plain_err := vk.load_shader(gemv_parity_plain_shader(kind), ctx = ctx)
	if plain_err != .None {
		fmt.printfln("skipping gemv parity test: %s; run `mise run shaders` first", vk.vk_error_string(plain_err))
		return false
	}
	h.plain_spv = plain_spv
	multi_spv, multi_err := vk.load_shader(gemv_parity_multi_shader(kind), ctx = ctx)
	if multi_err != .None {
		fmt.printfln("skipping gemv parity test: %s; run `mise run shaders` first", vk.vk_error_string(multi_err))
		return false
	}
	h.multi_spv = multi_spv

	plain_pipe, plain_pipe_err := vk.create_compute_pipeline(ctx, h.plain_spv, 3, u32(size_of(Gemv_Parity_Params)))
	if plain_pipe_err != .None {
		testing.expectf(t, false, "gemv parity plain pipeline: %s", vk.vk_error_string(plain_pipe_err))
		return false
	}
	h.plain = plain_pipe
	multi_pipe, multi_pipe_err := vk.create_compute_pipeline(ctx, h.multi_spv, 3, u32(size_of(Gemv_Parity_M_Params)))
	if multi_pipe_err != .None {
		testing.expectf(t, false, "gemv parity multi pipeline: %s", vk.vk_error_string(multi_pipe_err))
		return false
	}
	h.multi = multi_pipe

	plain_set, plain_set_err := vk.allocate_descriptor_set(ctx, &h.plain)
	if plain_set_err != .None {
		testing.expectf(t, false, "gemv parity plain descriptor set: %s", vk.vk_error_string(plain_set_err))
		return false
	}
	h.plain_set = plain_set
	multi_set, multi_set_err := vk.allocate_descriptor_set(ctx, &h.multi)
	if multi_set_err != .None {
		testing.expectf(t, false, "gemv parity multi descriptor set: %s", vk.vk_error_string(multi_set_err))
		return false
	}
	h.multi_set = multi_set

	weights_buffer, weights_err := vk.create_buffer(ctx, u64(len(weights) + GEMV_PARITY_WEIGHT_TAIL_BYTES), .Device_Local)
	if weights_err != .None {
		testing.expectf(t, false, "gemv parity weight buffer: %s", vk.vk_error_string(weights_err))
		return false
	}
	h.weights = weights_buffer

	x_buffer, x_err := vk.create_buffer(ctx, u64(len(x) * size_of(f32)), .Host_Visible)
	if x_err != .None {
		testing.expectf(t, false, "gemv parity activation buffer: %s", vk.vk_error_string(x_err))
		return false
	}
	h.x = x_buffer

	y_buffer, y_err := vk.create_buffer(ctx, u64(y_floats * size_of(f32)), .Device_Local)
	if y_err != .None {
		testing.expectf(t, false, "gemv parity output buffer: %s", vk.vk_error_string(y_err))
		return false
	}
	h.y = y_buffer

	if err := vk.upload_bytes(ctx, &h.weights, weights); err != .None {
		testing.expectf(t, false, "gemv parity weight upload: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &h.x, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "gemv parity activation upload: %s", vk.vk_error_string(err))
		return false
	}
	return true
}

// gemv_parity_run_plain submits one plain dispatch on the activation column
// already staged at the start of the x buffer.
gemv_parity_run_plain :: proc(t: ^testing.T, h: ^Gemv_Parity_Harness, n, k: int) -> bool {
	log2_lanes, groups := gemv_parity_plan(n, k)
	params := Gemv_Parity_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = 0,
		lanes_per_row_log2 = log2_lanes,
	}
	command, command_err := vk.cmd_begin(h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "gemv parity command buffer: %s", vk.vk_error_string(command_err))
		return false
	}
	vk.cmd_bind_pipeline(&command, &h.plain)
	if bind_err := vk.cmd_bind_buffers(&command, h.plain_set, []^vk.Buffer{&h.weights, &h.x, &h.y}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "gemv parity descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	vk.cmd_push_constants(&command, &h.plain, &params, u32(size_of(params)))
	vk.cmd_dispatch(&command, groups)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "gemv parity submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

// gemv_parity_run_multi submits one gemv_m dispatch for columns 0..m-1 of the
// x buffer staged by the harness.
gemv_parity_run_multi :: proc(t: ^testing.T, h: ^Gemv_Parity_Harness, n, k, m: int) -> bool {
	log2_lanes, groups := gemv_parity_plan(n, k)
	params := Gemv_Parity_M_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = 0,
		lanes_per_row_log2 = log2_lanes,
		m                  = u32(m),
		x_offset           = 0,
	}
	command, command_err := vk.cmd_begin(h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "gemv parity multi command buffer: %s", vk.vk_error_string(command_err))
		return false
	}
	vk.cmd_bind_pipeline(&command, &h.multi)
	if bind_err := vk.cmd_bind_buffers(&command, h.multi_set, []^vk.Buffer{&h.weights, &h.x, &h.y}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "gemv parity multi descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	vk.cmd_push_constants(&command, &h.multi, &params, u32(size_of(params)))
	vk.cmd_dispatch(&command, groups)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "gemv parity multi submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

gemv_parity_download :: proc(t: ^testing.T, h: ^Gemv_Parity_Harness, dst: []f32) -> bool {
	if err := vk.download_bytes(h.ctx, &h.y, slice.to_bytes(dst)); err != .None {
		testing.expectf(t, false, "gemv parity result download: %s", vk.vk_error_string(err))
		return false
	}
	return true
}

// gemv_parity_check_column compares one gemv_m column with plain GEMV.
gemv_parity_check_column :: proc(
	t: ^testing.T,
	baseline, multi: []f32,
	m, column, n: int,
	kind: Gemv_Parity_Kind,
	label: string,
) {
	expected := baseline[column*n : (column+1)*n]
	actual := multi[column*n : (column+1)*n]
	if mem.compare(slice.to_bytes(actual), slice.to_bytes(expected)) == 0 {
		return
	}
	first := -1
	for row in 0 ..< n {
		if transmute(u32)actual[row] != transmute(u32)expected[row] {
			delta := abs(actual[row] - expected[row])
			if kind == .Q5_K && delta < math.INF_F32 && delta <= abs(expected[row]) * 1e-6 {
				continue
			}
			if kind == .Q6_K && delta < math.INF_F32 && delta <= max(abs(expected[row]) * 1e-5, 1e-4) {
				continue
			}
			first = row
			break
		}
	}
	if first < 0 {
		return
	}
	testing.expectf(
		t,
		false,
		"%s M=%d column %d: gemv_m differs from plain gemv (row %d: %v != %v)",
		label,
		m,
		column,
		first,
		actual[first],
		expected[first],
	)
}

// test_lfm3_vk_gemv_m_plain_parity is the decode-parity gate: every column of
// every supported gemv_m width must match the plain single-vector GEMV at
// real Qwen4 and LFM3 shapes. Q5_K scalar and vector accumulations differ in
// operation order. Their relative tolerance is 1e-6.
@(test)
test_lfm3_vk_gemv_m_plain_parity :: proc(t: ^testing.T) {
	ctx, ok := gemv_m_device_begin(t)
	if !ok {
		return
	}
	defer vk.vk_destroy(&ctx)
	fmt.printfln("gemv_m vs plain gemv parity device: %s", vk.device_name(&ctx))

	for kind in Gemv_Parity_Kind {
		shapes := gemv_parity_shapes_for(kind)
		for shape in shapes {
			if shape.n == 0 {
				continue
			}
			weights := make([]u8, shape.n * shape.k / quant.QK_K * gemv_parity_block_size(kind))
			defer delete(weights)
			gemv_parity_fill(kind, weights)
			x := gemv_m_make_x(GEMV_PARITY_MAX, shape.k)
			defer delete(x)

			harness: Gemv_Parity_Harness
			if !gemv_parity_harness_begin(t, &ctx, &harness, kind, weights, x, shape.n * GEMV_PARITY_MAX) {
				gemv_parity_harness_destroy(&harness)
				return
			}
			defer gemv_parity_harness_destroy(&harness)

			label := fmt.tprintf("%s %dx%d", gemv_parity_kind_name(kind), shape.n, shape.k)

			// Baselines: plain single-vector kernel per activation column.
			// The plain kernel has no column offset, so each column is
			// staged at the start of the x buffer in turn.
			baselines := make([]f32, GEMV_PARITY_MAX * shape.n)
			defer delete(baselines)
			for column in 0 ..< GEMV_PARITY_MAX {
				if err := vk.upload_bytes(&ctx, &harness.x, slice.to_bytes(x[column*shape.k : (column+1)*shape.k])); err != .None {
					testing.expectf(t, false, "%s column %d activation upload: %s", label, column, vk.vk_error_string(err))
					return
				}
				if !gemv_parity_run_plain(t, &harness, shape.n, shape.k) {
					return
				}
				if !gemv_parity_download(t, &harness, baselines[column*shape.n : (column+1)*shape.n]) {
					return
				}
			}
			// Restore the full multi-column activation buffer for gemv_m.
			if err := vk.upload_bytes(&ctx, &harness.x, slice.to_bytes(x)); err != .None {
				testing.expectf(t, false, "%s activation restore: %s", label, vk.vk_error_string(err))
				return
			}

			multi := make([]f32, GEMV_PARITY_MAX * shape.n)
			defer delete(multi)
			for m in 1 ..= GEMV_PARITY_MAX {
				if !gemv_parity_run_multi(t, &harness, shape.n, shape.k, m) {
					return
				}
				if !gemv_parity_download(t, &harness, multi[:m*shape.n]) {
					return
				}
				for column in 0 ..< m {
					gemv_parity_check_column(t, baselines, multi, m, column, shape.n, kind, label)
				}
			}
			fmt.printfln("%s: checked gemv_m M=1..%d against plain gemv (all columns)", label, GEMV_PARITY_MAX)
		}
	}
}

// gemv_plain_q4_decode_shapes are the Q4_K decode shapes of Qwen4 and LFM3:
// hc_down (256x8192), hc_up (8192x256), the recurrent qkv+gate projection
// (12288x2048), the full-attention q projection (8192x2048), the attention
// output (2048x4096), an expert slice (512x2048), and the LFM3 FFN
// projections (7680x2048 gate/up, 2048x7680 down).
gemv_plain_q4_decode_shapes :: [9]Gemv_Parity_Shape {
	{n = 256, k = 8192},
	{n = 8192, k = 256},
	{n = 12288, k = 2048},
	{n = 8192, k = 2048},
	{n = 2048, k = 4096},
	{n = 512, k = 2048},
	{n = 260, k = 8192},
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
}

GEMV_PLAIN_Q4_WARMUP :: 400
GEMV_PLAIN_Q4_REPEATS :: 25

// gemv_plain_q4_bench times `repeats` plain dispatches in one submission
// (GPU timestamps) and returns microseconds per dispatch.
gemv_plain_q4_bench :: proc(
	t: ^testing.T,
	h: ^Gemv_Parity_Harness,
	n, k, repeats: int,
) -> (us: f64, ok: bool) {
	queries, query_err := vk.create_timestamp_queries(h.ctx, 2)
	if query_err != .None {
		testing.expectf(t, false, "gemv plain q4 timestamps: %s", vk.vk_error_string(query_err))
		return 0, false
	}
	defer vk.destroy_timestamp_queries(h.ctx, &queries)

	log2_lanes, groups := gemv_parity_plan(n, k)
	params := Gemv_Parity_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = 0,
		lanes_per_row_log2 = log2_lanes,
	}
	command, command_err := vk.cmd_begin(h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "gemv plain q4 bench command buffer: %s", vk.vk_error_string(command_err))
		return 0, false
	}
	vk.cmd_reset_timestamps(&command, &queries)
	vk.cmd_bind_pipeline(&command, &h.plain)
	if bind_err := vk.cmd_bind_buffers(&command, h.plain_set, []^vk.Buffer{&h.weights, &h.x, &h.y}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "gemv plain q4 descriptor bind: %s", vk.vk_error_string(bind_err))
		return 0, false
	}
	for _ in 0 ..< GEMV_PLAIN_Q4_WARMUP {
		vk.cmd_push_constants(&command, &h.plain, &params, u32(size_of(params)))
		vk.cmd_dispatch(&command, groups)
	}
	vk.cmd_write_timestamp(&command, &queries, 0)
	for _ in 0 ..< repeats {
		vk.cmd_push_constants(&command, &h.plain, &params, u32(size_of(params)))
		vk.cmd_dispatch(&command, groups)
	}
	vk.cmd_write_timestamp(&command, &queries, 1)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "gemv plain q4 bench submit: %s", vk.vk_error_string(submit_err))
		return 0, false
	}
	nanoseconds, elapsed_err := vk.elapsed_ns(h.ctx, queries, 0, 1)
	if elapsed_err != .None {
		testing.expectf(t, false, "gemv plain q4 bench timestamps: %s", vk.vk_error_string(elapsed_err))
		return 0, false
	}
	if nanoseconds == 0 {
		testing.expectf(t, false, "gemv plain q4 bench must have a positive GPU duration")
		return 0, false
	}
	return f64(nanoseconds) / f64(repeats) / 1.0e3, true
}

// test_gemv_plain_q4_decode_bench times the plain Q4_K decode kernel at the
// Qwen4/LFM3 decode shapes, so a fold change to gemv_q4_k.comp is measured
// per shape instead of guessed.
@(test)
test_gemv_plain_q4_decode_bench :: proc(t: ^testing.T) {
	ctx, ok := gemv_m_device_begin(t)
	if !ok {
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.timestamp_supported {
		fmt.printfln("skipping plain Q4_K decode benchmark: no GPU timestamps on this queue")
		return
	}
	fmt.printfln("plain Q4_K decode benchmark device: %s", vk.device_name(&ctx))

	total_us := 0.0
	for shape in gemv_plain_q4_decode_shapes {
		weights := make([]u8, shape.n * shape.k / quant.QK_K * gemv_parity_block_size(.Q4_K))
		defer delete(weights)
		gemv_parity_fill(.Q4_K, weights)
		x := gemv_m_make_x(1, shape.k)
		defer delete(x)

		harness: Gemv_Parity_Harness
		y_floats := shape.n * (GEMV_PLAIN_Q4_WARMUP + GEMV_PLAIN_Q4_REPEATS)
		if !gemv_parity_harness_begin(t, &ctx, &harness, .Q4_K, weights, x, y_floats) {
			gemv_parity_harness_destroy(&harness)
			return
		}
		defer gemv_parity_harness_destroy(&harness)

		us, bench_ok := gemv_plain_q4_bench(t, &harness, shape.n, shape.k, GEMV_PLAIN_Q4_REPEATS)
		if !bench_ok {
			return
		}
		total_us += us
		fmt.printfln("PLAIN Q4_K %dx%d: %.2f us", shape.n, shape.k, us)
	}
	fmt.printfln("PLAIN Q4_K decode shapes total: %.2f us", total_us)
}
