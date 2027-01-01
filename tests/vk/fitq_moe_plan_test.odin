package vk

import "core:math"
import "core:mem"
import "core:testing"
import "vendor:vulkan"
import "../cpu"
import "../quant"

// The GPU routes a token to 8 of 16 experts that use all matrix codes and are in two
// pool buffers, one of them not resident. The planned layer must give the weighted sum of
// the other seven, and the readback must have the missed expert. A window of two or nine tokens
// with the same routes must give the same rows.
@(test)
test_fitq_moe_plan_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena)
	defer mem.dynamic_arena_destroy(&arena)
	context.allocator = mem.dynamic_arena_allocator(&arena)

	WIDTH :: 2048
	WINDOW :: 9
	HIDDEN :: 512
	BLOCK :: 128
	EXPERTS :: 16
	TOP_K :: 8
	GRANULE :: 65536
	LAYER :: 1 // the plan must use the rows of this layer, not of the first
	SLOT :: 40 * GRANULE

	buffers: [dynamic]^Buffer
	defer for buffer in buffers {
		destroy_buffer(&ctx, buffer)
	}
	make_buffer :: proc(t: ^testing.T, ctx: ^Compute_Context, all: ^[dynamic]^Buffer, bytes: int, data: []u8 = nil, usage := vulkan.BufferUsageFlags{.STORAGE_BUFFER}) -> ^Buffer {
		buffer := new(Buffer)
		err: Vk_Error
		buffer^, err = create_buffer(ctx, u64(bytes), .Host_Visible, usage)
		testing.expect_value(t, err, Vk_Error.None)
		mem.set(buffer.mapped, 0, bytes)
		copy(([^]u8)(buffer.mapped)[:bytes], data)
		append(all, buffer)
		return buffer
	}

	experts: [EXPERTS]moe_cpu_expert
	records: [2 * EXPERTS]Fitq_Moe_Plan_Codes
	places: [2 * EXPERTS]i32
	for &place in places {
		place = -1
	}
	pools: [2]Buffer
	pool_bytes := [2][]u8{make([]u8, EXPERTS / 2 * SLOT), make([]u8, EXPERTS / 2 * SLOT)}
	codes: [2]Fitq_Code_Set
	put :: proc(slot: []u8, cursor: ^int, words: []u8) -> u32 {
		offset := mem.align_forward_int(cursor^, 256)
		copy(slot[offset:], words)
		cursor^ = offset + len(words)
		return u32(offset / 4)
	}
	for &e, index in experts {
		e.gate_code = quant.Fitq_Code(index % len(quant.Fitq_Code))
		e.down_code = quant.Fitq_Code((index + 7) % len(quant.Fitq_Code))
		e.gate_unit = quant.FITQ_SPECS[e.gate_code].default_unit
		e.down_unit = quant.FITQ_SPECS[e.down_code].default_unit
		e.gate_streams = make([]u32, (WIDTH/16)*(2*HIDDEN/16)*quant.FITQ_SPECS[e.gate_code].words_per_tile)
		e.down_streams = make([]u32, (WIDTH/16)*(HIDDEN/16)*quant.FITQ_SPECS[e.down_code].words_per_tile)
		moe_fill_words(e.gate_streams, 0x9E3779B9 + u32(index)*101)
		moe_fill_words(e.down_streams, 0x7F4A7C15 + u32(index)*211)
		e.gate_s_row = make([]f32, 2*HIDDEN)
		e.down_s_row = make([]f32, WIDTH)
		for &value, row in e.gate_s_row {
			value = 0.04 + f32((row*7 + index*13) % 23)*0.004
		}
		for &value, row in e.down_s_row {
			value = 0.03 + f32((row*5 + index*17) % 19)*0.005
		}
		pool, granule := index % 2, index / 2 * (SLOT / GRANULE)
		slot := pool_bytes[pool][granule*GRANULE:][:SLOT]
		cursor := 0
		flat := LAYER*EXPERTS + index
		places[flat] = i32(pool << 16 | granule)
		records[flat] = {
			gate_streams = put(slot, &cursor, mem.slice_to_bytes(e.gate_streams)), gate_s_row = put(slot, &cursor, mem.slice_to_bytes(e.gate_s_row)),
			gate_unit = e.gate_unit,
			down_streams = put(slot, &cursor, mem.slice_to_bytes(e.down_streams)), down_s_row = put(slot, &cursor, mem.slice_to_bytes(e.down_s_row)),
			down_unit = e.down_unit,
			codes = u32(e.gate_code) | u32(e.down_code) << 8,
		}
		testing.expect(t, cursor <= SLOT)
		codes[0] += {e.gate_code}
		codes[1] += {e.down_code}
	}
	for &pool, index in pools {
		pool = make_buffer(t, &ctx, &buffers, len(pool_bytes[index]), pool_bytes[index])^
	}

	in_bits := make([]u32, WIDTH/32)
	gate_out := make([]u32, 2*EXPERTS*2*HIDDEN/32)
	down_in := make([]u32, 2*EXPERTS*HIDDEN/32)
	down_out := make([]u32, 2*EXPERTS*WIDTH/32)
	moe_fill_words(in_bits, 0x11111111)
	moe_fill_words(gate_out, 0x22222222)
	moe_fill_words(down_in, 0x33333333)
	moe_fill_words(down_out, 0x44444444)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)
	pipelines: Fitq_Moe_Plan_Pipelines
	testing.expect_value(t, fitq_moe_plan_pipelines_init(&ctx, &pipelines, codes[0] + codes[1]), Vk_Error.None)
	defer fitq_moe_plan_pipelines_destroy(&ctx, &pipelines)
	shader, shader_err := load_shader("moe_route_fused_coded.spv", ctx = &ctx)
	testing.expect_value(t, shader_err, Vk_Error.None)
	defer destroy_shader(&shader)
	route, route_err := create_compute_pipeline(&ctx, shader, 14, 64, push_descriptors = true)
	testing.expect_value(t, route_err, Vk_Error.None)
	defer destroy_compute_pipeline(&ctx, &route)

	x := make([]f32, WINDOW*WIDTH)
	for &value, i in x {
		value = math.sin(f32(i)*0.13)*2.5
	}
	a_q: [WINDOW][]i8
	blocks: [WINDOW][]quant.Fitq_A8_Block
	x_rot, signs, work := make([]f32, WIDTH), make([]f32, WIDTH), make([]f32, 2*WIDTH + BLOCK)
	for token in 0 ..< WINDOW {
		a_q[token] = make([]i8, WIDTH)
		blocks[token] = make([]quant.Fitq_A8_Block, WIDTH/BLOCK)
		cpu.fitq_rotate_in(x_rot, x[token*WIDTH:][:WIDTH], WIDTH, BLOCK, in_bits, signs)
		quant.fitq_quantize_a8(x_rot, a_q[token], blocks[token], BLOCK)
	}
	window_shader, window_err := load_shader("moe_plan_batch_coded.spv", ctx = &ctx)
	testing.expect_value(t, window_err, Vk_Error.None)
	defer destroy_shader(&window_shader)
	window_plan, window_plan_err := create_compute_pipeline(&ctx, window_shader, 9, 56, push_descriptors = true)
	testing.expect_value(t, window_plan_err, Vk_Error.None)
	defer destroy_compute_pipeline(&ctx, &window_plan)

	wide_shader, wide_err := load_shader("moe_plan_batch_coded_wide.spv", ctx = &ctx)
	testing.expect_value(t, wide_err, Vk_Error.None)
	defer destroy_shader(&wide_shader)
	wide_plan, wide_plan_err := create_compute_pipeline(&ctx, wide_shader, 9, 56, push_descriptors = true)
	testing.expect_value(t, wide_plan_err, Vk_Error.None)
	defer destroy_compute_pipeline(&ctx, &wide_plan)
	input := make_buffer(t, &ctx, &buffers, WINDOW*WIDTH*4, mem.slice_to_bytes(x))
	logits := make_buffer(t, &ctx, &buffers, EXPERTS*4)
	residency := make_buffer(t, &ctx, &buffers, size_of(places))
	ids := make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*4)
	weights := make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*4)
	combine := make_buffer(t, &ctx, &buffers, max(TOP_K+2, 2*WINDOW)*4)
	readback := make_buffer(t, &ctx, &buffers, 2*(2+4*WINDOW*TOP_K)*4)
	ready := make_buffer(t, &ctx, &buffers, 3*4)
	table := make_buffer(t, &ctx, &buffers, fitq_moe_plan_table_rows(WINDOW*TOP_K)*size_of(Fitq_Moe_Plan_Row))
	indirect := make_buffer(t, &ctx, &buffers, int(fitq_moe_plan_indirect_bytes()), nil, {.STORAGE_BUFFER, .INDIRECT_BUFFER})
	record_buf := make_buffer(t, &ctx, &buffers, size_of(records), mem.any_to_bytes(records))
	in_signs := make_buffer(t, &ctx, &buffers, len(in_bits)*4, mem.slice_to_bytes(in_bits))
	output := make_buffer(t, &ctx, &buffers, WINDOW*WIDTH*4)
	plan := Fitq_Moe_Plan{
		pipelines = &pipelines, pools = pools[:], table = table, indirect = indirect,
		top_k = TOP_K, tokens = 1, width = WIDTH, hidden = HIDDEN, block_size = BLOCK, gate_codes = codes[0], down_codes = codes[1],
		gate_up_out_signs = make_buffer(t, &ctx, &buffers, len(gate_out)*4, mem.slice_to_bytes(gate_out)),
		down_in_signs = make_buffer(t, &ctx, &buffers, len(down_in)*4, mem.slice_to_bytes(down_in)),
		down_out_signs = make_buffer(t, &ctx, &buffers, len(down_out)*4, mem.slice_to_bytes(down_out)),
	}
	scratch := Fitq_Moe_Scratch{
		a_q_in = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*WIDTH)},
		a_scales_in = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*WIDTH/BLOCK*4)}, a_sums_in = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*WIDTH/BLOCK*4)},
		gate_up_out = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*2*HIDDEN*4)},
		a_q_hidden = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*HIDDEN)},
		a_scales_hidden = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*HIDDEN/BLOCK*4)}, a_sums_hidden = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*HIDDEN/BLOCK*4)},
		down_out = {buffer = make_buffer(t, &ctx, &buffers, WINDOW*TOP_K*WIDTH*4)},
		output = {buffer = output},
	}

	// Each half of the experts gets one token, so that both use all buffers and codes.
	for half in 0 ..< 2 {
		first := half * TOP_K
		missed := first + 3
		mass: f32
		for e in 0 ..< EXPERTS {
			selected := e >= first && e < first+TOP_K
			([^]f32)(logits.mapped)[e] = 1.0 + f32(e % TOP_K)*0.2 if selected else -20.0
			mass += math.exp(1.0 + f32(e % TOP_K)*0.2) if selected else 0
		}
		copy(([^]i32)(residency.mapped)[:len(places)], places[:])
		([^]i32)(residency.mapped)[LAYER*EXPERTS + missed] = -1

		want := make([]f32, WINDOW*WIDTH)
		one := make([]f32, WIDTH)
		for e in first ..< first+TOP_K {
			if e == missed {
				continue
			}
			for token in 0 ..< WINDOW {
				moe_run_cpu_expert(one, a_q[token], blocks[token], &experts[e], gate_out, down_in, down_out, LAYER*EXPERTS + e, work, signs)
				for &value, i in want[token*WIDTH:][:WIDTH] {
					value += math.exp(1.0 + f32(e % TOP_K)*0.2) / mass * one[i]
				}
			}
		}

		for tokens in ([?]int{1, 2, 8, WINDOW}) {
			plan.tokens = tokens
			routes := tokens * TOP_K
			command, begin_err := cmd_begin(&ctx)
			testing.expect_value(t, begin_err, Vk_Error.None)
			if tokens == 1 {
				ranges := [14]Buffer_Range{
					{buffer = logits}, {buffer = ids}, {buffer = weights}, {buffer = combine}, {buffer = combine}, {buffer = combine},
					{buffer = residency}, {buffer = table}, {buffer = indirect}, {buffer = combine}, {buffer = readback}, {buffer = ready},
					{buffer = logits}, {buffer = record_buf},
				}
				params := [16]u32{
					0 = EXPERTS, 1 = TOP_K, 2 = transmute(u32)f32(1e-20), 6 = LAYER, 7 = FITQ_MOE_PLAN_CLASSES,
					13 = 2 * HIDDEN / FITQ_MOE_PLAN_ROWS_PER_WORKGROUP, 14 = WIDTH / FITQ_MOE_PLAN_ROWS_PER_WORKGROUP,
				}
				cmd_bind_pipeline(&command, &route)
				testing.expect_value(t, cmd_push_descriptor_ranges(&command, &route, ranges[:]), Vk_Error.None)
				cmd_push_constants(&command, &route, &params, size_of(params))
			} else {
				// The routes of the first token are the result of the pass before.
				for token in 1 ..< tokens {
					copy(([^]u32)(ids.mapped)[token*TOP_K:][:TOP_K], ([^]u32)(ids.mapped)[:TOP_K])
					copy(([^]u32)(weights.mapped)[token*TOP_K:][:TOP_K], ([^]u32)(weights.mapped)[:TOP_K])
				}
				ranges := [9]Buffer_Range{
					{buffer = ids}, {buffer = weights}, {buffer = residency}, {buffer = table}, {buffer = indirect},
					{buffer = combine}, {buffer = readback}, {buffer = ready}, {buffer = record_buf},
				}
				params := [14]u32{
					0 = LAYER, 1 = EXPERTS, 2 = TOP_K, 3 = FITQ_MOE_PLAN_CLASSES,
					8 = 2 * HIDDEN / FITQ_MOE_PLAN_ROWS_PER_WORKGROUP, 9 = WIDTH / FITQ_MOE_PLAN_ROWS_PER_WORKGROUP,
					11 = u32(tokens), 12 = u32(2 + 4*routes), 13 = u32((1 << 32) / TOP_K),
				}
				pipeline := &wide_plan if routes > 64 else &window_plan
				cmd_bind_pipeline(&command, pipeline)
				testing.expect_value(t, cmd_push_descriptor_ranges(&command, pipeline, ranges[:]), Vk_Error.None)
				cmd_push_constants(&command, pipeline, &params, size_of(params))
			}
			cmd_dispatch(&command, 1)
			cmd_barrier_compute_to_indirect(&command)
			testing.expect_value(t, cmd_fitq_rotate_quantize_a8(
				&command, &rt, {buffer = input}, {buffer = in_signs}, scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in, WIDTH, tokens,
			), Vk_Error.None)
			cmd_barrier_compute(&command)
			stages := [?]proc(command: ^Command, plan: ^Fitq_Moe_Plan, s: ^Fitq_Moe_Scratch) -> Vk_Error{
				cmd_fitq_moe_plan_gate_up, cmd_fitq_moe_plan_swiglu, cmd_fitq_moe_plan_down, cmd_fitq_moe_plan_combine,
			}
			for stage in stages {
				testing.expect_value(t, stage(&command, &plan, &scratch), Vk_Error.None)
				cmd_barrier_compute(&command)
			}
			cmd_barrier_host_read(&command)
			testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None)

			words := ([^]u32)(readback.mapped)
			result := words[LAYER*(2+3*TOP_K):] if tokens == 1 else words[LAYER*(2+4*routes):]
			testing.expect_value(t, [2]u32{result[0], result[1]}, [2]u32{u32(tokens), 1})
			for token in 0 ..< tokens {
				expert := result[2] if tokens == 1 else result[2+3*token+1]
				testing.expect_value(t, expert, u32(missed))
			}
			worst: f32
			for value, i in ([^]f32)(output.mapped)[:tokens*WIDTH] {
				worst = max(worst, math.abs(value - want[i]) / (1 + math.abs(want[i])))
			}
			testing.expectf(t, worst <= 5e-2, "half %d, %d tokens: largest error %e", half, tokens, worst)
		}
	}
}
