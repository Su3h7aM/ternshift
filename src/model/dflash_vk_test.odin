package model

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"
import "../tensor"
import "../vk"

DFLASH_VK_TEST_WIDTH :: 64
DFLASH_VK_TEST_VOCAB :: 96
DFLASH_VK_TEST_RANK :: 32
DFLASH_VK_TEST_TAPS :: 3
DFLASH_VK_TEST_CAPACITY :: 600

// dflash_vk_value is a deterministic hash of (seed, index) in [-scale, scale),
// free of the short periods that make tied logits.
@(private)
dflash_vk_value :: proc(seed, index: int, scale: f32) -> f32 {
	h := u32(index)*2654435761+u32(seed)*40503+0x9e3779b9
	h ~= h >> 15
	h *= 2246822519
	h ~= h >> 13
	h *= 3266489917
	h ~= h >> 16
	return (f32(h%20001)/10000-1)*scale
}

// dflash_vk_view makes a rows x cols tensor stored as F32, BF16 or Q8_0.
@(private)
dflash_vk_view :: proc(cols, rows, seed: int, scale: f32, dtype: tensor.DType = .F32, bias: f32 = 0) -> Tensor_View {
	values := make([]f32, cols*rows, context.temp_allocator)
	for &value, index in values {
		value = bias+dflash_vk_value(seed, index, scale)
	}
	#partial switch dtype {
	case .Q8_0:
		blocks := make([]quant.Block_Q8_0, len(values)/quant.QK8_0, context.temp_allocator)
		quant.quantize_row_q8_0(values, blocks)
		return {dtype = .Q8_0, data = slice.to_bytes(blocks), rows = rows, cols = cols}
	case .BF16:
		halves := make([]u16, len(values), context.temp_allocator)
		for value, index in values {
			halves[index] = quant.f32_to_bf16(value)
		}
		return {dtype = .BF16, data = slice.to_bytes(halves), rows = rows, cols = cols}
	}
	return inkling2_test_view(values, cols)
}

// dflash_vk_fixture is a three-layer draft (sliding window, full, sliding
// window) with GQA 2:1 heads of 32 and every width a multiple of 32. With
// `quantized` it stores its tensors like dspark-Inkling-2-Mini-Q8_0.gguf: the
// layer matrices and LM head as Q8_0, the Markov matrices as BF16.
@(private)
dflash_vk_fixture :: proc(quantized: bool) -> DFlash_Weights {
	width, vocab, rank, hidden, heads, kv_heads, dim :: DFLASH_VK_TEST_WIDTH, DFLASH_VK_TEST_VOCAB, DFLASH_VK_TEST_RANK, 96, 2, 1, 32
	taps :: DFLASH_VK_TEST_TAPS
	q: tensor.DType = quantized ? .Q8_0 : .F32
	b: tensor.DType = quantized ? .BF16 : .F32
	layers := make([]DFlash_Layer, 3, context.temp_allocator)
	for &layer, index in layers {
		seed := 100*(index+1)
		layer = {
			swa = index != 1,
			mix = dflash_vk_view(taps, 1, seed, 0.5, bias = 0.5), ctx_norm = dflash_vk_view(width, 1, seed+1, 0.2, bias = 1),
			ctx_key = dflash_vk_view(width, kv_heads*dim, seed+2, 0.25, q), ctx_value = dflash_vk_view(width, kv_heads*dim, seed+3, 0.25, q),
			ctx_key_norm = dflash_vk_view(dim, 1, seed+4, 0.2, bias = 1), norm = dflash_vk_view(width, 1, seed+5, 0.2, bias = 1),
			query = dflash_vk_view(width, heads*dim, seed+6, 0.25, q), key = dflash_vk_view(width, kv_heads*dim, seed+7, 0.25, q),
			value = dflash_vk_view(width, kv_heads*dim, seed+8, 0.25, q), query_norm = dflash_vk_view(dim, 1, seed+9, 0.2, bias = 1),
			key_norm = dflash_vk_view(dim, 1, seed+10, 0.2, bias = 1), output = dflash_vk_view(heads*dim, width, seed+11, 0.25, q),
			ffn_norm = dflash_vk_view(width, 1, seed+12, 0.2, bias = 1), gate = dflash_vk_view(width, hidden, seed+13, 0.25, q),
			up = dflash_vk_view(width, hidden, seed+14, 0.25, q), down = dflash_vk_view(hidden, width, seed+15, 0.25, q),
		}
	}
	target_layers := make([]i32, taps, context.temp_allocator)
	for &visit, index in target_layers {
		visit = i32(3*index+1)
	}
	return {
		width = width, vocab = vocab, hidden = hidden, heads = heads, kv_heads = kv_heads, dim = dim, rank = rank,
		window = 4, context_length = 640, epsilon = 1e-6, base = 1e4, cap = 30,
		target_layers = target_layers, layers = layers,
		embedding = dflash_vk_view(width, vocab, 1, 1), output = dflash_vk_view(width, vocab, 2, 1, q),
		embedding_norm = dflash_vk_view(width, 1, 3, 0.2, bias = 1), output_norm = dflash_vk_view(width, 1, 4, 0.2, bias = 1),
		masks = dflash_vk_view(width, DFLASH_BLOCK-1, 5, 1),
		mix = dflash_vk_view(taps, 1, 6, 0.5, bias = 0.5), ctx_norm = dflash_vk_view(width, 1, 7, 0.2, bias = 1),
		w1 = dflash_vk_view(rank, vocab, 8, 1, b), w2 = dflash_vk_view(rank, vocab, 9, 0.5, b),
		bias = dflash_vk_view(vocab, 1, 10, 0.3), joint = dflash_vk_view(2*(rank+width), 3*rank, 11, 0.2, b),
		joint_bias = dflash_vk_view(3*rank, 1, 12, 0.2),
	}
}

@(test)
dflash_vk_rejects_unsupported_geometry :: proc(t: ^testing.T) {
	weights := dflash_vk_fixture(false)
	// Rejected before the device is touched, so an uninitialized context is enough.
	ctx: vk.Compute_Context
	engine: DFlash_Vk_Engine
	for change in ([?]struct {field: ^int, value: int}{
		{&weights.dim, 256}, {&weights.width, 66}, {&weights.rank, 40},
	}) {
		before := change.field^
		change.field^ = change.value
		_, err := dflash_vk_init(&engine, &ctx, &weights, nil, 16)
		testing.expectf(t, err == .Device_Unsupported, "%d accepted (%v)", change.value, err)
		change.field^ = before
	}
	for capacity in ([?]int{0, weights.context_length+1}) {
		_, err := dflash_vk_init(&engine, &ctx, &weights, nil, capacity)
		testing.expect_value(t, err, vk.Vk_Error.Device_Unsupported)
	}
	_, err := dflash_vk_init(&engine, nil, &weights, nil, 16)
	testing.expect_value(t, err, vk.Vk_Error.Device_Unsupported)
}

// dflash_vk_round drafts from `anchor` at `position` on the CPU reference and
// on the GPU and compares the output-normed block rows, the LM head rows of
// the sampled mask rows (the anchor row is skipped) and, when `exact_tokens`,
// the drafted tokens. A three-token GPU draft must be the prefix of the full
// one.
@(private)
dflash_vk_round :: proc(t: ^testing.T, state: ^DFlash_State, engine: ^DFlash_Vk_Engine, anchor: i32, position: int,
	tolerance: f32, exact_tokens: bool) -> bool {
	weights := state.weights
	width, vocab :: DFLASH_VK_TEST_WIDTH, DFLASH_VK_TEST_VOCAB
	expected: [DFLASH_BLOCK-1]i32
	if !testing.expect(t, dflash_draft(state, anchor, position, expected[:])) {
		return false
	}
	actual: [DFLASH_BLOCK-1]i32
	if !testing.expect_value(t, dflash_vk_draft(engine, anchor, position, actual[:]), vk.Vk_Error.None) {
		return false
	}
	rows: [DFLASH_BLOCK*width]f32
	if !testing.expect_value(t, vk.download_bytes(engine.ctx, engine.normed, slice.to_bytes(rows[:])), vk.Vk_Error.None) {
		return false
	}
	worst: f32
	for value, index in rows {
		worst = max(worst, math.abs(value-state.block[index]))
	}
	ok := testing.expectf(t, worst < tolerance, "position %d: block rows differ by %v", position, worst)
	// engine.logits row r is the LM head of block row r+1.
	logits: [(DFLASH_BLOCK-1)*vocab]f32
	if !testing.expect_value(t, vk.download_bytes(engine.ctx, engine.logits, slice.to_bytes(logits[:])), vk.Vk_Error.None) {
		return false
	}
	worst = 0
	for row in 0..<DFLASH_BLOCK-1 {
		dflash_project(state, state.logits, weights.output, state.block[(row+1)*width:][:width])
		for value, index in state.logits {
			worst = max(worst, math.abs(logits[row*vocab+index]-value))
		}
	}
	ok &= testing.expectf(t, worst < 8*tolerance, "position %d: LM head rows differ by %v", position, worst)
	for token in actual {
		ok &= testing.expect(t, token >= 0 && int(token) < weights.vocab)
	}
	if exact_tokens {
		ok &= testing.expectf(t, actual == expected, "position %d: drafted %v, want %v", position, actual, expected)
	}
	short: [3]i32
	if !testing.expect_value(t, dflash_vk_draft(engine, anchor, position, short[:]), vk.Vk_Error.None) {
		return false
	}
	ok &= testing.expectf(t, slice.equal(short[:], actual[:3]), "position %d: short draft %v, full %v", position, short, actual)
	return ok
}

// dflash_vk_trunk is the smallest trunk state a DFlash_State accepts.
@(private)
dflash_vk_trunk :: proc() -> Inkling2_State {
	return {
		tokens = make([]i32, DFLASH_VK_TEST_CAPACITY, context.temp_allocator),
		cur = make([]f32, DFLASH_VK_TEST_WIDTH, context.temp_allocator),
		logits = make([]f32, DFLASH_VK_TEST_VOCAB, context.temp_allocator),
	}
}

// dflash_vk_feed fills the taps of `position` with deterministic rows, writes
// them to `rows` (taps blocks of `count` rows, as the trunk's capture buffer)
// and injects them into the CPU draft.
@(private)
dflash_vk_feed :: proc(state: ^DFlash_State, rows: []f32, position, first, count: int) {
	width :: DFLASH_VK_TEST_WIDTH
	for tap in 0..<DFLASH_VK_TEST_TAPS {
		feature := state.features[tap*width:][:width]
		for &value, channel in feature {
			value = dflash_vk_value(1000+tap, position*width+channel, 2)
		}
		if len(rows) > 0 {
			copy(rows[(tap*count+position-first)*width:][:width], feature)
		}
	}
	dflash_inject(state, position)
}

// A capped draft is the prefix of the full block's draft on the CPU: the block
// pass runs whole, only the sampled rows shrink. No device needed.
@(test)
dflash_draft_steps_prefix :: proc(t: ^testing.T) {
	weights := dflash_vk_fixture(false)
	trunk := dflash_vk_trunk()
	testing.expect_value(t, tensor.thread_pool_init(&trunk.pool, 1), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&trunk.pool)
	state: DFlash_State
	if !testing.expect(t, dflash_state_init(&state, &weights, &trunk)) {
		return
	}
	defer dflash_state_destroy(&state)
	for position in 0..<21 {
		dflash_vk_feed(&state, nil, position, position, 1)
	}
	for position in ([?]int{21, 12}) {
		full: [DFLASH_BLOCK-1]i32
		if !testing.expect(t, dflash_draft(&state, 5, position, full[:])) {
			return
		}
		for token in full {
			testing.expect(t, token >= 0 && int(token) < weights.vocab)
		}
		for steps in 1..<DFLASH_BLOCK-1 {
			short: [DFLASH_BLOCK-1]i32
			if !testing.expect(t, dflash_draft(&state, 5, position, short[:steps])) {
				return
			}
			testing.expectf(t, slice.equal(short[:steps], full[:steps]), "position %d, %d steps: drafted %v, full %v",
				position, steps, short[:steps], full)
		}
	}
	out: [DFLASH_BLOCK]i32
	testing.expect(t, !dflash_draft(&state, 5, 12, out[:0]))
	testing.expect(t, !dflash_draft(&state, 5, 12, out[:]))
	testing.expect(t, !dflash_draft(&state, 5, 0, out[:3]))
	testing.expect(t, !dflash_draft(&state, i32(weights.vocab), 12, out[:3]))
}

@(private)
dflash_vk_parity :: proc(t: ^testing.T, ctx: ^vk.Compute_Context, quantized: bool) {
	weights := dflash_vk_fixture(quantized)
	width, taps :: DFLASH_VK_TEST_WIDTH, DFLASH_VK_TEST_TAPS
	trunk := dflash_vk_trunk()
	testing.expect_value(t, tensor.thread_pool_init(&trunk.pool, 1), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&trunk.pool)
	state: DFlash_State
	if !testing.expect(t, dflash_state_init(&state, &weights, &trunk)) {
		return
	}
	defer dflash_state_destroy(&state)
	engine: DFlash_Vk_Engine
	vram, err := dflash_vk_init(&engine, ctx, &weights, nil, DFLASH_VK_TEST_CAPACITY)
	if !testing.expectf(t, err == .None, "DFlash Vulkan setup failed (%v)", err) {
		return
	}
	defer dflash_vk_destroy(&engine)
	testing.expect(t, vram > 0 && vram == engine.vram_bytes)
	// Sliding-window layers keep a ring of next_power_of_two(4+256) rows;
	// the full layer keeps capacity+block rows.
	testing.expect(t, engine.caches[0].rows == 512 && engine.caches[0].mask == 511)
	testing.expect(t, engine.caches[1].rows == DFLASH_VK_TEST_CAPACITY+DFLASH_BLOCK && engine.caches[1].mask == 0)
	taps_buffer, buffer_err := vk.create_buffer(ctx, u64(4*taps*DFLASH_VK_CHUNK*width), .Device_Mapped)
	if !testing.expect_value(t, buffer_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(ctx, &taps_buffer)
	// inject feeds positions first ..< first+count to both drafts.
	inject :: proc(t: ^testing.T, state: ^DFlash_State, engine: ^DFlash_Vk_Engine, buffer: ^vk.Buffer, first, count: int) -> bool {
		width :: DFLASH_VK_TEST_WIDTH
		rows := slice.from_ptr((^f32)(buffer.mapped), DFLASH_VK_TEST_TAPS*count*width)
		for position in first..<first+count {
			dflash_vk_feed(state, rows, position, first, count)
		}
		return testing.expect_value(t, dflash_vk_inject(engine, buffer, first, count), vk.Vk_Error.None)
	}
	tolerance: f32 = quantized ? 8e-2 : 2e-2
	exact := !quantized
	if !inject(t, &state, &engine, &taps_buffer, 0, 11) {
		return
	}
	if !inject(t, &state, &engine, &taps_buffer, 11, 1) || !dflash_vk_round(t, &state, &engine, 5, 12, tolerance, exact) {
		return
	}
	// Accept three tokens: their context rows replace the block's rows.
	if !inject(t, &state, &engine, &taps_buffer, 12, 3) || !dflash_vk_round(t, &state, &engine, 7, 15, tolerance, exact) {
		return
	}
	// A run past the window of the sliding layers, one position per inject.
	for position in 15..<21 {
		if !inject(t, &state, &engine, &taps_buffer, position, 1) {
			return
		}
	}
	if !dflash_vk_round(t, &state, &engine, 11, 21, tolerance, exact) {
		return
	}
	testing.expect_value(t, dflash_vk_reset(&engine), vk.Vk_Error.None)
}

// dflash_vk_cpu_parity runs the Vulkan DFlash draft against the CPU reference
// (dflash_forward.odin) on F32 and Q8_0 fixtures. It skips without a device.
@(test)
dflash_vk_cpu_parity :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	err := vk.vk_init(&ctx)
	if err == .Loader_Unavailable || err == .Instance_Create_Failed || err == .No_Physical_Device || err == .Device_Unsupported {
		fmt.printfln("skipping DFlash Vulkan parity, device unavailable (%v)", err)
		return
	}
	if !testing.expect_value(t, err, vk.Vk_Error.None) {
		return
	}
	defer vk.vk_destroy(&ctx)
	for quantized in ([2]bool{false, true}) {
		dflash_vk_parity(t, &ctx, quantized)
	}
}
