package vk

import "../quant"
import "../tracy"
import "vendor:vulkan"

FITQ_DENSE_INPUT_SHADER :: "fitq_dense_input.spv"
FITQ_DENSE_ROTATE_SHADER :: "fitq_dense_rotate.spv"
FITQ_DENSE_UNROTATE_SHADER :: "fitq_dense_unrotate.spv"
FITQ_DENSE_PLAIN8_SHADER :: "fitq_gemv_plain8.spv"
FITQ_DENSE_PLAIN8_SMALL_SHADER :: "fitq_gemv_plain8_small.spv"

FITQ_DENSE_BLOCK :: 128
// FITQ_DENSE_MAX_WINDOW is the largest number of rows of one mixer. The down and up
// passes have a shader for each count: five rows of the up pass use 25 of the 32 KiB of
// shared memory.
FITQ_DENSE_MAX_WINDOW :: 5

@(rodata, private)
fitq_dense_hc_down_shaders := [FITQ_DENSE_MAX_WINDOW]string{
	"fitq_hc_down.spv", "fitq_hc_down_m2.spv", "fitq_hc_down_m3.spv", "fitq_hc_down_m4.spv", "fitq_hc_down_m5.spv",
}
@(rodata, private)
fitq_dense_hc_up_shaders := [FITQ_DENSE_MAX_WINDOW]string{
	"fitq_hc_up.spv", "fitq_hc_up_m2.spv", "fitq_hc_up_m3.spv", "fitq_hc_up_m4.spv", "fitq_hc_up_m5.spv",
}

Fitq_Dense_Input_Params :: struct #packed {
	k:           u32,
	rows:        u32,
	perm_heads:  u32,
	perm_stride: u32,
	perm_start:  u32,
	reserved:    u32,
}

#assert(size_of(Fitq_Dense_Input_Params) == 24)

Fitq_Dense_Plain8_Params :: struct #packed {
	n:          u32,
	k:          u32,
	out_offset: u32,
	lanes_log2: u32,
}

#assert(size_of(Fitq_Dense_Plain8_Params) == 16)

Fitq_Dense_HC_Down_Params :: struct #packed {
	width:    u32,
	low_rank: u32,
	inject:   u32,
	eps:      f32,
	rotated:  u32,
}

#assert(size_of(Fitq_Dense_HC_Down_Params) == 20)

Fitq_Dense_HC_Up_Params :: struct #packed {
	width:       u32,
	low_rank:    u32,
	inv_streams: f32,
	inject:      u32,
	quantize:    u32,
	tokens:      u32,
}

#assert(size_of(Fitq_Dense_HC_Up_Params) == 24)

Fitq_Dense_Matrix :: struct {
	code:    quant.Fitq_Code,
	n:       int,
	k:       int,
	unit:    f32,
	centre:  f32,
	streams: Buffer_Range,
	s_row:   Buffer_Range,
}

Fitq_Dense_Projection :: struct {
	mat:       Fitq_Dense_Matrix,
	plain8:    bool,
	weights:   Buffer_Range,
	scales:    Buffer_Range,
	raw:       Buffer_Range,
	out:       Buffer_Range, // nil buffer: the output stays in `raw`, rotated
	out_signs: Buffer_Range,
	scale:     f32,
}

Fitq_Dense_HC_Params :: struct {
	tokens:         int, // rows of each activation, one after the other; 0 is 1
	streams:        int,
	width:          int,
	low_rank:       int,
	eps:            f32,
	residual:       Buffer_Range,
	norm_weight:    Buffer_Range,
	block_inject:   Buffer_Range,
	down_weights:   Buffer_Range,
	down_scales:    Buffer_Range,
	down_in_signs:  Buffer_Range,
	down_out_signs: Buffer_Range,
	up_weights:     Buffer_Range,
	up_scales:      Buffer_Range,
	up_in_signs:    Buffer_Range,
	up_out_signs:   Buffer_Range,
	injected:       Buffer_Range, // scratch, the size of `residual`
	down_partials:  Buffer_Range, // scratch, `fitq_dense_hc_partial_words` for each row
	mixed_out:      Buffer_Range,
	inject_logits:  Buffer_Range,
	// The output of the block before. When set, the mixer first adds it to each stream
	// of `residual`, with the gates that `inject_logits` has from the last mixer.
	block_output:   Buffer_Range,
	// The output signs of `block_output`, when it still has its output rotation.
	block_signs:    Buffer_Range,
	// The input signs of the projections that read `mixed_out`. When set, the mixer also
	// writes their rotated and quantized input.
	next_signs:     Buffer_Range,
	a_q:            Buffer_Range,
	a_scales:       Buffer_Range,
	a_sums:         Buffer_Range,
	stage:          u32,
}

Fitq_Dense_GDN_In_Params :: struct {
	width:        int,
	qk_dim:       int,
	v_dim:        int,
	num_k_heads:  int,
	v_per_k:      int,
	head_dim:     int,
	x:            Buffer_Range,
	in_signs:     Buffer_Range,
	a_q:          Buffer_Range,
	a_scales:     Buffer_Range,
	a_sums:       Buffer_Range,
	qkv:          Fitq_Dense_Projection,
	z:            Fitq_Dense_Projection,
}

Fitq_Dense_GDN_Out_Params :: struct {
	width:       int,
	v_dim:       int,
	num_k_heads: int,
	v_per_k:     int,
	head_dim:    int,
	x:           Buffer_Range,
	in_signs:    Buffer_Range,
	a_q:         Buffer_Range,
	a_scales:    Buffer_Range,
	a_sums:      Buffer_Range,
	proj:        Fitq_Dense_Projection,
}

Fitq_Dense_Attention_In_Params :: struct {
	width:       int,
	x:           Buffer_Range,
	in_signs:    Buffer_Range,
	a_q:         Buffer_Range,
	a_scales:    Buffer_Range,
	a_sums:      Buffer_Range,
	projections: []Fitq_Dense_Projection,
}

Fitq_Dense_Attention_Out_Params :: struct {
	input_dim: int,
	x:         Buffer_Range,
	in_signs:  Buffer_Range,
	a_q:       Buffer_Range,
	a_scales:  Buffer_Range,
	a_sums:    Buffer_Range,
	x_rot:     Buffer_Range,
	proj:      Fitq_Dense_Projection,
}

Fitq_Dense_Head_Params :: struct {
	width:      int,
	x:          Buffer_Range,
	in_signs:   Buffer_Range,
	a_q:        Buffer_Range,
	a_scales:   Buffer_Range,
	a_sums:     Buffer_Range,
	proj:       Fitq_Dense_Matrix,
	out:        Buffer_Range,
	// Optional tile-indexed shortlist (when `tile_count > 0`, computes only
	// the 16-row tiles named in `tile_ids[:tile_count]`).
	tile_ids:   Buffer_Range,
	tile_count: int,
}

@(private)
Fitq_Dense_Slot :: enum {
	Input,
	Rotate,
	Unrotate,
	Plain8,
	Plain8Small,
	HC_Down, // one slot for each window size
	HC_Down_M2,
	HC_Down_M3,
	HC_Down_M4,
	HC_Down_M5,
	HC_Up,
	HC_Up_M2,
	HC_Up_M3,
	HC_Up_M4,
	HC_Up_M5,
}

Fitq_Dense_Runtime :: struct {
	ctx:       ^Compute_Context,
	fitq:      Fitq_Runtime,
	pipelines: [Fitq_Dense_Slot]Compute_Pipeline,
	ok:        [Fitq_Dense_Slot]bool,
}

fitq_dense_runtime_init :: proc(rt: ^Fitq_Dense_Runtime, ctx: ^Compute_Context) {
	rt^ = {}
	rt.ctx = ctx
	fitq_runtime_init(&rt.fitq, ctx)
}

// fitq_dense_runtime_warm creates the dense and packed pipelines this runtime
// can use, so their shaders compile at load and not in the first decode step.
fitq_dense_runtime_warm :: proc(rt: ^Fitq_Dense_Runtime) {
	if rt == nil || rt.ctx == nil {
		return
	}
	fitq_runtime_warm(&rt.fitq)
	_, _ = fitq_dense_ensure(rt, .Input, FITQ_DENSE_INPUT_SHADER, 5, u32(size_of(Fitq_Dense_Input_Params)))
	_, _ = fitq_dense_ensure(rt, .Rotate, FITQ_DENSE_ROTATE_SHADER, 3, u32(size_of(Fitq_Dense_Input_Params)))
	_, _ = fitq_dense_ensure(rt, .Unrotate, FITQ_DENSE_UNROTATE_SHADER, 3, u32(size_of(Fitq_Unrotate_M_Params)))
	_, _ = fitq_dense_ensure(rt, .Plain8, FITQ_DENSE_PLAIN8_SHADER, 4, u32(size_of(Fitq_Dense_Plain8_Params)))
	_, _ = fitq_dense_ensure(rt, .Plain8Small, FITQ_DENSE_PLAIN8_SMALL_SHADER, 4, u32(size_of(Fitq_Dense_Plain8_Params)))
	for tokens in 1 ..= FITQ_DENSE_MAX_WINDOW {
		_, _ = fitq_dense_ensure(
			rt, Fitq_Dense_Slot(int(Fitq_Dense_Slot.HC_Down)+tokens-1), fitq_dense_hc_down_shaders[tokens-1],
			11, u32(size_of(Fitq_Dense_HC_Down_Params)),
		)
		_, _ = fitq_dense_ensure(
			rt, Fitq_Dense_Slot(int(Fitq_Dense_Slot.HC_Up)+tokens-1), fitq_dense_hc_up_shaders[tokens-1],
			15, u32(size_of(Fitq_Dense_HC_Up_Params)),
		)
	}
}

fitq_dense_runtime_destroy :: proc(rt: ^Fitq_Dense_Runtime, ctx: ^Compute_Context) {
	if rt == nil {
		return
	}
	for slot in Fitq_Dense_Slot {
		if rt.ok[slot] {
			destroy_compute_pipeline(ctx, &rt.pipelines[slot])
			rt.ok[slot] = false
		}
	}
	fitq_runtime_destroy(&rt.fitq, ctx)
	rt^ = {}
}

@(private)
fitq_dense_ensure :: proc(
	rt: ^Fitq_Dense_Runtime,
	slot: Fitq_Dense_Slot,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if rt.ok[slot] {
		return &rt.pipelines[slot], .None
	}
	shader := load_shader(shader_name, ctx = rt.ctx) or_return
	defer destroy_shader(&shader)
	p := create_compute_pipeline(rt.ctx, shader, bindings, push_size, push_descriptors = true) or_return
	if !p.push_descriptors {
		destroy_compute_pipeline(rt.ctx, &p)
		return nil, .Device_Unsupported
	}
	rt.pipelines[slot] = p
	rt.ok[slot] = true
	return &rt.pipelines[slot], .None
}

@(private)
fitq_dense_flush_barriers :: proc(command: ^Command, barriers: []vulkan.BufferMemoryBarrier) {
	if len(barriers) == 0 {
		return
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER}, {.COMPUTE_SHADER},
		{}, 0, nil, u32(len(barriers)), raw_data(barriers), 0, nil,
	)
}

@(private)
fitq_dense_barrier_ranges :: proc(command: ^Command, ranges: []Buffer_Range) {
	barriers: [16]vulkan.BufferMemoryBarrier
	count := 0
	for range in ranges {
		if range.buffer == nil || range.buffer.handle == 0 {
			continue
		}
		size := range.size
		if size == 0 {
			size = range.buffer.size - range.offset
		}
		barriers[count] = vulkan.BufferMemoryBarrier {
			sType               = .BUFFER_MEMORY_BARRIER,
			srcAccessMask       = {.SHADER_WRITE},
			dstAccessMask       = {.SHADER_READ, .SHADER_WRITE},
			srcQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
			buffer              = range.buffer.handle,
			offset              = vulkan.DeviceSize(range.buffer.base + range.offset),
			size                = vulkan.DeviceSize(size),
		}
		count += 1
		if count == len(barriers) {
			fitq_dense_flush_barriers(command, barriers[:count])
			count = 0
		}
	}
	fitq_dense_flush_barriers(command, barriers[:count])
}

@(private)
fitq_dense_plain8_lanes_log2 :: proc(k: int) -> (lanes_log2: u32) {
	units := k / 32
	lanes_log2 = 6
	for {
		lanes := 1 << lanes_log2
		units_per_lane := (units + lanes - 1) / lanes
		used := units_per_lane * lanes
		if (used - units) * 8 <= used || lanes_log2 == 0 {
			break
		}
		lanes_log2 -= 1
	}
	return lanes_log2
}

@(private)
fitq_dense_plain8 :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	weights_range, row_scales_range, x_range, out_range: Buffer_Range,
	n, k, out_offset: int,
) -> Vk_Error {
	ensure(n > 0 && k > 0 && k % 32 == 0 && out_offset >= 0, "invalid plain8 GEMV shape")
	lanes_log2 := fitq_dense_plain8_lanes_log2(k)
	small := lanes_log2 <= 3 && k % 128 == 0
	slot := Fitq_Dense_Slot.Plain8
	shader := FITQ_DENSE_PLAIN8_SHADER
	rows_per_wg := 4
	if small {
		slot = .Plain8Small
		shader = FITQ_DENSE_PLAIN8_SMALL_SHADER
		rows_per_wg = 32
	}
	pipeline, err := fitq_dense_ensure(
		rt, slot, shader, 4, u32(size_of(Fitq_Dense_Plain8_Params)),
	)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [4]Buffer_Range{weights_range, row_scales_range, x_range, out_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Dense_Plain8_Params {
		n          = u32(n),
		k          = u32(k),
		out_offset = u32(out_offset),
		lanes_log2 = lanes_log2,
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32((n + rows_per_wg - 1) / rows_per_wg))
	return .None
}

@(private)
fitq_dense_input :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	x_range, signs_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, rows, perm_heads, perm_stride, perm_start: int,
) -> Vk_Error {
	ensure(k > 0 && rows > 0 && k % FITQ_DENSE_BLOCK == 0, "invalid dense rotation shape")
	if perm_heads > 0 {
		ensure(
			perm_stride > 0 &&
			perm_start >= 0 && perm_start < k / FITQ_DENSE_BLOCK &&
			perm_start + perm_heads * perm_stride == k / FITQ_DENSE_BLOCK,
			"invalid dense rotation permutation",
		)
	}
	pipeline, err := fitq_dense_ensure(
		rt, .Input, FITQ_DENSE_INPUT_SHADER, 5, u32(size_of(Fitq_Dense_Input_Params)),
	)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [5]Buffer_Range{x_range, signs_range, a_q_range, a_scales_range, a_sums_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Dense_Input_Params {
		k           = u32(k),
		rows        = u32(rows),
		perm_heads  = u32(perm_heads),
		perm_stride = u32(perm_stride),
		perm_start  = u32(perm_start),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32((k + 255) / 256), u32(rows), 1)
	return .None
}

@(private)
fitq_dense_rotate :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	x_range, signs_range, out_range: Buffer_Range,
	k, rows, perm_heads, perm_stride, perm_start: int,
) -> Vk_Error {
	ensure(k > 0 && rows > 0 && k % FITQ_DENSE_BLOCK == 0, "invalid dense FP32 rotation shape")
	if perm_heads > 0 {
		ensure(
			perm_stride > 0 &&
			perm_start >= 0 && perm_start < k / FITQ_DENSE_BLOCK &&
			perm_start + perm_heads * perm_stride == k / FITQ_DENSE_BLOCK,
			"invalid dense FP32 rotation permutation",
		)
	}
	pipeline, err := fitq_dense_ensure(
		rt, .Rotate, FITQ_DENSE_ROTATE_SHADER, 3, u32(size_of(Fitq_Dense_Input_Params)),
	)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [3]Buffer_Range{x_range, signs_range, out_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Dense_Input_Params {
		k           = u32(k),
		rows        = u32(rows),
		perm_heads  = u32(perm_heads),
		perm_stride = u32(perm_stride),
		perm_start  = u32(perm_start),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(k / FITQ_DENSE_BLOCK), u32(rows), 1)
	return .None
}

@(private)
fitq_dense_unrotate :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	input_range, signs_range, output_range: Buffer_Range,
	rows: int,
	scale: f32,
	add: bool,
	perm_heads, perm_stride, perm_start: int,
) -> Vk_Error {
	ensure(rows > 0 && rows % FITQ_DENSE_BLOCK == 0, "invalid dense unrotation shape")
	if perm_heads > 0 {
		ensure(
			perm_stride > 0 &&
			perm_start >= 0 && perm_start < rows / FITQ_DENSE_BLOCK &&
			perm_start + perm_heads * perm_stride == rows / FITQ_DENSE_BLOCK,
			"invalid dense unrotation permutation",
		)
	}
	pipeline, err := fitq_dense_ensure(
		rt, .Unrotate, FITQ_DENSE_UNROTATE_SHADER, 3, u32(size_of(Fitq_Unrotate_M_Params)),
	)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [3]Buffer_Range{input_range, signs_range, output_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Unrotate_M_Params {
		width       = u32(rows),
		num_rows    = 1,
		scale       = scale,
		mode        = add ? u32(1) : u32(0),
		perm_heads  = u32(perm_heads),
		perm_stride = u32(perm_stride),
		perm_start  = u32(perm_start),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32((rows + 255) / 256))
	return .None
}

@(private)
fitq_dense_packed_gemv :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	mat: Fitq_Dense_Matrix,
	a_q_range, a_scales_range, a_sums_range, out_range: Buffer_Range,
) -> Vk_Error {
	ensure(
		mat.n > 0 && mat.k > 0 &&
		mat.n % quant.FITQ_TILE_SIDE == 0 &&
		mat.k % FITQ_DENSE_BLOCK == 0,
		"invalid dense packed projection shape",
	)
	return cmd_fitq_gemv_a8(
		command, &rt.fitq, mat.code,
		mat.streams, mat.s_row, a_q_range, a_scales_range, a_sums_range, out_range,
		mat.n, mat.k, FITQ_DENSE_BLOCK, 0, mat.unit, mat.centre,
	)
}

// cmd_fitq_dense_unrotate removes the output rotation of one projection of `rows` values.
cmd_fitq_dense_unrotate :: proc(command: ^Command, rt: ^Fitq_Dense_Runtime, raw, signs, out: Buffer_Range, rows: int) -> Vk_Error {
	return fitq_dense_unrotate(command, rt, raw, signs, out, rows, 1, false, 0, 0, 0)
}

// cmd_fitq_dense_input rotates and quantizes `rows` activations of `k` values. With
// `perm_heads` it also puts the V heads in the order of the checkpoint.
cmd_fitq_dense_input :: proc(
	command: ^Command, rt: ^Fitq_Dense_Runtime, x, signs, a_q, a_scales, a_sums: Buffer_Range,
	k, rows: int, perm_heads := 0, perm_stride := 0,
) -> Vk_Error {
	return fitq_dense_input(command, rt, x, signs, a_q, a_scales, a_sums, k, rows, perm_heads, perm_stride, 0)
}

// fitq_dense_hc_partial_words is `hc_partial_words` of `fitq_dense_common.bento`: the size
// of `down_partials` for one row.
fitq_dense_hc_partial_words :: proc "contextless" (low_rank: int) -> int {
	return (low_rank + 9) * 4
}

// The trace bytes of the two HC passes: each buffer region that the shader reads
// or writes, once for each token row. The weights are Plain8, with one f32 scale
// for each row. The down pass reads the block inject rows for the last workgroup
// row of the projection.
@(private, disabled = !tracy.ENABLED)
fitq_dense_hc_trace_down :: proc(command: ^Command, p: Fitq_Dense_HC_Params, tokens: int, inject, rotated: bool) {
	width, hidden, low_rank, rows := u64(p.width), u64(p.streams) * u64(p.width), u64(p.low_rank), u64(tokens)
	bytes :=
		low_rank * hidden + low_rank * 4 + // weights, scales
		rows * hidden * 4 + // residual
		hidden * 2 + hidden / 8 + // norm, input signs
		u64(p.streams) * hidden * 2 + // block inject
		rows * u64(p.streams) * 4 + // inject logits
		rows * hidden * 4 + // injected write
		rows * u64(fitq_dense_hc_partial_words(p.low_rank)) * 4 // partials write
	if inject { bytes += rows * width * 4 }
	if rotated { bytes += width / 8 }
	cmd_describe_dispatch(command, u32(p.low_rank), u32(hidden), u32(tokens), bytes)
}

@(private, disabled = !tracy.ENABLED)
fitq_dense_hc_trace_up :: proc(command: ^Command, p: Fitq_Dense_HC_Params, tokens: int, inject, quantize: bool) {
	width, hidden, low_rank, rows := u64(p.width), u64(p.streams) * u64(p.width), u64(p.low_rank), u64(tokens)
	blocks := width / FITQ_DENSE_BLOCK
	bytes :=
		low_rank * hidden + hidden * 4 + // weights, scales
		rows * u64(fitq_dense_hc_partial_words(p.low_rank)) * 4 + // partials
		low_rank / 8 * 2 + hidden / 8 + // down output signs, up input and output signs
		hidden * 2 + // norm
		rows * hidden * 4 * 2 + // injected read and write
		rows * width * 4 + rows * u64(p.streams) * 4 // mixed output, inject logits
	if inject { bytes += rows * hidden * 4 }
	if quantize {
		bytes += width / 8 + rows * width + rows * blocks * 4 * 2 // next signs, a_q, a_scales, a_sums
	}
	cmd_describe_dispatch(command, u32(hidden), u32(p.low_rank), u32(tokens), bytes)
}

// cmd_fitq_dense_hc records one hyper-connection mixer in two dispatches. The down pass
// injects, normalizes and rotates the residual while it projects it. The up pass gates
// and mixes the streams, and stores the injected residual and the new inject logits.
cmd_fitq_dense_hc :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_HC_Params,
) -> Vk_Error {
	ensure(
		p.streams == 4 && p.width > 0 && p.width <= 2048 && p.width % FITQ_DENSE_BLOCK == 0 &&
		(p.low_rank == 128 || p.low_rank == 256),
		"invalid FITQ dense HC shape",
	)
	tokens := max(p.tokens, 1)
	ensure(tokens <= FITQ_DENSE_MAX_WINDOW, "too many rows for the FITQ dense HC mixer")
	inject := p.block_output.buffer != nil
	rotated := p.block_signs.buffer != nil
	quantize := p.next_signs.buffer != nil

	down_params := Fitq_Dense_HC_Down_Params {
		width    = u32(p.width),
		low_rank = u32(p.low_rank),
		inject   = u32(inject),
		eps      = p.eps,
		rotated  = u32(rotated),
	}
	down_pipe := fitq_dense_ensure(
		rt, Fitq_Dense_Slot(int(Fitq_Dense_Slot.HC_Down) + tokens - 1), fitq_dense_hc_down_shaders[tokens-1], 11, u32(size_of(Fitq_Dense_HC_Down_Params)),
	) or_return
	cmd_bind_pipeline(command, down_pipe)
	down_ranges := [11]Buffer_Range {
		p.residual, p.norm_weight, p.down_in_signs, p.down_weights, p.down_scales, p.block_inject,
		p.block_output if inject else p.residual,
		p.inject_logits,
		p.block_signs if rotated else p.down_in_signs,
		p.injected,
		p.down_partials,
	}
	cmd_push_descriptor_ranges(command, down_pipe, down_ranges[:]) or_return
	cmd_push_constants(command, down_pipe, &down_params, size_of(down_params))
	fitq_dense_hc_trace_down(command, p, tokens, inject, rotated)
	cmd_dispatch(command, u32(p.streams), u32(p.low_rank / 16 + 1))
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.injected, p.down_partials})
	if p.stage == 1 { return .None }

	up_params := Fitq_Dense_HC_Up_Params {
		width       = u32(p.width),
		low_rank    = u32(p.low_rank),
		inv_streams = 1.0 / f32(p.streams),
		inject      = u32(inject),
		quantize    = u32(quantize),
		tokens      = u32(tokens),
	}
	blocks := p.width / FITQ_DENSE_BLOCK
	up_pipe := fitq_dense_ensure(
		rt, Fitq_Dense_Slot(int(Fitq_Dense_Slot.HC_Up) + tokens - 1), fitq_dense_hc_up_shaders[tokens-1], 15, u32(size_of(Fitq_Dense_HC_Up_Params)),
	) or_return
	cmd_bind_pipeline(command, up_pipe)
	up_ranges := [15]Buffer_Range {
		p.down_partials, p.down_out_signs, p.up_in_signs,
		p.up_weights, p.up_scales, p.up_out_signs, p.norm_weight,
		p.injected, p.residual,
		p.mixed_out, p.inject_logits,
		p.next_signs if quantize else p.up_out_signs,
		p.a_q if quantize else p.mixed_out,
		p.a_scales if quantize else p.mixed_out,
		p.a_sums if quantize else p.mixed_out,
	}
	cmd_push_descriptor_ranges(command, up_pipe, up_ranges[:]) or_return
	cmd_push_constants(command, up_pipe, &up_params, size_of(up_params))
	fitq_dense_hc_trace_up(command, p, tokens, inject, quantize)
	cmd_dispatch(command, u32(p.streams * blocks))
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.residual, p.mixed_out, p.inject_logits, p.a_q, p.a_scales, p.a_sums})
	return .None
}

cmd_fitq_dense_gdn_in :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_GDN_In_Params,
) -> Vk_Error {
	ensure(
		p.width > 0 && p.width % FITQ_DENSE_BLOCK == 0 &&
		p.head_dim == FITQ_DENSE_BLOCK &&
		p.num_k_heads > 0 && p.v_per_k > 0 &&
		p.qk_dim == p.num_k_heads * p.head_dim &&
		p.v_dim == p.num_k_heads * p.v_per_k * p.head_dim &&
		p.qkv.mat.k == p.width && p.qkv.mat.n == 2 * p.qk_dim + p.v_dim &&
		p.z.mat.k == p.width && p.z.mat.n == p.v_dim,
		"invalid FITQ dense GDN input shape",
	)
	if p.x.buffer != nil { // else the mixer already made the quantized input
		if err := fitq_dense_input(
			command, rt, p.x, p.in_signs, p.a_q, p.a_scales, p.a_sums,
			p.width, 1, 0, 0, 0,
		); err != .None {
			return err
		}
		fitq_dense_barrier_ranges(command, []Buffer_Range{p.a_q, p.a_scales, p.a_sums})
	}
	if err := fitq_dense_packed_gemv(
		command, rt, p.qkv.mat, p.a_q, p.a_scales, p.a_sums, p.qkv.raw,
	); err != .None {
		return err
	}
	if err := fitq_dense_packed_gemv(
		command, rt, p.z.mat, p.a_q, p.a_scales, p.a_sums, p.z.raw,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.qkv.raw, p.z.raw})
	if err := fitq_dense_unrotate(
		command, rt, p.qkv.raw, p.qkv.out_signs, p.qkv.out, p.qkv.mat.n,
		p.qkv.scale, false, p.num_k_heads, p.v_per_k, (2 * p.qk_dim) / FITQ_DENSE_BLOCK,
	); err != .None {
		return err
	}
	if err := fitq_dense_unrotate(
		command, rt, p.z.raw, p.z.out_signs, p.z.out, p.z.mat.n,
		p.z.scale, false, p.num_k_heads, p.v_per_k, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.qkv.out, p.z.out})
	return .None
}

cmd_fitq_dense_gdn_out :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_GDN_Out_Params,
) -> Vk_Error {
	ensure(
		p.v_dim > 0 && p.v_dim % FITQ_DENSE_BLOCK == 0 &&
		p.head_dim == FITQ_DENSE_BLOCK &&
		p.num_k_heads > 0 && p.v_per_k > 0 &&
		p.v_dim == p.num_k_heads * p.v_per_k * p.head_dim &&
		p.proj.mat.k == p.v_dim && p.proj.mat.n == p.width,
		"invalid FITQ dense GDN output shape",
	)
	if err := fitq_dense_input(
		command, rt, p.x, p.in_signs, p.a_q, p.a_scales, p.a_sums,
		p.v_dim, 1, p.num_k_heads, p.v_per_k, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.a_q, p.a_scales, p.a_sums})
	if err := fitq_dense_packed_gemv(
		command, rt, p.proj.mat, p.a_q, p.a_scales, p.a_sums, p.proj.raw,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.raw})
	if p.proj.out.buffer == nil { return .None }
	if err := fitq_dense_unrotate(
		command, rt, p.proj.raw, p.proj.out_signs, p.proj.out, p.proj.mat.n,
		p.proj.scale, false, 0, 0, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.out})
	return .None
}

cmd_fitq_dense_attention_in :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_Attention_In_Params,
) -> Vk_Error {
	ensure(
		p.width > 0 && p.width % FITQ_DENSE_BLOCK == 0 &&
		len(p.projections) > 0 && len(p.projections) <= 16,
		"invalid FITQ dense attention input shape",
	)
	for projection in p.projections {
		ensure(
			projection.mat.k == p.width &&
			projection.mat.n > 0 && projection.mat.n % FITQ_DENSE_BLOCK == 0,
			"invalid FITQ dense attention projection shape",
		)
	}
	if p.x.buffer != nil { // else the mixer already made the quantized input
		if err := fitq_dense_input(
			command, rt, p.x, p.in_signs, p.a_q, p.a_scales, p.a_sums,
			p.width, 1, 0, 0, 0,
		); err != .None {
			return err
		}
		fitq_dense_barrier_ranges(command, []Buffer_Range{p.a_q, p.a_scales, p.a_sums})
	}
	for projection in p.projections {
		if err := fitq_dense_packed_gemv(
			command, rt, projection.mat, p.a_q, p.a_scales, p.a_sums, projection.raw,
		); err != .None {
			return err
		}
	}
	raws: [16]Buffer_Range
	outs: [16]Buffer_Range
	for projection, index in p.projections {
		raws[index] = projection.raw
		outs[index] = projection.out
	}
	fitq_dense_barrier_ranges(command, raws[:len(p.projections)])
	for projection in p.projections {
		if err := fitq_dense_unrotate(
			command, rt, projection.raw, projection.out_signs, projection.out,
			projection.mat.n, projection.scale, false, 0, 0, 0,
		); err != .None {
			return err
		}
	}
	fitq_dense_barrier_ranges(command, outs[:len(p.projections)])
	return .None
}

cmd_fitq_dense_attention_out :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_Attention_Out_Params,
) -> Vk_Error {
	ensure(
		p.input_dim > 0 && p.input_dim % FITQ_DENSE_BLOCK == 0 &&
		p.proj.mat.k == p.input_dim &&
		p.proj.mat.n > 0 && p.proj.mat.n % FITQ_DENSE_BLOCK == 0,
		"invalid FITQ dense attention output shape",
	)
	if p.proj.plain8 {
		if err := fitq_dense_rotate(
			command, rt, p.x, p.in_signs, p.x_rot,
			p.input_dim, 1, 0, 0, 0,
		); err != .None {
			return err
		}
		fitq_dense_barrier_ranges(command, []Buffer_Range{p.x_rot})
		if err := fitq_dense_plain8(
			command, rt, p.proj.weights, p.proj.scales, p.x_rot, p.proj.raw,
			p.proj.mat.n, p.proj.mat.k, 0,
		); err != .None {
			return err
		}
		fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.raw})
		if p.proj.out.buffer == nil { return .None }
		if err := fitq_dense_unrotate(
			command, rt, p.proj.raw, p.proj.out_signs, p.proj.out,
			p.proj.mat.n, p.proj.scale, false, 0, 0, 0,
		); err != .None {
			return err
		}
		fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.out})
		return .None
	}
	if err := fitq_dense_input(
		command, rt, p.x, p.in_signs, p.a_q, p.a_scales, p.a_sums,
		p.input_dim, 1, 0, 0, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.a_q, p.a_scales, p.a_sums})
	if err := fitq_dense_packed_gemv(
		command, rt, p.proj.mat, p.a_q, p.a_scales, p.a_sums, p.proj.raw,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.raw})
	if p.proj.out.buffer == nil { return .None }
	if err := fitq_dense_unrotate(
		command, rt, p.proj.raw, p.proj.out_signs, p.proj.out,
		p.proj.mat.n, p.proj.scale, false, 0, 0, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.proj.out})
	return .None
}

cmd_fitq_dense_head :: proc(
	command: ^Command,
	rt: ^Fitq_Dense_Runtime,
	p: Fitq_Dense_Head_Params,
) -> Vk_Error {
	ensure(
		p.width > 0 && p.width % FITQ_DENSE_BLOCK == 0 &&
		p.proj.k == p.width && p.proj.n > 0,
		"invalid FITQ dense head shape",
	)
	if err := fitq_dense_input(
		command, rt, p.x, p.in_signs, p.a_q, p.a_scales, p.a_sums,
		p.width, 1, 0, 0, 0,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.a_q, p.a_scales, p.a_sums})
	if p.tile_count > 0 {
		if err := fitq_runtime_dispatch_gemv_shortlist(
			command, &rt.fitq, p.proj.code,
			p.proj.streams, p.proj.s_row, p.a_q, p.a_scales, p.a_sums, p.out, p.tile_ids,
			p.proj.n, p.proj.k, FITQ_DENSE_BLOCK, 0, p.tile_count, p.proj.unit, p.proj.centre,
		); err != .None {
			return err
		}
	} else if err := fitq_dense_packed_gemv(
		command, rt, p.proj, p.a_q, p.a_scales, p.a_sums, p.out,
	); err != .None {
		return err
	}
	fitq_dense_barrier_ranges(command, []Buffer_Range{p.out})
	return .None
}
