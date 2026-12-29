package model

// Tests for the adaptive Hybrid CPU+Vulkan MoE executor.
//
// Coverage has three layers:
//
//   - Placement logic runs without a device: `qwen4_vk_hybrid_plan_routes` is
//     driven over synthetic residency managers, which is where the eviction and
//     contention cases live.
//   - Synthetic models run the whole executor on the GPU. One geometry is F32 so
//     the GPU result can be compared against `qwen4_forward.odin`'s CPU MoE block
//     at a 1e-4 tolerance; a second geometry is Q4_K/Q6_K so the quantized
//     kernels and the weight tail padding are exercised against a dequantizing
//     reference. The fixtures pin the slab pool to all-VRAM, mixed, all-RAM and
//     one-slot contention so every split path runs.
//   - `test_qwen4_vk_hybrid_full` is opt-in (`TERNSHIFT_TEST_QWEN4_VK_FULL=1`):
//     the observed 35B model runs through the hybrid driver, is compared with
//     the saved c1/c2 logits, and is benchmarked. It must run strictly
//     sequentially (`ODIN_TEST_THREADS=1`, one process at a time): two
//     overlapping 35B runs on the RX 580 starve each other's device heap and
//     invalidate both the VRAM accounting and the timings.
//
// Wave64 is required, so every device test skips cleanly when the GPU, its
// driver or the compiled shaders are missing.

import "core:c"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:sys/posix"
import "core:testing"
import gguf "../gguf"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"

// --- fixture geometry -----------------------------------------------------

// Qwen4_Vk_Hybrid_Shape is the geometry of one synthetic model. Every head and
// block dimension the shared state builder validates is derived from it.
@(private)
Qwen4_Vk_Hybrid_Shape :: struct {
	width:          int,
	streams:        int,
	low_rank:       int,
	heads:          int,
	kv_heads:       int,
	head_dim:       int,
	rope_dim:       int,
	experts:        int,
	top_k:          int,
	ff:             int,
	shared_ff:      int,
	ssm_state:      int,
	v_heads:        int,
	indexer_heads:  int,
	indexer_key:    int,
	vocab:          int,
	seq:            int,
}

// QWEN4_VK_HYBRID_SMALL is the F32 fixture: width and FF are multiples of four,
// which is all the F32 GEMV kernel needs, and the expert count is small enough
// that every placement combination is reachable.
@(private)
QWEN4_VK_HYBRID_SMALL :: Qwen4_Vk_Hybrid_Shape {
	width         = 8,
	streams       = 4,
	low_rank      = 1,
	heads         = 2,
	kv_heads      = 1,
	head_dim      = 4,
	rope_dim      = 4,
	experts       = 4,
	top_k         = 2,
	ff            = 8,
	shared_ff     = 8,
	ssm_state     = 2,
	v_heads       = 4,
	indexer_heads = 2,
	indexer_key   = 8,
	vocab         = 64,
	seq           = 8,
}

// QWEN4_VK_HYBRID_QUANTIZED is the Q4_K/Q6_K fixture. Both K-quant kernels
// address their superblocks through `k >> 8`, so width and FF must be whole
// 256-element blocks.
@(private)
QWEN4_VK_HYBRID_QUANTIZED :: Qwen4_Vk_Hybrid_Shape {
	width         = 256,
	streams       = 4,
	low_rank      = 1,
	heads         = 2,
	kv_heads      = 1,
	head_dim      = 4,
	rope_dim      = 4,
	experts       = 4,
	top_k         = 2,
	ff            = 256,
	shared_ff     = 256,
	ssm_state     = 2,
	v_heads       = 4,
	indexer_heads = 2,
	indexer_key   = 8,
	vocab         = 64,
	seq           = 8,
}

@(private)
Qwen4_Vk_Hybrid_Fixture :: struct {
	shape:    Qwen4_Vk_Hybrid_Shape,
	cfg:      Qwen4_Config,
	weights:  Qwen4_Weights,
	state:    Qwen4_State,
	scratch:  cpu.Scratch,
	pool:     tensor.Thread_Pool,
	payloads: [dynamic][]u8,
	infos:    [dynamic]^gguf.Tensor,
}

@(private)
Qwen4_Vk_Hybrid_Rng :: struct {
	state: u64,
}

@(private)
qwen4_vk_hybrid_rand :: proc(rng: ^Qwen4_Vk_Hybrid_Rng, low, high: f32) -> f32 {
	rng.state += 0x9E3779B97F4A7C15
	z := rng.state
	z = (z ~ (z >> 30))*0xBF58476D1CE4E5B9
	z = (z ~ (z >> 27))*0x94D049BB133111EB
	z = z ~ (z >> 31)
	return low+(high-low)*(f32(z >> 40)/f32(u64(1) << 24))
}

@(private)
qwen4_vk_hybrid_ggml_type :: proc(dtype: tensor.DType) -> gguf.GGML_Type {
	#partial switch dtype {
	case .F32:
		return .F32
	case .F16:
		return .F16
	case .BF16:
		return .BF16
	case .Q8_0:
		return .Q8_0
	case .Q4_K:
		return .Q4_K
	case .Q5_K:
		return .Q5_K
	case .Q6_K:
		return .Q6_K
	case .Q8_K:
		return .Q8_K
	case .IQ4_XS:
		return .IQ4_XS
	case .IQ2_XXS:
		return .IQ2_XXS
	case .IQ2_XS:
		return .IQ2_XS
	case .IQ2_S:
		return .IQ2_S
	case .IQ3_XXS:
		return .IQ3_XXS
	case .IQ3_S:
		return .IQ3_S
	case .IQ1_S:
		return .IQ1_S
	case .IQ1_M:
		return .IQ1_M
	case .IQ4_NL:
		return .IQ4_NL
	case .I32:
		return .I32
	case .U32:
		return .I32
	}
	return .F32
}

// qwen4_vk_hybrid_encode_row writes one row of `cols` f32 values into `dst` in
// the encoding of `dtype`. Only the formats the tests use are implemented.
@(private)
qwen4_vk_hybrid_encode_row :: proc(dst: []u8, dtype: tensor.DType, values: []f32) {
	#partial switch dtype {
	case .F32:
		copy(slice.reinterpret([]f32, dst), values)
	case .F16:
		words := slice.reinterpret([]u16, dst)
		for value, index in values {
			words[index] = quant.f32_to_f16(value)
		}
	case .BF16:
		words := slice.reinterpret([]u16, dst)
		for value, index in values {
			words[index] = u16(transmute(u32)value >> 16)
		}
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, dst)
		for &block, block_index in blocks {
			qwen4_vk_hybrid_encode_q4_k_block(&block, values[block_index*quant.QK_K:])
		}
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, dst)
		for &block, block_index in blocks {
			qwen4_vk_hybrid_encode_q6_k_block(&block, values[block_index*quant.QK_K:])
		}
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, dst)
		for &block, block_index in blocks {
			amax: f32
			for index in 0 ..< quant.QK8_0 {
				amax = max(amax, math.abs(values[block_index*quant.QK8_0+index]))
			}
			d := amax/127.0
			block.d = quant.f32_to_f16(d)
			step := quant.f16_to_f32(block.d)
			for index in 0 ..< quant.QK8_0 {
				q: i32
				if step != 0 {
					q = clamp(i32(math.round_f32(values[block_index*quant.QK8_0+index]/step)), -127, 127)
				}
				block.qs[index] = i8(q)
			}
		}
	case .Q5_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .I32, .U32:
		panic("test fixture does not encode this dtype")
	}
}

// qwen4_vk_hybrid_encode_q4_k_block quantizes one 256-element block. It uses the
// stored f16 scale and the 6-bit sub-scale it packed, so the dequantizer can
// reconstruct the block without depending on the encoder's rounding.
@(private)
qwen4_vk_hybrid_encode_q4_k_block :: proc(block: ^quant.Block_Q4_K, values: []f32) {
	scale: [8]f32
	minimum: [8]f32
	for group in 0 ..< 8 {
		low := values[group*32]
		high := values[group*32]
		for index in 0 ..< 32 {
			value := values[group*32+index]
			low = min(low, value)
			high = max(high, value)
		}
		// The format stores an unsigned min and therefore cannot represent a
		// sub-range that excludes zero; GGML clamps the range the same way.
		low = min(low, 0)
		high = max(high, 0)
		span := high-low
		if span <= 0 {
			span = 1.0e-6
		}
		scale[group] = span/15.0
		// `dmin * mn` subtracts the group minimum in value units, so the stored
		// minimum is `-low` itself, not `-low` divided by the group scale.
		minimum[group] = -low
	}
	max_scale, max_minimum := scale[0], minimum[0]
	for group in 1 ..< 8 {
		max_scale = max(max_scale, scale[group])
		max_minimum = max(max_minimum, minimum[group])
	}
	d_raw := max_scale/63.0
	dmin_raw := max_minimum/63.0
	if d_raw <= 0 {
		d_raw = 1.0e-8
	}
	if dmin_raw <= 0 {
		dmin_raw = 1.0e-8
	}
	block.d = quant.f32_to_f16(d_raw)
	block.dmin = quant.f32_to_f16(dmin_raw)
	d := quant.f16_to_f32(block.d)
	dmin := quant.f16_to_f32(block.dmin)
	sub_scale: [8]u8
	sub_minimum: [8]u8
	for group in 0 ..< 8 {
		sub_scale[group] = u8(clamp(int(math.round_f32(scale[group]/d)), 0, 63))
		sub_minimum[group] = u8(clamp(int(math.round_f32(minimum[group]/dmin)), 0, 63))
	}
	for group in 0 ..< 4 {
		block.scales[group] = (sub_scale[group] & 0x3f) | ((sub_scale[group+4] & 0x30) << 2)
		block.scales[group+4] = (sub_minimum[group] & 0x3f) | ((sub_minimum[group+4] & 0x30) << 2)
		block.scales[8+group] = (sub_scale[group+4] & 0x0f) | ((sub_minimum[group+4] & 0x0f) << 4)
	}
	for chunk in 0 ..< 4 {
		group0 := chunk*2
		group1 := chunk*2+1
		scale0 := d*f32(sub_scale[group0])
		scale1 := d*f32(sub_scale[group1])
		min0 := dmin*f32(sub_minimum[group0])
		min1 := dmin*f32(sub_minimum[group1])
		for index in 0 ..< 32 {
			q0: i32
			if scale0 != 0 {
				q0 = clamp(i32(math.round_f32((values[chunk*64+index]+min0)/scale0)), 0, 15)
			}
			q1: i32
			if scale1 != 0 {
				q1 = clamp(i32(math.round_f32((values[chunk*64+index+32]+min1)/scale1)), 0, 15)
			}
			block.qs[chunk*32+index] = u8(q0) | (u8(q1) << 4)
		}
	}
}

// qwen4_vk_hybrid_encode_q6_k_block quantizes one 256-element block into the
// interleaved Q6_K layout the kernel and `dequantize_q6_k` share.
@(private)
qwen4_vk_hybrid_encode_q6_k_block :: proc(block: ^quant.Block_Q6_K, values: []f32) {
	group_max: [16]f32
	overall: f32
	for group in 0 ..< 16 {
		half := group/8
		within := group%8
		is := within%2
		segment := within/2
		for index in 0 ..< 16 {
			element := half*128+segment*32+is*16+index
			group_max[group] = max(group_max[group], math.abs(values[element]))
		}
		overall = max(overall, group_max[group])
	}
	if overall <= 0 {
		overall = 1.0e-6
	}
	block.d = quant.f32_to_f16(overall/(127.0*31.0))
	d := quant.f16_to_f32(block.d)
	for group in 0 ..< 16 {
		scale: i32
		if d > 0 {
			scale = clamp(i32(math.round_f32(group_max[group]/(d*31.0))), 0, 127)
		}
		block.scales[group] = i8(scale)
		half := group/8
		within := group%8
		is := within%2
		segment := within/2
		step := d*f32(scale)
		for index in 0 ..< 16 {
			element := half*128+segment*32+is*16+index
			q: i32
			if step != 0 {
				q = clamp(i32(math.round_f32(values[element]/step)), -32, 31)
			}
			packed := u8(q+32)
			slot := half*64+is*16+index+(segment%2)*32
			if segment >= 2 {
				block.ql[slot] |= (packed & 0x0f) << 4
			} else {
				block.ql[slot] |= packed & 0x0f
			}
			block.qh[half*32+is*16+index] |= (packed >> 4) << u8(2*segment)
		}
	}
}

// qwen4_vk_hybrid_fixture_tensor creates one deterministic rank 2 tensor.
@(private)
qwen4_vk_hybrid_fixture_tensor :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	rng: ^Qwen4_Vk_Hybrid_Rng,
	rows, cols: int,
	dtype: tensor.DType,
	low, high: f32,
) -> Tensor_View {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	payload := make([]u8, rows*row_bytes)
	values := make([]f32, cols)
	defer delete(values)
	for row in 0 ..< rows {
		for &value in values {
			value = qwen4_vk_hybrid_rand(rng, low, high)
		}
		qwen4_vk_hybrid_encode_row(payload[row*row_bytes:(row+1)*row_bytes], dtype, values)
	}
	append(&fx.payloads, payload)
	info := new(gguf.Tensor)
	info.dims = [gguf.MAX_TENSOR_DIMS]u64{u64(cols), u64(rows), 0, 0}
	info.n_dims = 2
	info.type = qwen4_vk_hybrid_ggml_type(dtype)
	info.nbytes = u64(len(payload))
	append(&fx.infos, info)
	return Tensor_View {
		info = info,
		data = payload,
		dtype = dtype,
		rows = rows,
		cols = cols,
	}
}

// qwen4_vk_hybrid_fixture_expert creates one rank 3 routed-expert tensor.
@(private)
qwen4_vk_hybrid_fixture_expert :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	rng: ^Qwen4_Vk_Hybrid_Rng,
	rows, cols, per_expert_rows, experts: int,
	dtype: tensor.DType,
	low, high: f32,
) -> Tensor_View {
	view := qwen4_vk_hybrid_fixture_tensor(fx, rng, rows, cols, dtype, low, high)
	info := view.info
	info.dims = [gguf.MAX_TENSOR_DIMS]u64{u64(cols), u64(per_expert_rows), u64(experts), 0}
	info.n_dims = 3
	return view
}

@(private)
qwen4_vk_hybrid_fixture_init :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	shape: Qwen4_Vk_Hybrid_Shape,
	expert_dtype: tensor.DType,
	shared_dtype: tensor.DType,
) -> bool {
	fx.shape = shape
	inner := shape.v_heads*shape.ssm_state
	cfg := Qwen4_Config {
		block_count             = 2,
		trunk_block_count       = 2,
		nextn_predict_layers    = 0,
		context_length          = shape.seq,
		embedding_length        = shape.width,
		head_count              = shape.heads,
		head_count_kv           = shape.kv_heads,
		key_length              = shape.head_dim,
		value_length            = shape.head_dim,
		rope_dim                = shape.rope_dim,
		rope_sections           = {1, 1, 0, 0},
		rope_freq_base          = 1.0e4,
		rms_epsilon             = 1.0e-5,
		expert_count            = shape.experts,
		expert_used_count       = shape.top_k,
		expert_ff_len           = shape.ff,
		shared_ff_len           = shape.shared_ff,
		ssm_conv_kernel         = 4,
		ssm_state_size          = shape.ssm_state,
		ssm_group_count         = shape.heads,
		ssm_time_step_rank      = shape.v_heads,
		ssm_inner_size          = inner,
		hc_count                = shape.streams,
		hc_low_rank             = shape.low_rank,
		indexer_head_count      = shape.indexer_heads,
		indexer_key_length      = shape.indexer_key,
		indexer_top_k           = 8,
		full_attention_interval = 2,
		vocab_size              = shape.vocab,
	}
	recurrent, recurrent_err := make([]bool, cfg.block_count)
	if recurrent_err != nil {
		return false
	}
	recurrent[0] = true
	ratios, ratios_err := make([]i32, cfg.block_count)
	if ratios_err != nil {
		delete(recurrent)
		return false
	}
	ratios[1] = 4
	cfg.recurrent_layers = recurrent
	cfg.compress_ratios = ratios
	fx.cfg = cfg

	blocks, blocks_err := make([]Qwen4_Block_Weights, cfg.trunk_block_count)
	if blocks_err != nil {
		return false
	}
	fx.weights.blocks = blocks
	fx.weights.cfg = cfg
	fx.weights.token_embd = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 1}, cfg.vocab_size, shape.width, .F32, -0.2, 0.2)
	fx.weights.output = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 2}, cfg.vocab_size, shape.width, .F32, -0.2, 0.2)
	fx.weights.output_hc_norm = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 3}, 1, cfg.hc_count*shape.width, .F32, 0.5, 1.5)
	fx.weights.output_hc_down = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 4}, cfg.hc_low_rank, cfg.hc_count*shape.width, .F32, -0.1, 0.1)
	fx.weights.output_hc_up = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 5}, cfg.hc_count*shape.width, cfg.hc_low_rank, .F32, -0.1, 0.1)

	rng := Qwen4_Vk_Hybrid_Rng{state = 0x5157_4E33}
	for &block in fx.weights.blocks {
		block.kind = .Recurrent
		block.ffn_gate_inp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.experts, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_inp_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, expert_dtype, -0.1, 0.1)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, expert_dtype, -0.1, 0.1)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, expert_dtype, -0.1, 0.1)
		block.ffn_gate_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, shared_dtype, -0.1, 0.1)
		block.ffn_up_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, shared_dtype, -0.1, 0.1)
		block.ffn_down_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, shape.shared_ff, shared_dtype, -0.1, 0.1)
	}

	state, state_err := qwen4_state_init(&fx.weights, shape.seq)
	if state_err != .None {
		fmt.printfln("fixture state init: %s", qwen4_error_string(state_err))
		return false
	}
	fx.state = state
	if scratch_err := cpu.scratch_init(&fx.scratch, max(shape.width, shape.ff)); scratch_err != nil {
		return false
	}
	if pool_err := tensor.thread_pool_init(&fx.pool, 2); pool_err != tensor.Pool_Error.None {
		return false
	}
	return true
}

@(private)
qwen4_vk_hybrid_fixture_destroy :: proc(fx: ^Qwen4_Vk_Hybrid_Fixture) {
	tensor.thread_pool_destroy(&fx.pool)
	cpu.scratch_destroy(&fx.scratch)
	qwen4_state_destroy(&fx.state)
	for payload in fx.payloads {
		delete(payload)
	}
	delete(fx.payloads)
	for info in fx.infos {
		free(info)
	}
	delete(fx.infos)
	delete(fx.weights.blocks)
	delete(fx.cfg.recurrent_layers)
	delete(fx.cfg.compress_ratios)
	fx^ = {}
}

// --- helpers --------------------------------------------------------------

// qwen4_vk_hybrid_test_init builds an executor and applies the promotion policy
// the placement tests need. A device or shader failure reports a skip instead of
// a failure so the suite stays portable.
@(private)
qwen4_vk_hybrid_test_init :: proc(
	t: ^testing.T,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	options: Qwen4_Vk_Hybrid_Options,
) -> bool {
	opts := options
	opts.cpu_threads = fx.pool.num_threads
	err := qwen4_vk_hybrid_init(executor, &fx.weights, opts)
	switch err {
	case .None:
	case .Vulkan, .Unsupported_Device:
		fmt.printfln("skipping hybrid device test: %s (%v)", qwen4_vk_hybrid_error_string(err), executor.last_vk_error)
		return false
	case .Invalid_Argument, .Unsupported_Weights, .Out_Of_Memory, .Residency_Init_Failed, .Non_Finite_Logits, .Context_Exceeds_VRAM, .Mtp_Prefill:
		testing.expectf(t, false, "hybrid init: %s", qwen4_vk_hybrid_error_string(err))
		return false
	}
	executor.residency.promote_min_hits = 1
	executor.residency.promote_cooldown_steps = 0
	executor.residency.max_promotions_per_step = fx.shape.experts
	executor.decode_max_promotions_per_token = fx.shape.experts
	executor.promote_hysteresis_margin = 0
	executor.prefill_cpu_fixed = true
	executor.prefill_cpu_permille = 0
	return true
}

@(private)
qwen4_vk_hybrid_test_make_resident :: proc(t: ^testing.T, executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	manager := &executor.residency
	if !testing.expect_value(t, manager.total_slabs, manager.layer_count*manager.expert_count) {
		return false
	}
	for layer in 0 ..< manager.layer_count {
		for expert in 0 ..< manager.expert_count {
			slab := residency_next_slab(manager, layer)
			err := qwen4_vk_hybrid_upload_expert(executor, layer, expert, slab)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return false
			}
			residency_place_expert(manager, slab, layer, expert)
		}
	}
	qwen4_vk_hybrid_set_freeze_promotions(executor, true)
	return true
}

@(private)
qwen4_vk_hybrid_test_input :: proc(input: []f32, step: u64) {
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x9E37_79B9+step*0x1000_0001}
	for &value in input {
		value = qwen4_vk_hybrid_rand(&rng, -0.6, 0.6)
	}
}

// qwen4_vk_hybrid_test_route compares the fast host route with the reference
// route: `cpu.mat_vec` over the same router weights followed by
// `cpu.qwen4_moe_route`. The two dot kernels sum in a different order, so this
// pins the selection and the renormalized weights rather than the logits bits.
@(private)
qwen4_vk_hybrid_test_route :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	input: []f32,
) -> bool {
	cfg := &fx.weights.cfg
	logits := make([]f32, cfg.expert_count)
	defer delete(logits)
	probabilities := make([]f32, cfg.expert_count)
	defer delete(probabilities)
	ids := make([]int, cfg.expert_used_count)
	defer delete(ids)
	weights := make([]f32, cfg.expert_used_count)
	defer delete(weights)
	cpu.mat_vec(logits, qwen4_mat_weight(fx.weights.blocks[layer].ffn_gate_inp), input, &fx.scratch, &fx.pool)
	top := cpu.qwen4_moe_route(ids, weights, logits, probabilities)
	ok := true
	for slot in 0 ..< top {
		if executor.selected_ids_host[slot] != u32(ids[slot]) {
			testing.expectf(t, false, "route slot %d: GPU id %d, CPU id %d", slot, executor.selected_ids_host[slot], ids[slot])
			ok = false
			continue
		}
		delta := math.abs(executor.selected_weights_host[slot]-weights[slot])
		if delta > 1.0e-5 {
			testing.expectf(t, false, "route slot %d: weight delta %g", slot, delta)
			ok = false
		}
	}
	return ok
}

// qwen4_vk_hybrid_dequant_row decodes one stored row into f32.
@(private)
qwen4_vk_hybrid_dequant_row :: proc(dst: []f32, dtype: tensor.DType, data: []u8) {
	#partial switch dtype {
	case .F32:
		copy(dst, slice.reinterpret([]f32, data))
	case .F16:
		for value, index in slice.reinterpret([]u16, data) {
			dst[index] = quant.f16_to_f32(value)
		}
	case .Q4_K:
		for block, index in slice.reinterpret([]quant.Block_Q4_K, data) {
			values := quant.dequantize_q4_k(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .Q6_K:
		for block, index in slice.reinterpret([]quant.Block_Q6_K, data) {
			values := quant.dequantize_q6_k(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .Q8_0:
		for block, index in slice.reinterpret([]quant.Block_Q8_0, data) {
			values := quant.dequantize_q8_0(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .BF16, .Q5_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .I32, .U32:
		panic("test reference does not decode this dtype")
	}
}

// qwen4_vk_hybrid_dequant_matvec is the exact-arithmetic reference the quantized
// GPU kernels must reproduce: decode the stored weights, then a plain f32 dot.
@(private)
qwen4_vk_hybrid_dequant_matvec :: proc(dst, x: []f32, view: Tensor_View, expert, rows: int) {
	data := view.data
	if expert >= 0 {
		data = expert_slice(view, expert)
	}
	row_bytes := tensor.dtype_byte_size(view.dtype, view.cols)
	row := make([]f32, view.cols)
	defer delete(row)
	for output in 0 ..< rows {
		qwen4_vk_hybrid_dequant_row(row, view.dtype, data[output*row_bytes:(output+1)*row_bytes])
		sum: f32
		for value, index in row {
			sum += value*x[index]
		}
		dst[output] = sum
	}
}

// qwen4_vk_hybrid_dequant_moe repeats one MoE block with decoded weights, using
// the route the executor selected.
@(private)
qwen4_vk_hybrid_dequant_moe :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	input, out: []f32,
) {
	cfg := &fx.weights.cfg
	block := &fx.weights.blocks[layer]
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	gate := make([]f32, ff)
	defer delete(gate)
	up := make([]f32, ff)
	defer delete(up)
	swiglu := make([]f32, ff)
	defer delete(swiglu)
	down := make([]f32, width)
	defer delete(down)
	for &value in out[:width] {
		value = 0
	}
	for slot in 0 ..< cfg.expert_used_count {
		expert := int(executor.selected_ids_host[slot])
		weight := executor.selected_weights_host[slot]
		qwen4_vk_hybrid_dequant_matvec(gate, input, block.ffn_gate_exps, expert, ff)
		qwen4_vk_hybrid_dequant_matvec(up, input, block.ffn_up_exps, expert, ff)
		cpu.swiglu(swiglu, gate, up)
		qwen4_vk_hybrid_dequant_matvec(down, swiglu, block.ffn_down_exps, expert, width)
		for &value, index in out[:width] {
			value += weight*down[index]
		}
	}
	shared_gate := make([]f32, cfg.shared_ff_len)
	defer delete(shared_gate)
	shared_up := make([]f32, cfg.shared_ff_len)
	defer delete(shared_up)
	shared_swiglu := make([]f32, cfg.shared_ff_len)
	defer delete(shared_swiglu)
	shared_down := make([]f32, width)
	defer delete(shared_down)
	qwen4_vk_hybrid_dequant_matvec(shared_gate, input, block.ffn_gate_shexp, -1, cfg.shared_ff_len)
	qwen4_vk_hybrid_dequant_matvec(shared_up, input, block.ffn_up_shexp, -1, cfg.shared_ff_len)
	cpu.swiglu(shared_swiglu, shared_gate, shared_up)
	qwen4_vk_hybrid_dequant_matvec(shared_down, shared_swiglu, block.ffn_down_shexp, -1, width)
	bias := make([]f32, 1)
	defer delete(bias)
	qwen4_vk_hybrid_dequant_matvec(bias, input, block.ffn_gate_inp_shexp, -1, 1)
	gate_value := cpu.sigmoid(bias[0])
	for &value, index in out[:width] {
		value += gate_value*shared_down[index]
	}
}

@(private)
qwen4_vk_hybrid_max_error :: proc(got, want: []f32) -> f32 {
	worst: f32
	for value, index in got {
		worst = max(worst, math.abs(value-want[index]))
	}
	return worst
}

@(private)
Qwen4_Vk_Hybrid_Block_Check :: struct {
	want: []f32,
	got:  []f32,
}

@(private)
qwen4_vk_hybrid_block_check_init :: proc(check: ^Qwen4_Vk_Hybrid_Block_Check, width: int) -> bool {
	check.want = make([]f32, width)
	check.got = make([]f32, width)
	return check.want != nil && check.got != nil
}

@(private)
qwen4_vk_hybrid_block_check_destroy :: proc(check: ^Qwen4_Vk_Hybrid_Block_Check) {
	delete(check.want)
	delete(check.got)
	check^ = {}
}

// --- placement logic ------------------------------------------------------

@(private)
qwen4_vk_hybrid_test_manager :: proc(
	manager: ^Residency_Manager,
	slab_count, layer_count, expert_count: int,
) -> bool {
	slab_bytes := u64(4096)
	budget := u64(RESIDENCY_HEADROOM_BYTES)+slab_bytes*u64(slab_count)
	layout := residency_layout_for({
		expert_slab_bytes = slab_bytes,
		total_experts     = layer_count*expert_count,
		vram_budget_bytes = budget,
	})
	if err := residency_manager_init(manager, layout, layer_count, expert_count); err != .None {
		return false
	}
	manager.promote_min_hits = 1
	manager.promote_cooldown_steps = 0
	manager.max_promotions_per_step = expert_count
	return true
}

// test_qwen4_vk_hybrid_dontneed_reclaims_second_shard pins that a tensor in
// shard 2 (index 1) of a split GGUF is reclaimed and counted, not silently
// skipped by a shard-0-only bounds check.
@(test)
test_qwen4_vk_hybrid_dontneed_reclaims_second_shard :: proc(t: ^testing.T) {
	when ODIN_OS != .Linux {
		_ = t
		return
	}
	PAGE :: 4096
	sizes := [2]int{PAGE * 2, PAGE * 3}
	mappings: [2][]u8
	for &mapping, index in mappings {
		addr := posix.mmap(nil, c.size_t(sizes[index]), {.READ, .WRITE}, {.PRIVATE, .ANONYMOUS})
		if !testing.expectf(t, addr != nil && addr != posix.MAP_FAILED, "mmap shard %d", index) {
			for previous, prev_index in mappings[:index] {
				posix.munmap(raw_data(previous), c.size_t(sizes[prev_index]))
			}
			return
		}
		mapping = (cast([^]u8)addr)[:sizes[index]]
	}
	defer posix.munmap(raw_data(mappings[0]), c.size_t(sizes[0]))
	defer posix.munmap(raw_data(mappings[1]), c.size_t(sizes[1]))

	// Integer-filled so a reclaimed anonymous page reads back as zero after the
	// call, which proves the kernel really dropped it (not just the counter).
	for &byte in mappings[1] {
		byte = 0xAB
	}
	mappings[1][0] = 0xAB

	file := new(gguf.File)
	defer free(file)
	file.shards = make([dynamic]gguf.Shard, 2)
	defer delete(file.shards)
	file.shards[0].mapped = mappings[0]
	file.shards[1].mapped = mappings[1]

	weights := Qwen4_Weights{file = file}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}

	tensor_in_shard_2 := mappings[1][PAGE:PAGE * 3]
	testing.expect_value(t, gguf.shard_for_range(file, mappings[0][:PAGE]), 0)
	testing.expect_value(t, gguf.shard_for_range(file, tensor_in_shard_2), 1)

	qwen4_vk_hybrid_dontneed(&executor, tensor_in_shard_2)
	testing.expect_value(t, executor.host_reclaimed_bytes, u64(PAGE * 2))
	testing.expect_value(t, int(mappings[1][PAGE]), 0)

	// Heap (non-mapping) ranges and ranges straddling shards must not count.
	heap := make([]u8, PAGE)
	defer delete(heap)
	qwen4_vk_hybrid_dontneed(&executor, heap)
	testing.expect_value(t, executor.host_reclaimed_bytes, u64(PAGE * 2))
	testing.expect_value(t, gguf.shard_for_range(file, heap), -1)
	testing.expect_value(t, gguf.shard_for_range(file, mappings[0][sizes[0] - 1:]), 0)
}

@(test)
test_qwen4_vk_hybrid_failed_upload_stays_nonresident :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	executor.allocator = context.allocator
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 1, 2, 4)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	slabs: [1]Qwen4_Vk_Hybrid_Slab
	executor.slabs = slabs[:]
	blocks: [2]Qwen4_Block_Weights
	weights := Qwen4_Weights{blocks = blocks[:]}
	executor.weights = &weights
	scores := [8]f32{9, 0, 0, 0, 3, 0, 0, 0}
	profile := Residency_Profile{scores = scores[:]}
	executor.residency_profile = &profile

	qwen4_vk_hybrid_preload_from_profile(&executor)
	testing.expect_value(t, executor.residency.used_slabs, 0)
	testing.expect_value(t, residency_slab_for(&executor.residency, 0, 0), -1)
	testing.expect_value(t, executor.counters.uploads, u64(0))

	testing.expect_value(t, residency_record_access(&executor.residency, 0, 0, 1), Residency_Access.Promoted)
	slab := residency_slab_for(&executor.residency, 0, 0)
	if !testing.expect_value(t, slab, 0) {
		return
	}
	testing.expect(t, !qwen4_vk_hybrid_upload_promotion(&executor, slab))
	testing.expect_value(t, executor.residency.used_slabs, 0)
	testing.expect_value(t, residency_slab_for(&executor.residency, 0, 0), -1)
	testing.expect(t, !executor.residency.slabs[slab].occupant)
}

@(test)
test_qwen4_vk_hybrid_context_allocation_sizes :: proc(t: ^testing.T) {
	// Qwen4-35B-A3B geometry: 30 recurrent GDN + 10 full-attention QSA blocks.
	blocks := make([]Qwen4_Block_Weights, 40)
	defer delete(blocks)
	for i in 0 ..< 40 {
		if (i+1)%4 == 0 {
			blocks[i].kind = .Full_Attention
		} else {
			blocks[i].kind = .Recurrent
		}
	}
	blocks[1].has_ple = true
	blocks[2].has_ple = true
	ratios := [1]i32{16}
	weights := Qwen4_Weights{
		cfg = Qwen4_Config{
			trunk_block_count  = 40,
			context_length     = 262144,
			embedding_length   = 2048,
			hc_count           = 4,
			head_count         = 16,
			head_count_kv      = 2,
			key_length         = 256,
			indexer_key_length = 128,
			compress_ratios    = ratios[:],
			ssm_state_size     = 128,
			ssm_time_step_rank = 32,
			ssm_conv_kernel    = 4,
			ssm_inner_size     = 4096,
			ple = Qwen4_Ple_Config{
				conv_kernel = 4,
				ngram_size  = 2,
			},
		},
		blocks = blocks,
	}

	previous_slabs := max(int)
	KV_ELEMENT_BYTES :: size_of(f32) when QWEN4_VK_F32_KV else size_of(f16)
	for slots in ([3]u64{512, 4096, 64000}) {
		sizes, planned := qwen4_vk_hybrid_state_sizes(&weights, int(slots), 256)
		pools := slots/16
		list_words := u64(1) if slots == 512 else 2048+16
		splits := u64(16) if slots == 512 else 65
		scratch_bytes := splits*16*(256+2)*4
		expected := [Qwen4_Vk_State_Buffer]u64{
			.Recurrent   = 30*32*128*128*4,
			.Conv        = 30*3*2*4096*4,
			.K           = 10*slots*512*KV_ELEMENT_BYTES,
			.V           = 10*slots*512*KV_ELEMENT_BYTES,
			.Index_Raw   = 10*slots*128*size_of(u16),
			.Index_Pool  = 10*pools*128*size_of(u16),
			.Qsa_Scratch = ((scratch_bytes+255)/256)*256,
			.Token_List  = 10*((list_words*4+255)/256)*256,
			.Ple_Conv    = 4*2048*3*2*4,
			.Ple_Weight  = 4*2048*4*4,
		}
		allocated: u64
		for bytes, kind in expected {
			testing.expect_value(t, sizes[kind].bytes, bytes)
			allocated += bytes
		}
		testing.expect_value(t, planned, allocated)
		batch_scores, batch_list := qwen4_vk_qsa_scratch_words(&weights.cfg, int(slots), 512)
		testing.expect_value(t, batch_scores, int(pools)*512)
		testing.expect_value(t, batch_list, int(list_words)*512)
		layout := residency_layout_for({
			dense_vram_bytes  = (u64(2400) << 20) + u64(batch_scores+batch_list)*4,
			kv_ssm_vram_bytes = planned,
			expert_slab_bytes = 1924096,
			total_experts     = 40*256,
			vram_budget_bytes = QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES,
		})
		testing.expect(t, layout.total_slabs < previous_slabs)
		previous_slabs = layout.total_slabs
	}

	weights.cfg.head_count = 1
	weights.cfg.head_count_kv = 1
	weights.cfg.indexer_key_length = 127
	for slots in ([2]int{135_168, 135_184}) {
		pools := slots/16
		sizes, _ := qwen4_vk_hybrid_state_sizes(&weights, slots, 256)
		testing.expect_value(t, sizes[.Index_Raw].layer_bytes, u64(slots*127)*size_of(f32))
		testing.expect_value(t, sizes[.Index_Pool].layer_bytes, u64(pools*127)*size_of(f32))
		testing.expect_value(t, sizes[.Qsa_Scratch].layer_bytes, u64(max(pools, qwen4_vk_hybrid_qsa_decode_splits(cpu.QWEN4_QSA_TOP_K+15)*(256+2)))*size_of(u32))
	}
}

// --- synthetic device tests ----------------------------------------------

// qwen4_vk_hybrid_run_case drives one layer through both the CPU reference and
// the executor and reports the worst absolute difference.
@(private)
qwen4_vk_hybrid_run_case :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	step: u64,
	tolerance: f32,
	quantized_reference: bool,
) -> bool {
	width := fx.shape.width
	input := make([]f32, width)
	defer delete(input)
	qwen4_vk_hybrid_test_input(input, step)

	check: Qwen4_Vk_Hybrid_Block_Check
	if !testing.expect(t, qwen4_vk_hybrid_block_check_init(&check, width), "check buffers must allocate") {
		return false
	}
	defer qwen4_vk_hybrid_block_check_destroy(&check)

	copy(fx.state.scratch.mixed[:width], input)
	if !testing.expect(t, qwen4_moe_layer(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &fx.weights.blocks[layer], layer, int(step), nil)) {
		return false
	}
	copy(check.want, fx.state.scratch.layer_out[:width])

	if err := qwen4_vk_hybrid_moe_forward(executor, layer, step, input, check.got, &fx.scratch, &fx.pool); err != .None {
		testing.expectf(t, false, "hybrid forward: %s", qwen4_vk_hybrid_error_string(err))
		return false
	}
	if !qwen4_vk_hybrid_test_route(t, fx, executor, layer, input) {
		return false
	}
	if quantized_reference {
		qwen4_vk_hybrid_dequant_moe(fx, executor, layer, input, check.want)
	}
	worst := qwen4_vk_hybrid_max_error(check.got, check.want)
	return testing.expectf(
		t,
		worst < tolerance,
		"layer %d step %d: max abs error %g exceeds %g (gpu=%d cpu=%d promoted=%v slabs=%v)",
		layer,
		step,
		worst,
		tolerance,
		executor.counters.last_gpu_experts,
		executor.counters.last_cpu_experts,
		executor.accesses[:fx.shape.top_k],
		executor.slab_indices[:fx.shape.top_k],
	)
}

@(test)
test_qwen4_vk_hybrid_moe_parity_all_ram :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F16), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	// A budget below the headroom reserves no slab at all.
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 20}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.residency.total_slabs, 0) {
		return
	}
	for &layer in executor.layers {
		testing.expect(t, !layer.shared_gpu, "eight columns cannot fill a 32-value GEMV unit")
	}

	for step in 0 ..< 3 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, u64(step), 1.0e-4, false) {
				return
			}
			testing.expect_value(t, executor.counters.last_gpu_experts, 0)
			testing.expect_value(t, executor.counters.last_cpu_experts, fx.shape.top_k)
		}
	}
}

@(test)
test_qwen4_vk_hybrid_moe_quantized_kernels :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_QUANTIZED, .Q4_K, .Q8_0), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	// The down projections use Q6_K so the weight tail padding is exercised.
	for &block, block_index in fx.weights.blocks {
		down := qwen4_vk_hybrid_fixture_expert(
			&fx,
			&Qwen4_Vk_Hybrid_Rng{state = 0x6B51_4E33+u64(block_index)*0x10},
			fx.shape.width*fx.shape.experts,
			fx.shape.ff,
			fx.shape.width,
			fx.shape.experts,
			.Q6_K,
			-0.1,
			0.1,
		)
		block.ffn_down_exps = down
	}

	executor: Qwen4_Vk_Hybrid_Executor
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	executor.residency_phase = .Prefill

	for step in 0 ..< 3 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, u64(step), 2.0e-4, true) {
				return
			}
			testing.expect_value(t, executor.counters.last_cpu_experts, 0)
		}
	}
	// Every routed and shared matrix was dispatched by a K-quant kernel, so the
	// pool must show promotions and the kernel paths must have completed.
	stats := qwen4_vk_hybrid_stats(&executor)
	testing.expect(t, stats.promotions > 0, "quantized experts must have been promoted")
}

// --- full 35B hybrid run --------------------------------------------------

// The full run reuses the loader fixture path, the reference logits roots and the
// prompt token ids the CPU parity test already pins.

@(test)
test_qwen4_argmax_partials :: proc(t: ^testing.T) {
	invalid := []u32{0, 0, 0, 1024}
	for words := 0; words <= len(invalid); words += 2 {
		index, _ := qwen4_argmax_partials(invalid[:words])
		testing.expect_value(t, index, -1)
	}
	key := qwen4_mtp_vk_f32_to_ordered_key_test(-2)
	partials := []u32{0, 37, key, 0, key, 21}
	index, value := qwen4_argmax_partials(partials)
	testing.expect_value(t, index, 0)
	testing.expect_value(t, value, -2)
	winner, logit := qwen4_argmax_partials(partials[2:4])
	testing.expect_value(t, winner, 0)
	testing.expect_value(t, logit, -2)

	logits := []f32{transmute(f32)u32(0x7fc00000), transmute(f32)u32(0x7f800000), transmute(f32)u32(0xff800000), -2}
	testing.expect_value(t, qwen4_batch_argmax(nil), -1)
	testing.expect_value(t, qwen4_batch_argmax(logits[:3]), -1)
	testing.expect_value(t, qwen4_batch_argmax(logits), 3)
	testing.expect_value(t, qwen4_batch_argmax(logits[3:]), 0)
}

// qwen4_mtp_vk_f32_to_ordered_key_test mirrors the key map of lfm3_argmax.comp.
@(private)
qwen4_mtp_vk_f32_to_ordered_key_test :: proc(value: f32) -> u32 {
	bits := transmute(u32)value
	return (bits & 0x80000000) != 0 ? ~bits : bits | 0x80000000
}

// --- batched routed experts -------------------------------------------------

@(test)
test_qwen4_vk_hybrid_batched_format_selects_supported_dtypes :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.IQ4_XS, .IQ4_XS, .Q5_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.IQ4_XS)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.Q4_K, .Q4_K, .Q5_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.Q4_K)
	for pair in ([?][2]tensor.DType{
		{.IQ3_S, .IQ3_S}, {.IQ3_S, .IQ2_S},
		{.IQ2_S, .IQ3_S}, {.IQ2_S, .IQ2_S}, {.IQ2_S, .IQ3_XXS},
		{.IQ2_XXS, .IQ3_S}, {.IQ2_XXS, .IQ2_XS},
		{.IQ2_XS, .IQ3_S}, {.IQ2_XS, .IQ2_S}, {.IQ2_XS, .IQ3_XXS},
		{.IQ3_XXS, .IQ3_S}, {.IQ3_XXS, .IQ3_XXS},
		{.IQ1_S, .IQ1_S}, {.IQ1_S, .IQ2_S}, {.IQ3_S, .IQ1_S},
		{.IQ1_M, .IQ2_XXS}, {.IQ1_M, .IQ1_M}, {.IQ3_S, .IQ1_M},
	}) {
		testing.expect_value(t, qwen4_vk_hybrid_batched_format(pair[0], pair[0], pair[1], 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.IQ)
	}
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.IQ3_S, .IQ2_S, .IQ3_S, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.None)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.IQ4_XS, .Q4_K, .Q5_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.None)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.Q4_K, .Q4_K, .Q6_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.IQ)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.Q5_K, .Q5_K, .Q5_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.IQ)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.F32, .F32, .Q5_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.None)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.Q4_K, .Q4_K, .Q5_K, 2048, 384), Qwen4_Vk_Hybrid_Batched_Format.None)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.Q4_K, .Q4_K, .Q5_K, 0, 512), Qwen4_Vk_Hybrid_Batched_Format.None)
}

@(test)
test_qwen4_vk_hybrid_batched_plan_groups_by_chunk :: proc(t: ^testing.T) {
	// Three slabs per chunk; selections 1 and 6 missed to the CPU.
	slab_indices := []int{7, -1, 1, 4, 2, 8, -1, 0}
	gpu_slots := []int{0, -1, 1, 2, 3, 4, -1, 5}
	stride := u64(4096)
	up := u64(1024)
	down := u64(2048)
	entries: [8]Qwen4_Vk_Hybrid_Batched_Entry
	groups: [8]Qwen4_Vk_Hybrid_Batched_Group
	entry_count, group_count, ok := qwen4_vk_hybrid_batched_plan(slab_indices, gpu_slots, 3, stride, up, down, entries[:], groups[:], len(slab_indices))
	if !testing.expect(t, ok, "plan must succeed") {
		return
	}
	testing.expect_value(t, entry_count, 6)
	if !testing.expect_value(t, group_count, 3) {
		return
	}
	// One dispatch per chunk, chunks ascending, selection order inside a chunk.
	testing.expect_value(t, groups[0], Qwen4_Vk_Hybrid_Batched_Group{chunk = 0, first = 0, count = 3})
	testing.expect_value(t, groups[1], Qwen4_Vk_Hybrid_Batched_Group{chunk = 1, first = 3, count = 1})
	testing.expect_value(t, groups[2], Qwen4_Vk_Hybrid_Batched_Group{chunk = 2, first = 4, count = 2})
	want_slabs := [6]int{1, 2, 0, 4, 7, 8}
	want_slots := [6]u32{1, 3, 5, 2, 0, 4}
	for index in 0 ..< 6 {
		base := u64(want_slabs[index]%3)*stride
		want := Qwen4_Vk_Hybrid_Batched_Entry {
			gate = u32(base/16),
			up   = u32((base+up)/16),
			down = u32((base+down)/16),
			slot = want_slots[index],
		}
		testing.expectf(t, entries[index] == want, "entry %d: got %v want %v", index, entries[index], want)
	}

	// Every selection missed: nothing to dispatch.
	misses := []int{-1, -1}
	entry_count, group_count, ok = qwen4_vk_hybrid_batched_plan(misses, misses, 3, stride, up, down, entries[:], groups[:], len(misses))
	testing.expect(t, ok && entry_count == 0 && group_count == 0, "an all-miss block plans no dispatch")

	// All hits in one chunk collapse to a single dispatch per phase.
	one_chunk := []int{2, 0, 1}
	one_slots := []int{0, 1, 2}
	entry_count, group_count, ok = qwen4_vk_hybrid_batched_plan(one_chunk, one_slots, 3, stride, up, down, entries[:], groups[:], len(one_chunk))
	testing.expect(t, ok && entry_count == 3 && group_count == 1, "one chunk must be one group")

	// Offsets the shaders address in 16-byte units must be 16-byte aligned.
	_, _, ok = qwen4_vk_hybrid_batched_plan(one_chunk, one_slots, 3, stride+8, up, down, entries[:], groups[:], len(one_chunk))
	testing.expect(t, !ok, "a misaligned slab stride must be rejected")
	// The table must hold every hit.
	_, _, ok = qwen4_vk_hybrid_batched_plan(one_chunk, one_slots, 3, stride, up, down, entries[:2], groups[:], len(one_chunk))
	testing.expect(t, !ok, "a short table must be rejected")
}

// qwen4_vk_hybrid_fixture_random_expert creates a rank 3 routed-expert tensor
// of random quantized bytes whose superblock scales are patched to small finite
// f16 values. The batched-vs-per-expert parity test needs valid blocks, not a
// faithful encoding of known values.
@(private)
qwen4_vk_hybrid_fixture_random_expert :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	rng: ^Qwen4_Vk_Hybrid_Rng,
	rows, cols, per_expert_rows, experts: int,
	dtype: tensor.DType,
) -> Tensor_View {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	payload := make([]u8, rows*row_bytes)
	for &value in payload {
		value = u8(qwen4_vk_hybrid_rand(rng, 0, 256))
	}
	block_bytes := 0
	d := f32(0)
	dmin := f32(0)
	#partial switch dtype {
	case .IQ4_XS:
		block_bytes = size_of(quant.Block_IQ4_XS)
		d = 1.0e-4
	case .Q4_K:
		block_bytes = size_of(quant.Block_Q4_K)
		d, dmin = 1.0e-3, 5.0e-4
	case .Q5_K:
		block_bytes = size_of(quant.Block_Q5_K)
		d, dmin = 5.0e-4, 2.5e-4
	case .IQ3_S:
		block_bytes = size_of(quant.Block_IQ3_S)
		d = 1.0e-4
	case .IQ3_XXS:
		block_bytes = size_of(quant.Block_IQ3_XXS)
		d = 1.0e-4
	case .IQ2_S:
		block_bytes = size_of(quant.Block_IQ2_S)
		d = 1.0e-4
	case .IQ2_XS:
		block_bytes = size_of(quant.Block_IQ2_XS)
		d = 1.0e-4
	case .IQ2_XXS:
		block_bytes = size_of(quant.Block_IQ2_XXS)
		d = 1.0e-4
	case .IQ1_S:
		block_bytes = size_of(quant.Block_IQ1_S)
		d = 1.0e-4
	case .IQ1_M:
		block_bytes = size_of(quant.Block_IQ1_M)
		d = 1.0e-4
	case:
		panic("unsupported random expert fixture type")
	}
	words := slice.reinterpret([]u16, payload)
	for block := 0; block*block_bytes < len(payload); block += 1 {
		base := block*block_bytes/2
		jitter := qwen4_vk_hybrid_rand(rng, 0.5, 1.5)
		scale := quant.f32_to_f16(d*jitter)
		if dtype == .IQ1_M {
			scale_base := base + int(offset_of(quant.Block_IQ1_M, scales))/size_of(u16)
			for nibble in 0 ..< 4 {
				word := &words[scale_base+nibble]
				word^ = (word^ & 0x0fff) | ((scale << u16(12-4*nibble)) & 0xf000)
			}
		} else {
			words[base] = scale
		}
		if dmin != 0 {
			words[base+1] = quant.f32_to_f16(dmin*jitter)
		}
	}
	append(&fx.payloads, payload)
	info := new(gguf.Tensor)
	info.dims = [gguf.MAX_TENSOR_DIMS]u64{u64(cols), u64(per_expert_rows), u64(experts), 0}
	info.n_dims = 3
	info.type = qwen4_vk_hybrid_ggml_type(dtype)
	info.nbytes = u64(len(payload))
	append(&fx.infos, info)
	return Tensor_View {
		info = info,
		data = payload,
		dtype = dtype,
		rows = rows,
		cols = cols,
	}
}

// qwen4_vk_hybrid_batched_parity runs every block of a fixture whose routed
// experts use `gate_dtype` and `down_dtype` through the per-expert GEMV
// path and then the batched shaders, with every routed expert resident, and
// requires the two outputs to agree.
@(private)
qwen4_vk_hybrid_batched_parity :: proc(t: ^testing.T, gate_dtype: tensor.DType, down_dtype := tensor.DType.Q5_K) {
	shape := QWEN4_VK_HYBRID_QUANTIZED
	shape.experts = 8
	shape.top_k = 4
	shape.ff = 512
	shape.shared_ff = 256
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, shape, .Q4_K, .Q8_0), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	for &block, block_index in fx.weights.blocks {
		rng := Qwen4_Vk_Hybrid_Rng{state = 0xBA7C_4ED0+u64(block_index)*0x100}
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, down_dtype)
	}

	executor: Qwen4_Vk_Hybrid_Executor
	all_experts := fx.cfg.trunk_block_count*shape.experts
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect(t, executor.batched_experts, "batched experts must be enabled for the fixture format") {
		return
	}
	for layer in executor.layers {
		testing.expect(t, layer.routed_batch != .None, "every block must pick a batched format")
	}
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
		return
	}

	width := shape.width
	input := make([]f32, width)
	defer delete(input)
	want := make([]f32, width)
	defer delete(want)
	got := make([]f32, width)
	defer delete(got)
	for step in 0 ..< 4 {
		qwen4_vk_hybrid_test_input(input, u64(step))
		for layer in 0 ..< fx.cfg.trunk_block_count {
			executor.batched_experts = false
			before := executor.counters
			if err := qwen4_vk_hybrid_moe_forward(&executor, layer, u64(step), input, want, &fx.scratch, &fx.pool); err != .None {
				testing.expectf(t, false, "per-expert forward: %s", qwen4_vk_hybrid_error_string(err))
				return
			}
			if !testing.expect_value(t, executor.counters.last_cpu_experts, 0) {
				return
			}
			per_expert_dispatches := executor.counters.expert_dispatches-before.expert_dispatches

			executor.batched_experts = true
			before = executor.counters
			if err := qwen4_vk_hybrid_moe_forward(&executor, layer, u64(step), input, got, &fx.scratch, &fx.pool); err != .None {
				testing.expectf(t, false, "batched forward: %s", qwen4_vk_hybrid_error_string(err))
				return
			}
			testing.expect_value(t, executor.counters.last_cpu_experts, 0)
			testing.expect_value(t, executor.counters.batched_blocks-before.batched_blocks, u64(1))
			batched_dispatches := executor.counters.expert_dispatches-before.expert_dispatches
			// Per-expert: 3 per routed expert + 1 SwiGLU + 4 or 5 shared depending
			// on whether the Q8_0 shared fusion is active. Batched: 2 per slab chunk
			// + 5 shared, and every test slab shares one chunk.
			shared_dispatches := u64(4 if executor.layers[layer].shared_fused_q8 else 5)
			testing.expect_value(t, per_expert_dispatches, u64(3*shape.top_k+1)+shared_dispatches)
			testing.expect_value(t, batched_dispatches, u64(5 if executor.layers[layer].shared_fused_q8 else 7))

			scale: f32 = 1
			for value in want {
				scale = max(scale, math.abs(value))
			}
			worst := qwen4_vk_hybrid_max_error(got, want)
			testing.expectf(
				t,
				worst <= 1.0e-5*scale,
				"%v layer %d step %d: batched vs per-expert max abs error %g (scale %g)",
				gate_dtype,
				layer,
				step,
				worst,
				scale,
			)
		}
	}
}

@(test)
test_qwen4_vk_hybrid_batched_parity_mixed_iq :: proc(t: ^testing.T) {
	for pair in ([?][2]tensor.DType{
		{.IQ1_S, .IQ1_S}, {.IQ1_S, .IQ2_S}, {.IQ1_M, .IQ2_XXS}, {.IQ1_M, .IQ1_M}, {.IQ2_XXS, .IQ2_XS}, {.IQ2_XS, .IQ3_XXS},
		{.IQ3_XXS, .IQ3_S}, {.IQ2_S, .IQ2_S},
	}) {
		qwen4_vk_hybrid_batched_parity(t, pair[0], pair[1])
	}
}

@(test)
test_qwen4_vk_hybrid_ensure_capacity_destroys_batch_and_accounts_peak :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.seq = 8192
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {max_seq = shape.seq, vram_total_bytes = 1 << 30}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	initial := executor.trunk_bind.max_seq
	if !testing.expect(t, initial < shape.seq && executor.residency.total_slabs > 0) {
		return
	}
	// Attach a minimal lazy batch holding a device buffer so ensure_capacity
	// must destroy it before allocating the new KV buffers and keep
	// `vram_accounted_bytes` exact.
	batch := new(Qwen4_Vk_Hybrid_Batch)
	batch.allocator = context.allocator
	batch_bytes := u64(1 << 20)
	if !testing.expect_value(t, qwen4_vk_hybrid_create_buffer(&executor, &batch.res_b, batch_bytes, .Device_Local), Qwen4_Vk_Hybrid_Error.None) {
		free(batch)
		return
	}
	executor.batch = batch

	target := min(shape.seq, initial*2)
	old_sizes, _ := qwen4_vk_hybrid_state_sizes(executor.weights, initial, executor.alignment)
	raw_in_vram := u64(executor.kv_kinds[.Index_Raw] == .Device_Local)
	old_kv := old_sizes[.K].bytes + old_sizes[.V].bytes + raw_in_vram*old_sizes[.Index_Raw].bytes + old_sizes[.Index_Pool].bytes
	new_sizes, new_state := qwen4_vk_hybrid_state_sizes(executor.weights, target, executor.alignment, kinds = executor.kv_kinds)
	new_kv := new_sizes[.K].bytes + new_sizes[.V].bytes + raw_in_vram*new_sizes[.Index_Raw].bytes + new_sizes[.Index_Pool].bytes
	qsa_delta: u64
	if executor.trunk_bind.qsa_scratch.handle != 0 && new_sizes[.Qsa_Scratch].bytes > executor.trunk_bind.qsa_scratch.size {
		qsa_delta += new_sizes[.Qsa_Scratch].bytes - executor.trunk_bind.qsa_scratch.size
	}
	if executor.trunk_bind.token_list.handle != 0 && new_sizes[.Token_List].bytes > executor.trunk_bind.token_list.size {
		qsa_delta += new_sizes[.Token_List].bytes - executor.trunk_bind.token_list.size
	}
	tokens := qwen4_vk_hybrid_resident_chunk(&executor)
	initial_scores, initial_list := qwen4_vk_hybrid_batch_qsa_words(&executor.weights.cfg, executor.kv_initial_rows, tokens)
	scores, list := qwen4_vk_hybrid_batch_qsa_words(&executor.weights.cfg, target, tokens)
	extra_words := max(scores+list-initial_scores-initial_list, 0)

	// Simulate prior MTP KV growth and set plan_budget_bytes so the transient
	// `old + new` peak shrinks the slab pool (while post-growth stays valid).
	mtp_extra := u64(4 << 20)
	executor.mtp_kv_growth_bytes = mtp_extra
	executor.residency.kv_ssm_bytes = saturating_add(executor.residency.kv_ssm_bytes, mtp_extra)
	executor.plan_budget_bytes = executor.residency.dense_bytes + new_state + u64(extra_words)*size_of(f32) + mtp_extra + old_kv + RESIDENCY_HEADROOM_BYTES
	accounted_before := executor.vram_accounted_bytes
	slab_bytes_before := u64(0)
	for chunk in executor.slab_pool {
		slab_bytes_before += chunk.size
	}
	if !testing.expect_value(t, qwen4_vk_hybrid_ensure_capacity(&executor, initial+1, 0), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	testing.expect(t, executor.batch == nil, "ensure_capacity must destroy the lazy batch workspace")
	testing.expect_value(t, executor.trunk_bind.max_seq, target)
	expected_post_kv_ssm := new_state + u64(extra_words)*size_of(f32) + mtp_extra
	testing.expect_value(t, executor.residency.kv_ssm_bytes, expected_post_kv_ssm)
	// The peak left no room for slabs; the old caches' space holds them again.
	regrown := executor.residency.total_slabs
	testing.expect_value(t, regrown, min(int(old_kv/executor.slab_stride), len(executor.residency.slabs)))
	testing.expect_value(t, executor.residency.slab_cap, regrown)
	slab_bytes_after := u64(0)
	for chunk in executor.slab_pool {
		slab_bytes_after += chunk.size
	}
	testing.expect_value(t, slab_bytes_after, u64(regrown)*executor.slab_stride)
	freed_slabs := slab_bytes_before - slab_bytes_after
	testing.expect(t, freed_slabs > 0, "transient old + new peak must shrink slab pool")
	testing.expect_value(t, executor.vram_accounted_bytes, accounted_before - batch_bytes - freed_slabs + new_kv - old_kv + qsa_delta)
	testing.expect(t, executor.trunk_bind.qsa_scratch.size >= new_sizes[.Qsa_Scratch].bytes)
	testing.expect(t, executor.trunk_bind.token_list.size >= new_sizes[.Token_List].bytes)
}
