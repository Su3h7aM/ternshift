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
import "core:mem"
import "core:os"
import "core:slice"
import "core:sys/posix"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import "vendor:vulkan"
import gguf "../gguf"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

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
	opts.profile = true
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
test_qwen4_vk_hybrid_device_limits :: proc(t: ^testing.T) {
	limits := vulkan.PhysicalDeviceLimits{
		maxComputeWorkGroupInvocations      = 1024,
		maxComputeWorkGroupSize             = {1024, 1, 1},
		maxPerStageDescriptorStorageBuffers = 16,
		maxDescriptorSetStorageBuffers      = 16,
		maxPerStageResources                = 16,
	}
	testing.expect(t, qwen4_vk_hybrid_device_limits_supported(limits, true))
	limits.maxComputeWorkGroupInvocations = 512
	testing.expect(t, !qwen4_vk_hybrid_device_limits_supported(limits, true))
	testing.expect(t, qwen4_vk_hybrid_device_limits_supported(limits, false))
	limits.maxComputeWorkGroupInvocations = 1024
	limits.maxComputeWorkGroupSize[0] = 512
	testing.expect(t, !qwen4_vk_hybrid_device_limits_supported(limits, true))
	limits.maxComputeWorkGroupSize[0] = 1024
	limits.maxPerStageDescriptorStorageBuffers = 15
	testing.expect(t, !qwen4_vk_hybrid_device_limits_supported(limits, true))
	limits.maxPerStageDescriptorStorageBuffers = 16
	limits.maxDescriptorSetStorageBuffers = 15
	testing.expect(t, !qwen4_vk_hybrid_device_limits_supported(limits, true))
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
test_qwen4_vk_hybrid_plan_keeps_only_live_slabs :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 1, 2, 4), "one-slab manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	if !testing.expect_value(t, manager.total_slabs, 1) {
		return
	}

	// All four selections miss and the last promotion evicts the first three.
	// Only the final occupant may be dispatched; the rest must stay on the CPU
	// even though their access was recorded as a promotion.
	experts := [4]u32{0, 1, 2, 3}
	accesses: [4]Residency_Access
	slabs: [4]int
	gpu_count, ok := qwen4_vk_hybrid_plan_routes(&manager, 0, experts[:], 1, accesses[:], slabs[:])
	if !testing.expect(t, ok, "plan must succeed") {
		return
	}
	testing.expect_value(t, gpu_count, 1)
	live := 0
	for slab, index in slabs {
		if slab < 0 {
			continue
		}
		live += 1
		testing.expect_value(t, slab, 0)
		testing.expect_value(t, int(manager.slabs[slab].expert), int(experts[index]))
		testing.expect_value(t, int(manager.slabs[slab].layer), 0)
	}
	testing.expect_value(t, live, 1)
	testing.expect_value(t, slabs[3], 0)
	testing.expect_value(t, accesses[0], Residency_Access.Promoted)
	testing.expect_value(t, slabs[0], -1)
	residency_manager_destroy(&manager)

	// Two slabs must accept two distinct experts whose occupants still match.
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 1, 4), "two-slab manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	gpu_count, ok = qwen4_vk_hybrid_plan_routes(&manager, 0, experts[:], 1, accesses[:], slabs[:])
	if !testing.expect(t, ok, "plan must succeed") {
		return
	}
	testing.expect_value(t, gpu_count, 2)
	seen: [2]int
	seen[0] = -1
	seen[1] = -1
	for slab, index in slabs {
		if slab < 0 {
			continue
		}
		testing.expect(t, slab == 0 || slab == 1, "slab index is live")
		testing.expectf(t, seen[slab] < 0, "slab %d is planned twice", slab)
		seen[slab] = index
		testing.expect_value(t, int(manager.slabs[slab].expert), int(experts[index]))
	}
}

@(test)
test_qwen4_vk_hybrid_plan_drops_expert_evicted_mid_route :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 1, 2, 4), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)

	// Expert 0 becomes resident on step 0.
	first := [1]u32{0}
	accesses: [2]Residency_Access
	slabs: [2]int
	_, _ = qwen4_vk_hybrid_plan_routes(&manager, 0, first[:], 0, accesses[:1], slabs[:1])
	testing.expect_value(t, slabs[0], 0)

	// On step 1 the route picks expert 0 again and expert 1; promoting expert 1
	// evicts expert 0, so its slot must fall back to the CPU.
	second := [2]u32{0, 1}
	gpu_count, ok := qwen4_vk_hybrid_plan_routes(&manager, 0, second[:], 1, accesses[:], slabs[:])
	if !testing.expect(t, ok, "plan must succeed") {
		return
	}
	testing.expect_value(t, gpu_count, 1)
	testing.expect_value(t, accesses[0], Residency_Access.Hit)
	testing.expect_value(t, accesses[1], Residency_Access.Promoted)
	testing.expect_value(t, slabs[0], -1)
	testing.expect_value(t, slabs[1], 0)
	testing.expect_value(t, int(manager.slabs[0].expert), 1)
}

@(test)
test_qwen4_vk_hybrid_promotion_uses_cpu_cost_in_shared_pool :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 1, 2, 2)) {
		return
	}
	defer residency_manager_destroy(&manager)
	scores := [4]f32{40, 0, 23, 0}
	testing.expect_value(t, residency_profile_seed_table(&manager, scores[:], 1), Residency_Profile_Error.None)
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 1)
	manager.decode_layers[0].cpu_ns_per_miss = 20_000
	manager.decode_layers[1].cpu_ns_per_miss = 40_000
	expert := [1]u32{0}
	testing.expect_value(t, residency_record_decode(&manager, 1, 0, 1, 1, 3, expert[:]), Residency_Access.Miss)
	testing.expect_value(t, residency_record_decode(&manager, 1, 0, 2, 1, 3, expert[:]), Residency_Access.Promoted)
}

@(test)
test_qwen4_vk_hybrid_promotion_hysteresis_blocks_cold_eviction :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 3, 8), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 3
	manager.max_promotions_per_step = 8

	// Seed a warm profile where layer 0 expert 0 (hits=20) and layer 1 expert 0
	// (hits=12) fill both slabs, while non-resident expert 1 has hits=4 (>= min_hits).
	scores := make([]f32, 24, context.temp_allocator)
	scores[0] = 20
	scores[8] = 12
	scores[1] = 4
	testing.expect(t, residency_profile_seed_table(&manager, scores, 1) == .None, "seed must succeed")
	testing.expect_value(t, residency_preload_into_manager(&manager, scores), 2)

	// Victim is layer 1 expert 0 (decayed hits=12; required = 12 + max(3, 3) = 15).
	// Routing expert 1 from hits=4 up to hits=14 must miss without evicting anything.
	experts := [1]u32{1}
	accesses: [1]Residency_Access
	slabs: [1]int
	for step in u64(1) ..= u64(10) {
		gpu_count, ok := qwen4_vk_hybrid_plan_routes(
			&manager, 0, experts[:], step, accesses[:], slabs[:],
			QWEN4_VK_HYBRID_DEFAULT_DECODE_MAX_PROMOTIONS_PER_TOKEN,
			QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
		)
		testing.expect(t, ok, "plan must succeed")
		testing.expect_value(t, gpu_count, 0)
		testing.expect_value(t, accesses[0], Residency_Access.Miss)
		testing.expect_value(t, slabs[0], -1)
	}
	testing.expect_value(t, manager.promotions, u64(0))
	testing.expect_value(t, manager.evictions, u64(0))
	testing.expect_value(t, manager.access[1].hits, u32(14))

	// On hit 15, candidate beats victim (12 + 3 = 15) and evicts layer 1 expert 0.
	gpu_count, ok := qwen4_vk_hybrid_plan_routes(
		&manager, 0, experts[:], 11, accesses[:], slabs[:],
		QWEN4_VK_HYBRID_DEFAULT_DECODE_MAX_PROMOTIONS_PER_TOKEN,
		QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect(t, ok, "plan must succeed")
	testing.expect_value(t, gpu_count, 1)
	testing.expect_value(t, accesses[0], Residency_Access.Promoted)
	testing.expect(t, slabs[0] >= 0, "promoted expert must receive a live slab")
	testing.expect_value(t, manager.promotions, u64(1))
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect(t, residency_slab_for(&manager, 0, 0) >= 0, "hotter slab must stay resident")
	testing.expect_value(t, residency_slab_for(&manager, 1, 0), -1)
}

@(test)
test_qwen4_vk_hybrid_promotion_hysteresis_decays_stale_victims :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 1, 1, 4), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 3

	scores := [4]f32{16, 5, 0, 0}
	testing.expect(t, residency_profile_seed_table(&manager, scores[:], 1) == .None, "seed must succeed")
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 1)
	manager.access[1].hits = 20

	// After 2 decay intervals (step 128), expert 0's decayed hits drop from 16 to 4.
	// With margin 3, required threshold is 4 + 3 = 7.
	experts := [1]u32{1}
	accesses: [1]Residency_Access
	slabs: [1]int
	// Hit 6 (below 7): must still miss.
	_, ok := qwen4_vk_hybrid_plan_routes(&manager, 0, experts[:], 2*RESIDENCY_DECAY_INTERVAL, accesses[:], slabs[:], 1, 3)
	testing.expect(t, ok)
	testing.expect_value(t, accesses[0], Residency_Access.Miss)
	testing.expect_value(t, manager.evictions, u64(0))

	// Hit 7 (meets 4 + 3): must promote and evict stale expert 0.
	gpu_count, ok2 := qwen4_vk_hybrid_plan_routes(&manager, 0, experts[:], 2*RESIDENCY_DECAY_INTERVAL+1, accesses[:], slabs[:], 1, 3)
	testing.expect(t, ok2)
	testing.expect_value(t, gpu_count, 1)
	testing.expect_value(t, accesses[0], Residency_Access.Promoted)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), 0)
	testing.expect_value(t, residency_slab_for(&manager, 0, 0), -1)
}

@(test)
test_qwen4_vk_hybrid_decode_upload_budget_caps_promotions_per_token :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 8, 4, 4), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	manager.max_promotions_per_step = 8

	// Four layers on the same decode token (step 10) with a budget of 1 promotion/token
	// must promote at most 1 expert total across all layers, even with free slabs.
	accesses: [2]Residency_Access
	slabs: [2]int
	experts := [2]u32{0, 1}
	for layer in 0 ..< 4 {
		_, ok := qwen4_vk_hybrid_plan_routes(&manager, layer, experts[:], 10, accesses[:], slabs[:], 1, 3)
		testing.expect(t, ok)
	}
	testing.expect_value(t, manager.promotions, u64(1))
	testing.expect_value(t, manager.used_slabs, 1)

	// Next decode token (step 11) gets a fresh budget of 1 promotion.
	for layer in 0 ..< 4 {
		_, ok := qwen4_vk_hybrid_plan_routes(&manager, layer, experts[:], 11, accesses[:], slabs[:], 1, 3)
		testing.expect(t, ok)
	}
	testing.expect_value(t, manager.promotions, u64(2))
	testing.expect_value(t, manager.used_slabs, 2)

	// Budget 0 (frozen) promotes nothing while still counting hits on resident slabs.
	hits_before := manager.expert_hits
	for layer in 0 ..< 4 {
		_, ok := qwen4_vk_hybrid_plan_routes(&manager, layer, experts[:], 12, accesses[:], slabs[:], 0, 3)
		testing.expect(t, ok)
	}
	testing.expect_value(t, manager.promotions, u64(2))
	testing.expect_value(t, manager.expert_hits, hits_before+2)
	// Caller's manager cap must be restored after every call.
	testing.expect_value(t, manager.max_promotions_per_step, 8)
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
		tiles := 33 if slots == 135_168 else 34
		sizes, _ := qwen4_vk_hybrid_state_sizes(&weights, slots, 256)
		testing.expect_value(t, sizes[.Index_Raw].layer_bytes, u64(slots*127)*size_of(f32))
		testing.expect_value(t, sizes[.Index_Pool].layer_bytes, u64(pools*127)*size_of(f32))
		testing.expect_value(t, sizes[.Qsa_Scratch].layer_bytes, u64(pools+tiles*256+2)*size_of(u32))
	}
}

@(test)
test_qwen4_vk_hybrid_gemv_plan_matches_shader_geometry :: proc(t: ^testing.T) {
	// IQ4_XS gate/up at the observed shape: 2048 columns, 512 rows.
	params, plan, ok := qwen4_vk_hybrid_gemv_plan(.IQ4_XS, 512, 2048, 0)
	testing.expect(t, ok, "IQ4_XS 512x2048 must plan")
	testing.expect_value(t, params.lanes_per_row_log2, u32(6))
	testing.expect_value(t, plan.groups[0], u32(128))
	// Q5_K down at the observed shape: 512 columns, 2048 rows.
	params, plan, ok = qwen4_vk_hybrid_gemv_plan(.Q5_K, 2048, 512, 0)
	testing.expect(t, ok, "Q5_K 2048x512 must plan")
	testing.expect_value(t, params.lanes_per_row_log2, u32(4))
	testing.expect_value(t, plan.groups[0], u32(128))
	// The narrow F32 router assigns a workgroup to each row.
	params, plan, ok = qwen4_vk_hybrid_gemv_plan(.F32, 256, 2048, 0)
	testing.expect(t, ok, "F32 256x2048 must plan")
	testing.expect_value(t, params.single_row, u32(1))
	testing.expect_value(t, plan.rows_per_workgroup, u32(1))
	testing.expect_value(t, plan.groups[0], u32(256))
	params, plan, ok = qwen4_vk_hybrid_gemv_plan(.F32, 2048, 2048, 0)
	testing.expect(t, ok, "F32 2048x2048 must plan")
	testing.expect_value(t, params.single_row, u32(0))
	testing.expect_value(t, plan.rows_per_workgroup, u32(4))
	testing.expect_value(t, plan.groups[0], u32(512))
	// A K-quant width that is not a whole 256-element block cannot be addressed.
	_, _, ok = qwen4_vk_hybrid_gemv_plan(.Q4_K, 512, 512+128, 0)
	testing.expect(t, !ok, "Q4_K must reject a partial superblock")
	// An output offset must stay inside the shader's 32-bit index space.
	_, _, ok = qwen4_vk_hybrid_gemv_plan(.F32, 8, 8, int(max(u32))-4)
	testing.expect(t, !ok, "output offset overflow must be rejected")
	// A grid past the device's maxComputeWorkGroupCount is rejected up front.
	params, plan, ok = qwen4_vk_hybrid_gemv_plan(.F32, 256, 2048, 0, {255, 1, 1})
	testing.expect(t, !ok, "a 256-group F32 plan must reject a 255-group limit")
	params, plan, ok = qwen4_vk_hybrid_gemv_plan(.F32, 256, 2048, 0, {256, 1, 1})
	testing.expect(t, ok, "a 256-group F32 plan must fit a 256-group limit")
	testing.expect_value(t, plan.groups, [3]u32{256, 1, 1})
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
test_qwen4_vk_hybrid_moe_parity_all_vram :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.residency.total_slabs, all_experts) {
		return
	}
	executor.residency_phase = .Prefill

	for step in 0 ..< 4 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, u64(step), 1.0e-4, false) {
				return
			}
			testing.expect_value(t, executor.counters.last_cpu_experts, 0)
			testing.expect_value(t, executor.counters.last_gpu_experts, fx.shape.top_k)
		}
	}
	stats := qwen4_vk_hybrid_stats(&executor)
	testing.expect(t, stats.expert_hits > 0, "all-VRAM routing must hit the slab pool")
	testing.expect(t, stats.used_slabs >= fx.shape.experts, "all-VRAM routing must fill most slabs")
	testing.expect(t, qwen4_vk_hybrid_vram_accounted_bytes(&executor) > 0, "VRAM accounting must be live")
}

@(test)
test_qwen4_vk_hybrid_moe_parity_mixed_split :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 2}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.residency.total_slabs, 2) {
		return
	}
	if executor.promotion_ring.timeline == 0 {
		fmt.println("skipping mixed decode routing: promotion ring unavailable")
		return
	}
	executor.decode_max_promotions_per_token = 1
	if !qwen4_vk_hybrid_run_case(t, &fx, &executor, 0, 1, 1.0e-4, false) {
		return
	}
	testing.expect_value(t, executor.counters.last_cpu_experts, fx.shape.top_k)
	if !testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None) ||
	   !qwen4_vk_hybrid_run_case(t, &fx, &executor, 0, 1, 1.0e-4, false) {
		return
	}
	testing.expect_value(t, executor.counters.last_gpu_experts, 1)
	testing.expect_value(t, executor.counters.last_cpu_experts, fx.shape.top_k-1)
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
test_qwen4_vk_hybrid_moe_eviction_contention :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 1}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.residency.total_slabs, 1) {
		return
	}
	if executor.promotion_ring.timeline == 0 {
		fmt.println("skipping decode eviction contention: promotion ring unavailable")
		return
	}
	manager := &executor.residency
	last_layer := fx.cfg.trunk_block_count-1
	if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, last_layer, 0, 0), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	residency_place_expert(manager, 0, last_layer, 0)
	executor.decode_max_promotions_per_token = 1
	for round in 0 ..< 4 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			step := u64(round*fx.cfg.trunk_block_count+layer)
			previous := manager.slabs[0]
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, step, 1.0e-4, false) {
				return
			}
			testing.expect_value(t, executor.counters.last_gpu_experts, 0)
			pending := manager.slabs[0]
			testing.expect_value(t, int(pending.layer), layer)
			testing.expect(t, residency_slab_upload_pending(manager, pending))
			testing.expect_value(t, residency_slab_for(manager, layer, int(pending.expert)), -1)
			testing.expect_value(t, residency_slab_for(manager, int(previous.layer), int(previous.expert)), -1)
			testing.expect_value(t, manager.fills_this_step, 0)
			testing.expect_value(t, manager.promotions_this_step, 1)
			if !testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			testing.expect_value(t, residency_slab_for(manager, layer, int(pending.expert)), 0)
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, step, 1.0e-4, false) {
				return
			}
			testing.expect_value(t, executor.counters.last_gpu_experts, 1)
			testing.expect_value(t, executor.counters.last_cpu_experts, fx.shape.top_k-1)
			testing.expect_value(t, residency_slab_for(manager, layer, int(pending.expert)), 0)
			testing.expect_value(t, manager.evictions, step+1)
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

@(test)
test_qwen4_vk_hybrid_moe_allocates_nothing :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	width := fx.shape.width
	input := make([]f32, width)
	defer delete(input)
	qwen4_vk_hybrid_test_input(input, 1)
	out := make([]f32, width)
	defer delete(out)
	if err := qwen4_vk_hybrid_moe_forward(&executor, 0, 1, input, out, &fx.scratch, &fx.pool); err != .None {
		testing.expectf(t, false, "warmup forward: %s", qwen4_vk_hybrid_error_string(err))
		return
	}

	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracker)
	defer {
		context.allocator = previous
		mem.tracking_allocator_destroy(&tracker)
	}
	for step in 2 ..< 5 {
		if err := qwen4_vk_hybrid_moe_forward(&executor, 0, u64(step), input, out, &fx.scratch, &fx.pool); err != .None {
			testing.expectf(t, false, "tracked forward: %s", qwen4_vk_hybrid_error_string(err))
			return
		}
	}
	testing.expect_value(t, tracker.total_allocation_count, 0)
}

// test_qwen4_vk_hybrid_decode_reuses_submissions pins the executor-owned
// submission slots of the pipelined M=1 decode: the dense lead, experts and
// next-layer command buffers and their fences are allocated once and reused by
// every layer and every token. If any of them were recreated per submit the
// handles would change and the reuse counts would stay at one.
@(test)
test_qwen4_vk_hybrid_decode_reuses_submissions :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if executor.promotion_ring.timeline == 0 {
		fmt.println("skipping promotion replay: promotion ring unavailable")
		return
	}

	// Snapshot the objects init allocated; nothing in a decode may replace them.
	initial: [QWEN4_VK_HYBRID_DECODE_SLOTS]vk.Command_Resources
	for slot, index in executor.decode_submits {
		testing.expectf(
			t,
			slot.buffer != nil && slot.fence != 0,
			"decode slot %d must own a command buffer and a fence after init",
			index,
		)
		initial[index] = slot
	}

	qwen4_state_reset(&fx.state)
	tokens := [2]i32{3, 5}
	first_logits := make([]f32, fx.cfg.vocab_size)
	defer delete(first_logits)
	for token, index in tokens {
		logits, step_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index)
		if !testing.expectf(t, step_err == .None, "decode step %d: %s", index, qwen4_vk_hybrid_error_string(step_err)) {
			return
		}
		if index == 0 {
			copy(first_logits, logits)
		}
	}
	if !testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect(t, executor.counters.uploads > 0, "decode must upload a promoted expert") {
		return
	}
	qwen4_state_reset(&fx.state)
	replayed, replay_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, tokens[0], 0,
	)
	testing.expect(t, replay_err == .None, "promotion replay must succeed")
	if replay_err == .None {
		check := qwen4_check_logits(replayed, first_logits)
		testing.expectf(t, check.cosine >= 0.9999, "promotion replay logits cosine %.9f", check.cosine)
	}

	for slot, index in executor.decode_submits {
		testing.expect(t, !slot.in_flight)
		testing.expectf(t, slot.buffer == initial[index].buffer, "decode slot %d must reuse its command buffer", index)
		testing.expectf(t, slot.fence == initial[index].fence, "decode slot %d must reuse its fence", index)
		// Each slot records at least once per token, so two tokens prove reuse.
		testing.expectf(
			t,
			slot.reuse_count >= u64(len(tokens)),
			"decode slot %d recorded %d times for %d tokens",
			index,
			slot.reuse_count,
			len(tokens),
		)
	}
	testing.expect_value(t, executor.counters.tokens, u64(len(tokens)+1))
}

// test_qwen4_vk_hybrid_freeze_promotions pins the decode-mode switch: once the
// slabs are warm, a frozen executor routes a promotion candidate to the CPU tier
// instead of copying it mid-token, keeps the pool untouched, still matches the
// reference block, and promotes again as soon as the freeze is lifted.
@(test)
test_qwen4_vk_hybrid_freeze_promotions :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 1}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if executor.promotion_ring.timeline == 0 {
		fmt.println("skipping freeze drain: promotion ring unavailable")
		return
	}

	if !qwen4_vk_hybrid_run_case(t, &fx, &executor, 0, 0, 1.0e-4, false) {
		return
	}
	testing.expect_value(t, executor.counters.uploads, u64(0))
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	uploads_before := executor.counters.uploads
	if !testing.expect_value(t, uploads_before, u64(1)) {
		return
	}

	for step in 1 ..< 4 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, u64(step), 1.0e-4, false) {
				return
			}
			testing.expect(t, executor.counters.last_cpu_experts > 0, "a frozen promotion must stay on the CPU tier")
		}
	}
	testing.expect_value(t, executor.counters.uploads, uploads_before)

	qwen4_vk_hybrid_set_freeze_promotions(&executor, false)
	if !qwen4_vk_hybrid_run_case(t, &fx, &executor, 1, 4, 1.0e-4, false) {
		return
	}
	testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None)
	testing.expect(t, executor.counters.uploads > uploads_before, "unfreezing must promote again")
}

@(test)
test_qwen4_vk_hybrid_init_destroy_releases_everything :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	previous := context.allocator
	width := fx.shape.width
	input := make([]f32, width)
	defer delete(input)
	qwen4_vk_hybrid_test_input(input, 1)
	out := make([]f32, width)
	defer delete(out)
	context.allocator = mem.tracking_allocator(&tracker)

	executor: Qwen4_Vk_Hybrid_Executor
	err := qwen4_vk_hybrid_init(&executor, &fx.weights, {vram_total_bytes = 1 << 30, slab_limit = 4})
	if err != .None {
		context.allocator = previous
		mem.tracking_allocator_destroy(&tracker)
		if err == .Vulkan || err == .Unsupported_Device {
			fmt.printfln("skipping hybrid device test: %s", qwen4_vk_hybrid_error_string(err))
			return
		}
		testing.expectf(t, false, "hybrid init: %s", qwen4_vk_hybrid_error_string(err))
		return
	}
	_ = qwen4_vk_hybrid_moe_forward(&executor, 0, 1, input, out, &fx.scratch, &fx.pool)
	qwen4_vk_hybrid_destroy(&executor)
	context.allocator = previous
	testing.expect_value(t, len(tracker.allocation_map), 0)
	testing.expect_value(t, tracker.current_memory_allocated, i64(0))
	mem.tracking_allocator_destroy(&tracker)
}

@(test)
test_qwen4_vk_hybrid_init_rejects_bad_arguments :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	err := qwen4_vk_hybrid_init(&executor, nil)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)

	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	// A block table that does not cover the trunk is rejected before any device
	// object exists.
	delete(fx.weights.blocks)
	fx.weights.blocks = nil
	err = qwen4_vk_hybrid_init(&executor, &fx.weights)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
}

// --- full 35B hybrid run --------------------------------------------------

// QWEN4_VK_HYBRID_MIN_COSINE_C1 / _C2 are the logit-parity floors of the
// hybrid run, calibrated per prompt. The saved hybrid artifact was produced
// by llama.cpp with `-ngl 99 -ncmoe 36`, i.e. the same CPU/Vulkan split this
// executor implements, so it is the apples-to-apples reference and the run
// gates on it when it exists; the CPU artifact is printed alongside for
// context. Mixing tiers changes the arithmetic of the experts that live in
// VRAM (a Vulkan GEMV multiplies dequantized weights by raw f32 activations
// while the CPU kernels quantize them first), which is why llama.cpp's own
// CPU backend scores only 0.994811 against its hybrid artifact on c1: the
// c1 floor of 0.994 sits just under that honest cross-tier agreement, while
// c2 keeps the stricter 0.997 floor (`QWEN4_PARITY_MIN_COSINE`) it has
// always met.
//
// Routing runs on the host, so the router's own divergence is tiny: the host
// dot4 kernel and the Wave64 F32 GEMV agree to 1.9e-6 on the logits and
// max|dweight| = 1e-7 on the renormalized weights, with identical ids on
// every slot (the run requires zero route mismatches and an argmax matching
// the reference). The remaining divergence is the GPU dense trunk itself:
// GEMV summation order for every projection and f32 KV/indexer caches where
// the CPU path narrows to f16, amplified over 40 layers into a cosine shift
// of a few 1e-3 on the sensitive prompt.
QWEN4_VK_HYBRID_MIN_COSINE_C1 :: 0.994
QWEN4_VK_HYBRID_MIN_COSINE_C2 :: QWEN4_PARITY_MIN_COSINE

// The full run reuses the loader fixture path, the reference logits roots and the
// prompt token ids the CPU parity test already pins.

// qwen4_vk_hybrid_full_enabled accepts the hybrid-specific gate as well as the
// shared Qwen4 gate, so either variable can opt the full run in.
@(private)
qwen4_vk_hybrid_full_enabled :: proc() -> bool {
	if qwen4_full_enabled() {
		return true
	}
	value, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_VK_FULL", context.allocator)
	if !found {
		return false
	}
	defer delete(value)
	return value != "" && value != "0"
}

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

@(test)
test_qwen4_vk_hybrid_argmax_reduce :: proc(t: ^testing.T) {
	// (ordered key, index) pairs; the larger key wins, ties keep the first group.
	partials := []u32{5, 10, 9, 2000, 9, 1000, 1, 3}
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(partials), 2000)
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(partials[:2]), 10)
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(nil), -1)
	invalid := []u32{0, 0, 0, 1024}
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(invalid), -1)
	token_zero := []u32{qwen4_mtp_vk_f32_to_ordered_key_test(-1), 0, 0, 1024}
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(token_zero), 0)
	// A negative logit's key is below every positive one but above a lower negative.
	neg_small := qwen4_mtp_vk_f32_to_ordered_key_test(-0.5)
	neg_big := qwen4_mtp_vk_f32_to_ordered_key_test(-2.0)
	both := []u32{neg_big, 1, neg_small, 7}
	testing.expect_value(t, qwen4_vk_hybrid_argmax_reduce(both), 7)
}

// qwen4_mtp_vk_f32_to_ordered_key_test mirrors the key map of lfm3_argmax.comp.
@(private)
qwen4_mtp_vk_f32_to_ordered_key_test :: proc(value: f32) -> u32 {
	bits := transmute(u32)value
	return (bits & 0x80000000) != 0 ? ~bits : bits | 0x80000000
}

// test_qwen4_vk_hybrid_argmax_matches_logits runs the same greedy stream through
// the logits path and the device argmax path of the real 35B model and requires
// identical tokens. It skips without the model, the opt-in flag or a GPU.
@(test)
test_qwen4_vk_hybrid_argmax_matches_logits :: proc(t: ^testing.T) {
	if !qwen4_vk_hybrid_full_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		return
	}
	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	state, state_err := qwen4_state_init(&weights, 64)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "matmul scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	executor: Qwen4_Vk_Hybrid_Executor
	init_err := qwen4_vk_hybrid_init(&executor, &weights, {})
	if init_err == .Vulkan || init_err == .Unsupported_Device {
		fmt.printfln("skipping hybrid argmax parity: %s (%v)", qwen4_vk_hybrid_error_string(init_err), executor.last_vk_error)
		return
	}
	if !testing.expectf(t, init_err == .None, "hybrid init: %s", qwen4_vk_hybrid_error_string(init_err)) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect(t, executor.trunk_enabled, "the GPU trunk is required for the device argmax") {
		return
	}

	STEPS :: 6
	want: [STEPS]i32
	got: [STEPS]i32
	token := i32(1)
	qwen4_state_reset(&state)
	for step in 0 ..< STEPS {
		logits, err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, token, step)
		if !testing.expectf(t, err == .None, "logits step %d: %s", step, qwen4_vk_hybrid_error_string(err)) {
			return
		}
		token = i32(qwen4_argmax(logits))
		want[step] = token
	}
	token = 1
	qwen4_state_reset(&state)
	for step in 0 ..< STEPS {
		next, err := qwen4_vk_hybrid_forward_token_argmax(&weights, &state, &scratch, &pool, &executor, token, step)
		if !testing.expectf(t, err == .None, "argmax step %d: %s", step, qwen4_vk_hybrid_error_string(err)) {
			return
		}
		token = next
		got[step] = token
	}
	testing.expectf(t, want == got, "device argmax tokens %v differ from logits argmax %v", got, want)
}

@(test)
test_qwen4_vk_hybrid_full :: proc(t: ^testing.T) {
	if !qwen4_vk_hybrid_full_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		return
	}

	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)

	STATE_SLOTS :: 256
	state, state_err := qwen4_state_init(&weights, STATE_SLOTS)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)

	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "matmul scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	executor: Qwen4_Vk_Hybrid_Executor
	vram_before := qwen4_vk_hybrid_vram_used_bytes()
	init_err := qwen4_vk_hybrid_init(&executor, &weights, {profile = true})
	if init_err == .Vulkan || init_err == .Unsupported_Device {
		fmt.printfln("skipping hybrid full run: %s (%v)", qwen4_vk_hybrid_error_string(init_err), executor.last_vk_error)
		return
	}
	if !testing.expectf(t, init_err == .None, "hybrid init: %s", qwen4_vk_hybrid_error_string(init_err)) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	vram_after_init := qwen4_vk_hybrid_vram_used_bytes()
	// Route agreement is cheap to verify and is the first thing a parity run
	// loses when a near-tie in the top-k flips: check it on the parity prompts,
	// then turn the check off for the benchmark so its cost is not measured.
	executor.verify_route = true

	testing.expectf(t, executor.trunk_enabled, "the observed 35B model must enable the DEVICE_LOCAL GPU trunk")
	fmt.printf(
		"[qwen4-hybrid] trunk_device=%v dense_trunk=%.1f MiB state_est=%.1f MiB host_reclaimed=%.1f MiB\n",
		executor.trunk_enabled,
		f64(executor.trunk_dense_bytes)/(1 << 20),
		f64(executor.layout.kv_ssm_vram_bytes)/(1 << 20),
		f64(executor.host_reclaimed_bytes)/(1 << 20),
	)
	layout := executor.layout
	fmt.printf(
		"[qwen4-hybrid] vram_budget=%.1f MiB dense=%.1f MiB slab=%.3f MiB slabs=%d accounted=%.1f MiB\n",
		f64(layout.vram_budget_bytes)/(1 << 20),
		f64(layout.dense_vram_bytes)/(1 << 20),
		f64(layout.expert_slab_bytes)/(1 << 20),
		layout.total_slabs,
		f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20),
	)
	if warmup_err := qwen4_vk_hybrid_warmup(&executor); warmup_err != .None {
		testing.expectf(t, false, "warmup: %s", qwen4_vk_hybrid_error_string(warmup_err))
		return
	}
	qwen4_vk_hybrid_profile_reset(&executor)

	fixtures := [2]Qwen4_Full_Fixture {
		{"c1", "qwen_hybrid_c1"},
		{"c2", "qwen_hybrid_c2"},
	}
	reference_roots := [2]string{QWEN4_FULL_LOGITS_ROOT, QWEN4_FULL_CPU_REFERENCE_ROOT}
	reference_labels := [2]string{"baseline", "cpu"}
	for fixture in fixtures {
		tokens_path := fmt.tprintf("%s/%s/%s-tokens.bin", QWEN4_FULL_LOGITS_ROOT, fixture.directory, QWEN4_FULL_REFERENCE_STEM)
		if !os.exists(tokens_path) {
			quality_fixtures_skip(t, fmt.tprintf("qwen4 hybrid %s prompt tokens", fixture.name), tokens_path)
			return
		}
		tokens, tokens_ok := qwen4_read_i32_file(tokens_path)
		if !testing.expectf(t, tokens_ok, "%s: unreadable reference tokens at %s", fixture.name, tokens_path) {
			continue
		}
		defer delete(tokens)
		if !testing.expectf(t, len(tokens)+QWEN4_FULL_GENERATED_TOKENS <= STATE_SLOTS, "%s: prompt does not fit the state", fixture.name) {
			continue
		}
		qwen4_state_reset(&state)
		prefill_start := time.now()
		logits, prefill_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, tokens, 0)
		prefill_seconds := time.duration_seconds(time.since(prefill_start))
		if !testing.expectf(t, prefill_err == .None, "%s: hybrid forward: %s", fixture.name, qwen4_vk_hybrid_error_string(prefill_err)) {
			continue
		}
		if !testing.expectf(t, len(logits) == weights.cfg.vocab_size, "%s: forward returned %d logits", fixture.name, len(logits)) {
			continue
		}
		gated := false
		for label, root_index in reference_labels {
			path := fmt.tprintf("%s/%s/%s.bin", reference_roots[root_index], fixture.directory, QWEN4_FULL_REFERENCE_STEM)
			if !os.exists(path) {
				continue
			}
			reference, reference_ok := qwen4_read_f32_file(path)
			if !testing.expectf(t, reference_ok, "%s: reference %s is unreadable at %s", fixture.name, label, path) {
				continue
			}
			if len(reference) != weights.cfg.vocab_size {
				testing.expectf(t, false, "%s: reference %s has %d logits", fixture.name, label, len(reference))
				delete(reference)
				continue
			}
			check := qwen4_check_logits(logits, reference)
			fmt.printf(
				"[qwen4-hybrid] %s/%s cosine=%.9f argmax=%d ref_argmax=%d max_diff=%.6f top=%v ref_top=%v\n",
				fixture.name,
				label,
				check.cosine,
				check.argmax,
				check.want_argmax,
				check.max_diff,
				check.top,
				check.reference_top,
			)
			if !gated {
				gated = true
				cosine_floor := QWEN4_VK_HYBRID_MIN_COSINE_C2
				if fixture.name == "c1" {
					cosine_floor = QWEN4_VK_HYBRID_MIN_COSINE_C1
				}
				testing.expectf(t, check.cosine > cosine_floor, "%s/%s: cosine %.9f is below %.4f", fixture.name, label, check.cosine, cosine_floor)
				testing.expectf(t, check.argmax == check.want_argmax, "%s/%s: argmax %d does not match the reference %d", fixture.name, label, check.argmax, check.want_argmax)
			}
			delete(reference)
		}
		if !gated {
			quality_fixtures_skip(t, fmt.tprintf("qwen4 hybrid %s logits", fixture.name), QWEN4_FULL_LOGITS_ROOT)
		}
		prefill_rate := f64(0)
		if prefill_seconds > 0 {
			prefill_rate = f64(len(tokens))/prefill_seconds
		}
		fmt.printf("[qwen4-hybrid] %s tokens=%d pp=%.3f tok/s\n", fixture.name, len(tokens), prefill_rate)

		next := i32(qwen4_argmax(logits))
		generated_start := time.now()
		first_token_seconds := f64(0)
		for step in 0 ..< QWEN4_FULL_GENERATED_TOKENS {
			position := len(tokens)+step
			step_logits, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next, position)
			if !testing.expectf(t, step_err == .None, "%s: generation step %d failed", fixture.name, step) {
				break
			}
			if step == 0 {
				first_token_seconds = prefill_seconds+time.duration_seconds(time.since(generated_start))
			}
			next = i32(qwen4_argmax(step_logits))
		}
		generated_seconds := time.duration_seconds(time.since(generated_start))
		generation_rate := f64(0)
		if generated_seconds > 0 {
			generation_rate = f64(QWEN4_FULL_GENERATED_TOKENS)/generated_seconds
		}
		fmt.printf(
			"[qwen4-hybrid] %s tg=%.3f tok/s ttft=%.1f ms\n",
			fixture.name,
			generation_rate,
			first_token_seconds*1000.0,
		)
	}

	executor.verify_route = false
	// Host routing is checked against `cpu.qwen4_moe_route` on every MoE block of
	// both parity fixtures; a single flipped slot would mean the fast dot kernel
	// disagrees with the reference router.
	route_counters := qwen4_vk_hybrid_counters(&executor)
	testing.expectf(
		t,
		route_counters.route_mismatches == 0,
		"host routing disagrees with the reference router on %d slots",
		route_counters.route_mismatches,
	)

	// The PP128/TG32 benchmark uses the c2 prompt repeated to 128 tokens, which
	// keeps the reference prompt's distribution while covering the requested
	// depth. TTFT is the prefill plus the first sampled step.
	c2_tokens_path := fmt.tprintf(
		"%s/%s/%s-tokens.bin",
		QWEN4_FULL_LOGITS_ROOT,
		fixtures[1].directory,
		QWEN4_FULL_REFERENCE_STEM,
	)
	c2_tokens, c2_ok := qwen4_read_i32_file(c2_tokens_path)
	if c2_ok && len(c2_tokens) > 0 {
		defer delete(c2_tokens)
		prompt := make([]i32, 128)
		defer delete(prompt)
		for &token, index in prompt {
			token = c2_tokens[index%len(c2_tokens)]
		}
		qwen4_state_reset(&state)
		qwen4_vk_hybrid_profile_reset(&executor)
		prefill_start := time.now()
		_, prompt_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, prompt, 0)
		prefill_seconds := time.duration_seconds(time.since(prefill_start))
		if testing.expectf(t, prompt_err == .None, "pp128 forward: %s", qwen4_vk_hybrid_error_string(prompt_err)) {
			// The 128-token prefill already promoted the prompt's hot experts, so
			// freeze the policy for decode: a new promotion is a synchronous 1.8 MiB
			// upload in the middle of a token, while the CPU tier streams a missed
			// expert at memory bandwidth. The frozen candidates are counted as CPU
			// experts in the summary below.
			qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
			// Warm steady-state decode only from here: reset the stage
			// profile so the tg32 breakdown below carries no prefill or
			// cold-NVMe promotion costs.
			qwen4_vk_hybrid_profile_reset(&executor)
			next := i32(qwen4_argmax(state.scratch.logits))
			generation_start := time.now()
			first_token_seconds := f64(0)
			for step in 0 ..< 32 {
				_, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next, len(prompt)+step)
				if !testing.expectf(t, step_err == .None, "tg32 step %d failed", step) {
					break
				}
				if step == 0 {
					first_token_seconds = prefill_seconds+time.duration_seconds(time.since(generation_start))
				}
				next = i32(qwen4_argmax(state.scratch.logits))
			}
			generation_seconds := time.duration_seconds(time.since(generation_start))
			pp := f64(len(prompt))/prefill_seconds
			tg := f64(0)
			if generation_seconds > 0 {
				tg = f64(32)/generation_seconds
			}
			pes := qwen4_vk_hybrid_stats(&executor)
			profile := qwen4_vk_hybrid_profile(&executor)
			fmt.printf(
				"[qwen4-hybrid] pp128=%.3f tok/s tg32=%.3f tok/s ttft=%.1f ms peak_rss=%.1f MiB vram_delta=%.1f MiB l1_hit=%.4f accounted=%.1f MiB\n",
				pp,
				tg,
				first_token_seconds*1000.0,
				f64(qwen4_peak_rss_kib())/1024.0,
				(f64(qwen4_vk_hybrid_vram_used_bytes())-f64(vram_before))/(1 << 20),
				pes.hits_ratio,
				f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20),
			)
			counters := qwen4_vk_hybrid_counters(&executor)
			fmt.printf(
				"[qwen4-hybrid] vram_after_init_delta=%.1f MiB slabs_used=%d/%d promotions=%d evictions=%d gpu_experts=%d cpu_experts=%d uploads=%d route_mismatches=%d\n",
				(f64(vram_after_init)-f64(vram_before))/(1 << 20),
				pes.used_slabs,
				pes.total_slabs,
				pes.promotions,
				pes.evictions,
				counters.gpu_experts,
				counters.cpu_experts,
				counters.uploads,
				counters.route_mismatches,
			)
			forwards := max(profile.forwards, 1)
			head_ns := profile.head_ns+profile.logits_ns
			fmt.printf(
				"[qwen4-hybrid] stage_us/token trunk=%.1f route=%.1f gpu_experts=%.1f cpu_experts=%.1f combine=%.1f lmhead=%.1f | upload=%.1f wait=%.1f moe=%.1f\n",
				f64(profile.trunk_ns)/f64(forwards)/1000.0,
				f64(profile.route_ns)/f64(forwards)/1000.0,
				f64(profile.gpu_experts_ns)/f64(forwards)/1000.0,
				f64(profile.cpu_experts_ns)/f64(forwards)/1000.0,
				f64(profile.combine_ns)/f64(forwards)/1000.0,
				f64(head_ns)/f64(forwards)/1000.0,
				f64(profile.upload_ns)/f64(forwards)/1000.0,
				f64(profile.wait_ns)/f64(forwards)/1000.0,
				f64(profile.moe_ns)/f64(forwards)/1000.0,
			)
			// Speed is reported, not gated: concurrent workers can jitter a
			// single timing pass. Correctness, routing and the VRAM envelope
			// are hard gates. The envelope is asserted on the at-init delta
			// (and printed end-of-run delta above): over a long contended run
			// other GPU clients legitimately grow the device total, which is
			// not this executor's allocation.
			vram_init_delta_mib := (f64(vram_after_init)-f64(vram_before))/(1 << 20)
			testing.expectf(t, vram_init_delta_mib < 4800.0, "VRAM delta at init %.1f MiB exceeds the 4,800 MiB envelope", vram_init_delta_mib)
			testing.expectf(t, f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20) < 4800.0, "accounted VRAM %.1f MiB exceeds the 4,800 MiB envelope", f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20))
		}
	}
}

// test_qwen4_vk_hybrid_batched_scratch_and_no_router_upload pins the decode
// layout: the routed experts share per-slot, 256-byte-aligned gate/up/SwiGLU
// scratch with a slot-bound down set per slab, and the host-only router never
// gets a device copy.
@(test)
test_qwen4_vk_hybrid_batched_scratch_and_no_router_upload :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	top_k := fx.shape.top_k
	testing.expect_value(t, executor.batch_slots, top_k)
	testing.expect(t, executor.slot_stride%QWEN4_VK_HYBRID_SLOT_ALIGN_FLOATS == 0, "slot stride must stay 256-byte aligned")
	testing.expect(t, executor.slot_stride >= fx.cfg.expert_ff_len, "slots must not overlap")
	need := u64((executor.slot_stride*(top_k-1) + fx.cfg.expert_ff_len)*size_of(f32))
	testing.expect(t, executor.buffers.expert_gate.size >= need, "gate scratch must hold every slot")
	testing.expect(t, executor.buffers.expert_up.size >= need, "up scratch must hold every slot")
	testing.expect(t, executor.buffers.expert_swiglu.size >= need, "swiglu scratch must hold every slot")
	buffers := &executor.buffers
	for buffer in ([4]^vk.Buffer{&buffers.expert_gate, &buffers.expert_up, &buffers.expert_swiglu, &buffers.expert_outputs}) {
		testing.expect_value(t, buffer.kind, vk.Buffer_Kind.Device_Local)
		testing.expect(t, buffer.mapped == nil)
	}
	for buffer in ([5]^vk.Buffer{&buffers.input, &buffers.gpu_weights, &buffers.shared_out, &buffers.shared_gate, &buffers.batched_table}) {
		testing.expect_value(t, buffer.kind, vk.Buffer_Kind.Device_Mapped)
		testing.expect(t, buffer.mapped != nil)
	}
	for &slab in executor.slabs {
		for slot in 0 ..< top_k {
			testing.expect(t, slab.down_slots[slot] != 0, "every slot needs a bound down set")
		}
	}
	for &layer in executor.layers {
		testing.expect_value(t, layer.weights[int(Qwen4_Vk_Hybrid_Dense.Router)].size, u64(0))
	}
}

// test_qwen4_vk_hybrid_reset_zero_fills_device_caches checks that an all-zero
// host cache clears a dirty device buffer with a GPU fill and that non-zero data
// still goes through the staged upload.
@(test)
test_qwen4_vk_hybrid_reset_zero_fills_device_caches :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, QWEN4_VK_HYBRID_SMALL, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	count :: 64
	device: vk.Buffer
	if err := qwen4_vk_hybrid_create_buffer(&executor, &device, count*size_of(u16), .Host_Visible); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer vk.destroy_buffer(&executor.ctx, &device)
	cells := slice.from_ptr((^u16)(device.mapped), count)
	for &cell in cells {
		cell = 7
	}

	zeros: [count]u16
	err := qwen4_vk_hybrid_reset_or_upload_f16(&executor, &device, 0, zeros[:], size_of(u16))
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	for cell in cells {
		if cell != 0 {
			testing.expect(t, false, "zero host cache must clear the device region")
			break
		}
	}

	ones: [count]u16
	for &value in ones {
		value = 0x3C00 // f16 1.0
	}
	err = qwen4_vk_hybrid_reset_or_upload_f16(&executor, &device, 0, ones[:], size_of(u16))
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	for cell in cells {
		if cell != 0x3c00 {
			testing.expect(t, false, "non-zero host cache must still be uploaded")
			break
		}
	}
}

// test_qwen4_vk_hybrid_moe_parity_wide_route routes more experts than one batch
// group holds, so a full group and a partial one must both match the CPU block.
@(test)
test_qwen4_vk_hybrid_moe_parity_wide_route :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_SMALL
	shape.experts = 12
	shape.top_k = 10
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_fixture_init(&fx, shape, .F32, .F32), "fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)

	executor: Qwen4_Vk_Hybrid_Executor
	all_experts := fx.cfg.trunk_block_count*shape.experts
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	testing.expect_value(t, executor.batch_slots, QWEN4_VK_HYBRID_BATCH_SLOTS)
	executor.residency_phase = .Prefill

	most_gpu := 0
	for step in 0 ..< 8 {
		for layer in 0 ..< fx.cfg.trunk_block_count {
			if !qwen4_vk_hybrid_run_case(t, &fx, &executor, layer, u64(step), 1.0e-4, false) {
				return
			}
			most_gpu = max(most_gpu, executor.counters.last_gpu_experts)
		}
	}
	testing.expect(t, most_gpu > QWEN4_VK_HYBRID_BATCH_SLOTS, "the second batch group must have run on the GPU")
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
test_qwen4_matrix_dispatch :: proc(t: ^testing.T) {
	for dtype in tensor.DType {
		kernel, ok := qwen4_vk_hybrid_dtype_kernel(dtype)
		weight := dtype != .I32 && dtype != .U32
		testing.expect_value(t, ok, weight)
		testing.expect_value(t, qwen4_matrix_dtype(dtype), weight)
		testing.expect_value(t, slice.contains(QWEN4_PROJECTION_DTYPES[:], dtype), weight)
		testing.expect_value(t, qwen4_vk_hybrid_batch_gemm_capable(kernel, 256), weight)
		_, _, planned := qwen4_vk_hybrid_gemv_plan(kernel, 128, 256, 0)
		testing.expect_value(t, planned, weight)
		if weight {
			testing.expect_value(t, kernel, dtype)
			expected_row := tensor.dtype_byte_size(dtype, 256)
			if dtype == .Q8_0 {
				expected_row = 256 / quant.QK8_0 * quant.Q8_0_GPU_BLOCK_BYTES
			}
			testing.expect_value(t, qwen4_vk_hybrid_gemv_read_bytes(kernel, 128, 256, 1, 1), u64(128*expected_row+1024))
			_, _, partial := qwen4_vk_hybrid_gemv_plan(kernel, 128, 255, 0)
			testing.expect(t, !partial)
		}
	}
	testing.expect_value(t, qwen4_matrix_shader("gemv_expert", .IQ4_NL, "_down"), "gemv_expert_iq4_nl_down.spv")
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.F16, .Q4_0, .Q8_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.None)
	testing.expect_value(t, qwen4_vk_hybrid_batched_format(.F16, .F16, .Q8_K, 2048, 512), Qwen4_Vk_Hybrid_Batched_Format.IQ)
	batch: Qwen4_Vk_Hybrid_Batch
	batch.offload_slots = 1
	for dtype in ([3]tensor.DType{.F16, .Q4_0, .Q8_K}) {
		batch.gemm_pipes[int(dtype)].pipeline = 1
	}
	testing.expect(t, qwen4_vk_hybrid_batch_offload_capable(&batch, .F16, .Q4_0, .Q8_K, 2048, 512))
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .F16, .Q4_0, .Q8_K, 2048, 384))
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

@(test)
test_qwen4_vk_hybrid_batched_lane_plan_matches_per_expert :: proc(t: ^testing.T) {
	// The batched shaders reuse the per-expert lane split and rows per
	// workgroup, so each row folds in the same order on both paths. At the
	// observed shape that is 128 workgroups per expert in x for both phases.
	for kernel in ([]Qwen4_Vk_Hybrid_Gemv{.IQ4_XS, .Q4_K, .IQ3_S}) {
		params, plan, ok := qwen4_vk_hybrid_gemv_plan(kernel, 512, 2048, 0)
		testing.expect(t, ok, "gate/up must plan")
		testing.expect_value(t, params.lanes_per_row_log2, u32(6))
		batched, err := vk.gemv_plan_make(512, plan.rows_per_workgroup, 7, QWEN4_VK_HYBRID_GEMV_UNBOUNDED_GRID)
		testing.expect_value(t, err, vk.Gemv_Plan_Error.None)
		testing.expect_value(t, batched.groups, [3]u32{128, 7, 1})
	}
	params, plan, ok := qwen4_vk_hybrid_gemv_plan(.Q5_K, 2048, 512, 0)
	testing.expect(t, ok, "down must plan")
	testing.expect_value(t, params.lanes_per_row_log2, u32(4))
	batched, err := vk.gemv_plan_make(2048, plan.rows_per_workgroup, 7, QWEN4_VK_HYBRID_GEMV_UNBOUNDED_GRID)
	testing.expect_value(t, err, vk.Gemv_Plan_Error.None)
	testing.expect_value(t, batched.groups, [3]u32{128, 7, 1})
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
test_qwen4_vk_hybrid_batched_parity_iq4_xs :: proc(t: ^testing.T) {
	qwen4_vk_hybrid_batched_parity(t, .IQ4_XS)
}

@(test)
test_qwen4_vk_hybrid_batched_parity_q4_k :: proc(t: ^testing.T) {
	qwen4_vk_hybrid_batched_parity(t, .Q4_K)
}

@(test)
test_qwen4_vk_hybrid_batched_parity_iq3_s :: proc(t: ^testing.T) {
	qwen4_vk_hybrid_batched_parity(t, .IQ3_S, .IQ3_S)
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

// test_qwen4_vk_hybrid_gdn_decode_grid pins the M=1 GDN decode dispatch grid
// (`48` conv+norm WGs, `4 x n_v_heads = 128` recurrent state WGs, `32` norm
// WGs for the 16/32/128 Qwen4 geometry) and rejects unsupported shapes.
@(test)
test_qwen4_vk_hybrid_gdn_decode_grid :: proc(t: ^testing.T) {
	grid, ok := qwen4_vk_hybrid_gdn_decode_grid(16, 32, 128)
	testing.expect(t, ok, "16/32/128 Qwen4 geometry must plan")
	testing.expect_value(t, grid.conv_groups, u32(48))
	testing.expect_value(t, grid.state_x, u32(4))
	testing.expect_value(t, grid.state_y, u32(32))
	testing.expect_value(t, grid.state_x*grid.state_y, u32(128))
	testing.expect_value(t, grid.norm_groups, u32(32))

	small, small_ok := qwen4_vk_hybrid_gdn_decode_grid(4, 4, 128)
	testing.expect(t, small_ok, "1:1 head ratio must plan")
	testing.expect_value(t, small.conv_groups, u32(8))
	testing.expect_value(t, small.state_x, u32(4))
	testing.expect_value(t, small.state_y, u32(4))
	testing.expect_value(t, small.norm_groups, u32(4))

	// Unsupported head dims, non-positive heads, and non-divisible ratios fail.
	_, bad_dim := qwen4_vk_hybrid_gdn_decode_grid(16, 32, 64)
	testing.expect(t, !bad_dim, "head_dim != 128 must reject")
	_, bad_ratio := qwen4_vk_hybrid_gdn_decode_grid(16, 24, 128)
	testing.expect(t, !bad_ratio, "non-multiple v_heads must reject")
	_, bad_zero := qwen4_vk_hybrid_gdn_decode_grid(0, 32, 128)
	testing.expect(t, !bad_zero, "zero qk heads must reject")
	_, bad_v := qwen4_vk_hybrid_gdn_decode_grid(16, 0, 128)
	testing.expect(t, !bad_v, "zero v heads must reject")
}

// test_qwen4_vk_hybrid_kv_capacity_growth pins the physical KV capacity
// rules: the requested context is only a ceiling, the first allocation is the
// small initial window, and growth doubles (or aligns to the needed rows
// when the doubled cache exceeds the free VRAM).
@(test)
test_qwen4_vk_hybrid_kv_capacity_growth :: proc(t: ^testing.T) {
	// Initial rows: default window, clamped to the ceiling; an explicit
	// request wins; a ceiling below the window allocates exactly the ceiling.
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256000, 0), QWEN4_VK_HYBRID_KV_INITIAL_ROWS)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256000, 0, (5 << 30)-1), 1024)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256000, 0, 5 << 30), QWEN4_VK_HYBRID_KV_INITIAL_ROWS)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256, 0, 4 << 30), 256)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(4096, 128, 4 << 30), 128)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256000, 512), 512)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(512, 0), 512)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(256000, 999999), 256000)
	testing.expect_value(t, qwen4_vk_hybrid_kv_initial_rows(0, 0), 1)

	// Growth with no known budget doubles, never above the ceiling.
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 4096, 256000, 100, 0, false), 4096)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 4097, 256000, 100, 0, false), 8192)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(200000, 200001, 256000, 100, 0, false), 256000)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 100000, 256000, 100, 0, false), 100000)

	// With a budget that cannot hold the doubled cache, growth takes only
	// the needed rows rounded up to the alignment.
	ROW :: u64(1024)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 4097, 256000, ROW, 5000*ROW, true), 8192)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 5000, 256000, ROW, 6000*ROW, true), 8192)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(4096, 4097, 256000, ROW, 2*ROW*1024, true), 8192)

	// Peak-aware free-bytes planning switches from geometric doubling to
	// aligned steps when `old + doubled` exceeds the plan budget on an 8 GiB
	// card, while 16 GiB and 32 GiB cards still double cleanly.
	dense := u64(2600) << 20
	qwen4_row := u64(24) << 10 // ~24 KiB/row f16 KV + indexer across 10 attn layers
	old_64k := u64(65536) * qwen4_row
	perf_8g := os_profile_vram_total_used_ceiling(.Performance, u64(8) << 30)
	perf_16g := os_profile_vram_total_used_ceiling(.Performance, u64(16) << 30)
	perf_32g := os_profile_vram_total_used_ceiling(.Performance, u64(32) << 30)
	free_8g := qwen4_vk_hybrid_kv_grow_free_bytes(perf_8g, dense, old_64k, 0)
	free_16g := qwen4_vk_hybrid_kv_grow_free_bytes(perf_16g, dense, old_64k, 0)
	free_32g := qwen4_vk_hybrid_kv_grow_free_bytes(perf_32g, dense, old_64k, 0)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(65536, 65537, 256000, qwen4_row, free_8g, true), 65536 + QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(65536, 65537, 256000, qwen4_row, free_16g, true), 131072)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_rows(65536, 65537, 256000, qwen4_row, free_32g, true), 131072)
	// Prior MTP KV growth reduces the remaining free bytes accordingly.
	mtp_extra := u64(300) << 20
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_free_bytes(perf_8g, dense, old_64k, mtp_extra), free_8g - mtp_extra)
	testing.expect_value(t, qwen4_vk_hybrid_kv_grow_free_bytes(dense, dense, old_64k, 0), u64(0))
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
	old_kv := old_sizes[.K].bytes + old_sizes[.V].bytes + old_sizes[.Index_Raw].bytes + old_sizes[.Index_Pool].bytes
	new_sizes, new_state := qwen4_vk_hybrid_state_sizes(executor.weights, target, executor.alignment)
	new_kv := new_sizes[.K].bytes + new_sizes[.V].bytes + new_sizes[.Index_Raw].bytes + new_sizes[.Index_Pool].bytes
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

// test_qwen4_vk_hybrid_gpu_router_budget_and_fallback pins the VRAM budget
// gate and CPU fallback rules for the exact F32 GPU router (~80 MiB across 40
// Qwen4 layers).
@(test)
test_qwen4_vk_hybrid_gpu_router_budget_and_fallback :: proc(t: ^testing.T) {
	// 40 layers * (256 * 2048 * 4 + 16B tail) = 83,886,720 bytes (~80.0 MiB).
	router_bytes := u64(40)*(u64(256*2048)*size_of(f32)+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES)
	reserved := u64(2500) << 20
	state_est := u64(256) << 20
	budget := QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES

	testing.expect(
		t,
		qwen4_vk_hybrid_gpu_router_fits(true, 256, 2048, router_bytes, reserved, state_est, budget),
		"80 MiB F32 router must fit in default 4600 MiB budget",
	)

	// Exact boundary fits; one byte short falls back to CPU router.
	exact := reserved+router_bytes+state_est+RESIDENCY_HEADROOM_BYTES
	testing.expect(
		t,
		qwen4_vk_hybrid_gpu_router_fits(true, 256, 2048, router_bytes, reserved, state_est, exact),
		"exact budget boundary must fit",
	)
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(true, 256, 2048, router_bytes, reserved, state_est, exact-1),
		"tight VRAM must fall back to CPU router",
	)

	// CPU trunk, env override, >256 experts, non-multiple-of-4 width, or zero
	// router bytes must all disable the GPU router cleanly.
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(false, 256, 2048, router_bytes, reserved, state_est, budget),
		"CPU trunk must not enable GPU router",
	)
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(true, 256, 2048, router_bytes, reserved, state_est, budget, true),
		"env override must disable GPU router",
	)
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(true, 257, 2048, router_bytes, reserved, state_est, budget),
		"experts > 256 must disable GPU router",
	)
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(true, 256, 2050, router_bytes, reserved, state_est, budget),
		"width not divisible by 4 must disable GPU router",
	)
	testing.expect(
		t,
		!qwen4_vk_hybrid_gpu_router_fits(true, 256, 2048, 0, reserved, state_est, budget),
		"zero router bytes must disable GPU router",
	)
}

@(test)
test_qwen4_vk_hybrid_router_mode_selection :: proc(t: ^testing.T) {
	EXPERTS :: 256
	WIDTH :: 2048
	LAYERS :: 40
	q8_bytes := u64(LAYERS)*qwen4_vk_hybrid_q8_router_bytes(EXPERTS, WIDTH)
	f32_bytes := u64(LAYERS)*(u64(EXPERTS*WIDTH)*size_of(f32)+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES)
	testing.expect_value(t, q8_bytes, u64(LAYERS)*(u64(EXPERTS*WIDTH/quant.QK8_0)*quant.Q8_0_GPU_BLOCK_BYTES+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES))
	testing.expect(t, q8_bytes < f32_bytes)
	budget := q8_bytes+RESIDENCY_HEADROOM_BYTES
	fast_fits := qwen4_vk_hybrid_gpu_router_fits(true, EXPERTS, WIDTH, q8_bytes, 0, 0, budget)
	exact_fits := qwen4_vk_hybrid_gpu_router_fits(true, EXPERTS, WIDTH, f32_bytes, 0, 0, budget)
	fast_over_budget := qwen4_vk_hybrid_gpu_router_fits(true, EXPERTS, WIDTH, q8_bytes, 0, 0, budget-1)
	testing.expect_value(t, qwen4_vk_hybrid_router_mode(true, fast_fits), Qwen4_Router_Mode.Q8_0_GPU)
	testing.expect_value(t, qwen4_vk_hybrid_router_mode(true, fast_over_budget), Qwen4_Router_Mode.Q8_0_Host)
	testing.expect_value(t, qwen4_vk_hybrid_router_mode(false, exact_fits), Qwen4_Router_Mode.F32_Host)
	testing.expect_value(t, qwen4_vk_hybrid_router_mode(false, true), Qwen4_Router_Mode.F32_GPU)
}

// test_qwen4_vk_hybrid_gdn_decode_parity verifies `shaders/qwen4_gdn_decode.comp`
// (3-pass, 128 WGs, 1.25 KiB LDS) matches `shaders/qwen4_gdn_trunk.comp`
// (`n_tokens = 1`) on output, updated `conv_state`, and updated `recurrent_state`
// for the full 16/32/128 Qwen4 geometry. Skips cleanly without a Wave64 GPU.
@(test)
test_qwen4_vk_hybrid_gdn_decode_parity :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GDN decode parity test: %v", err)
		return
	}
	defer vk.vk_destroy(&ctx)
	props: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(ctx.physical_device, &props)
	if props.limits.maxComputeWorkGroupInvocations < 128 {
		fmt.printfln("skipping GDN decode parity test: requires >=128 invocations")
		return
	}

	trunk_shader, trunk_shader_err := vk.load_shader("gdn_verify.spv", ctx = &ctx)
	if trunk_shader_err != .None {
		fmt.printfln("skipping GDN decode parity test: %v", trunk_shader_err)
		return
	}
	defer vk.destroy_shader(&trunk_shader)
	decode_shader, decode_shader_err := vk.load_shader("gdn_decode.spv", ctx = &ctx)
	if decode_shader_err != .None {
		fmt.printfln("skipping GDN decode parity test: %v", decode_shader_err)
		return
	}
	defer vk.destroy_shader(&decode_shader)

	trunk_pipe, trunk_pipe_err := vk.create_compute_pipeline(&ctx, trunk_shader, 10, u32(size_of(Qwen4_Vk_Hybrid_Gdn_Trunk_Params)))
	if !testing.expect_value(t, trunk_pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &trunk_pipe)
	decode_pipe, decode_pipe_err := vk.create_compute_pipeline(&ctx, decode_shader, 10, u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params)))
	if !testing.expect_value(t, decode_pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &decode_pipe)

	N_QK :: 16
	N_V :: 32
	HEAD_DIM :: 128
	KERNEL :: 4
	QK_DIM :: N_QK * HEAD_DIM
	V_DIM :: N_V * HEAD_DIM
	CONV_IN :: 2*QK_DIM + 2*V_DIM
	CONV_CH :: 2*QK_DIM + V_DIM
	CONV_HIST :: (KERNEL - 1) * CONV_CH
	STATE_ELEMS :: N_V * HEAD_DIM * HEAD_DIM

	rng := Qwen4_Vk_Hybrid_Rng{state = 0x6D4D_EC0D_E12B}
	fill_random :: proc(dst: []f32, rng: ^Qwen4_Vk_Hybrid_Rng, low, high: f32) {
		for &v in dst {
			v = qwen4_vk_hybrid_rand(rng, low, high)
		}
	}

	conv_in_init := make([]f32, CONV_IN)
	defer delete(conv_in_init)
	conv_state_init := make([]f32, CONV_HIST)
	defer delete(conv_state_init)
	conv_weight := make([]f32, CONV_CH*KERNEL)
	defer delete(conv_weight)
	beta_alpha := make([]f32, 2*N_V)
	defer delete(beta_alpha)
	ssm_a := make([]f32, N_V)
	defer delete(ssm_a)
	dt_bias := make([]f32, N_V)
	defer delete(dt_bias)
	rec_init := make([]f32, STATE_ELEMS)
	defer delete(rec_init)
	norm_w := make([]f32, HEAD_DIM)
	defer delete(norm_w)

	fill_random(conv_in_init, &rng, -0.5, 0.5)
	fill_random(conv_state_init, &rng, -0.5, 0.5)
	fill_random(conv_weight, &rng, -0.3, 0.3)
	fill_random(beta_alpha, &rng, -1.0, 1.0)
	fill_random(ssm_a, &rng, -0.5, -0.05)
	fill_random(dt_bias, &rng, -0.5, 0.5)
	fill_random(rec_init, &rng, -0.2, 0.2)
	fill_random(norm_w, &rng, 0.5, 1.5)

	make_buf :: proc(t: ^testing.T, ctx: ^vk.Compute_Context, elems: int) -> (buf: vk.Buffer, ok: bool) {
		b, err := vk.create_buffer(ctx, u64(elems)*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
		if !testing.expect_value(t, err, vk.Vk_Error.None) {
			return {}, false
		}
		return b, true
	}

	b_conv_in, ok0 := make_buf(t, &ctx, CONV_IN)
	b_conv_state, ok1 := make_buf(t, &ctx, CONV_HIST)
	b_conv_w, ok2 := make_buf(t, &ctx, len(conv_weight))
	b_beta, ok3 := make_buf(t, &ctx, len(beta_alpha))
	b_ssm_a, ok4 := make_buf(t, &ctx, len(ssm_a))
	b_dt_bias, ok5 := make_buf(t, &ctx, len(dt_bias))
	b_rec, ok6 := make_buf(t, &ctx, STATE_ELEMS)
	b_norm, ok7 := make_buf(t, &ctx, HEAD_DIM)
	b_out, ok8 := make_buf(t, &ctx, V_DIM)
	b_snap, ok9 := make_buf(t, &ctx, STATE_ELEMS)
	defer vk.destroy_buffer(&ctx, &b_conv_in)
	defer vk.destroy_buffer(&ctx, &b_conv_state)
	defer vk.destroy_buffer(&ctx, &b_conv_w)
	defer vk.destroy_buffer(&ctx, &b_beta)
	defer vk.destroy_buffer(&ctx, &b_ssm_a)
	defer vk.destroy_buffer(&ctx, &b_dt_bias)
	defer vk.destroy_buffer(&ctx, &b_rec)
	defer vk.destroy_buffer(&ctx, &b_norm)
	defer vk.destroy_buffer(&ctx, &b_out)
	defer vk.destroy_buffer(&ctx, &b_snap)
	if !(ok0 && ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9) {
		return
	}

	mem.copy(b_conv_w.mapped, raw_data(conv_weight), len(conv_weight)*size_of(f32))
	mem.copy(b_beta.mapped, raw_data(beta_alpha), len(beta_alpha)*size_of(f32))
	mem.copy(b_ssm_a.mapped, raw_data(ssm_a), len(ssm_a)*size_of(f32))
	mem.copy(b_dt_bias.mapped, raw_data(dt_bias), len(dt_bias)*size_of(f32))
	mem.copy(b_norm.mapped, raw_data(norm_w), len(norm_w)*size_of(f32))

	arena, arena_err := vk.descriptor_arena_create(&ctx, 1, 10)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	defer vk.descriptor_arena_destroy(&ctx, &arena)

	bufs := [10]^vk.Buffer{
		&b_conv_in,
		&b_conv_state,
		&b_conv_w,
		&b_beta,
		&b_ssm_a,
		&b_dt_bias,
		&b_rec,
		&b_norm,
		&b_out,
		&b_snap,
	}
	set, set_err := vk.descriptor_arena_bind(&ctx, &arena, &trunk_pipe, bufs[:])
	if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
		return
	}

	// Run reference: qwen4_gdn_trunk (n_tokens = 1).
	mem.copy(b_conv_in.mapped, raw_data(conv_in_init), CONV_IN*size_of(f32))
	mem.copy(b_conv_state.mapped, raw_data(conv_state_init), CONV_HIST*size_of(f32))
	mem.copy(b_rec.mapped, raw_data(rec_init), STATE_ELEMS*size_of(f32))
	{
		cmd, cmd_err := vk.cmd_begin(&ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		params := Qwen4_Vk_Hybrid_Gdn_Trunk_Params{base = {
			n_qk_heads  = N_QK,
			n_v_heads   = N_V,
			head_dim    = HEAD_DIM,
			kernel_size = KERNEL,
			n_tokens    = 1,
			eps         = 1.0e-5,
		}}
		vk.cmd_bind_pipeline(&cmd, &trunk_pipe)
		qwen4_vk_hybrid_bind_set(&cmd, &trunk_pipe, set)
		vk.cmd_push_constants(&cmd, &trunk_pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, N_QK)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}
	}
	want_out := make([]f32, V_DIM)
	defer delete(want_out)
	want_conv := make([]f32, CONV_HIST)
	defer delete(want_conv)
	want_rec := make([]f32, STATE_ELEMS)
	defer delete(want_rec)
	mem.copy(raw_data(want_out), b_out.mapped, V_DIM*size_of(f32))
	mem.copy(raw_data(want_conv), b_conv_state.mapped, CONV_HIST*size_of(f32))
	mem.copy(raw_data(want_rec), b_rec.mapped, STATE_ELEMS*size_of(f32))

	// Run candidate: qwen4_gdn_decode (3 passes).
	mem.copy(b_conv_in.mapped, raw_data(conv_in_init), CONV_IN*size_of(f32))
	mem.copy(b_conv_state.mapped, raw_data(conv_state_init), CONV_HIST*size_of(f32))
	mem.copy(b_rec.mapped, raw_data(rec_init), STATE_ELEMS*size_of(f32))
	{
		grid, grid_ok := qwen4_vk_hybrid_gdn_decode_grid(N_QK, N_V, HEAD_DIM)
		if !testing.expect(t, grid_ok, "decode grid must plan") {
			return
		}
		cmd, cmd_err := vk.cmd_begin(&ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
			base = {
				n_qk_heads  = N_QK,
				n_v_heads   = N_V,
				head_dim    = HEAD_DIM,
				kernel_size = KERNEL,
				n_tokens    = 1,
				eps         = 1.0e-5,
			},
		}
		vk.cmd_bind_pipeline(&cmd, &decode_pipe)
		qwen4_vk_hybrid_bind_set(&cmd, &decode_pipe, set)
		vk.cmd_push_constants(&cmd, &decode_pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, grid.conv_groups)
		vk.cmd_barrier_compute(&cmd)

		params.operation = 1
		vk.cmd_push_constants(&cmd, &decode_pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, grid.state_x, grid.state_y)
		vk.cmd_barrier_compute(&cmd)

		params.operation = 2
		vk.cmd_push_constants(&cmd, &decode_pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, grid.norm_groups)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}
	}
	got_out := make([]f32, V_DIM)
	defer delete(got_out)
	got_conv := make([]f32, CONV_HIST)
	defer delete(got_conv)
	got_rec := make([]f32, STATE_ELEMS)
	defer delete(got_rec)
	mem.copy(raw_data(got_out), b_out.mapped, V_DIM*size_of(f32))
	mem.copy(raw_data(got_conv), b_conv_state.mapped, CONV_HIST*size_of(f32))
	mem.copy(raw_data(got_rec), b_rec.mapped, STATE_ELEMS*size_of(f32))

	out_err := qwen4_vk_hybrid_max_error(got_out, want_out)
	conv_err := qwen4_vk_hybrid_max_error(got_conv, want_conv)
	rec_err := qwen4_vk_hybrid_max_error(got_rec, want_rec)
	testing.expectf(t, out_err <= 1.0e-5, "gdn_decode output max err %g", out_err)
	testing.expectf(t, conv_err <= 1.0e-6, "gdn_decode conv_state max err %g", conv_err)
	testing.expectf(t, rec_err <= 1.0e-5, "gdn_decode recurrent_state max err %g", rec_err)
}

// test_qwen4_vk_hybrid_gpu_router_parity verifies the exact F32 GPU router
// (`gemv_f32.spv` + `moe_route_single.spv`) matches the CPU F32 router
// (`qwen4_router_cpu_route_batch`) on top-8 ids and renormalized weights at
// Qwen4 dimensions (256 experts, width 2048). Skips cleanly without a Wave64 GPU.
@(test)
test_qwen4_vk_hybrid_gpu_router_parity :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU router parity test: %v", err)
		return
	}
	defer vk.vk_destroy(&ctx)

	gemv_shader, gemv_shader_err := vk.load_shader("gemv_f32.spv", ctx = &ctx)
	if gemv_shader_err != .None {
		fmt.printfln("skipping GPU router parity test: %v", gemv_shader_err)
		return
	}
	defer vk.destroy_shader(&gemv_shader)
	route_shader, route_shader_err := vk.load_shader("moe_route_single.spv", ctx = &ctx)
	if route_shader_err != .None {
		fmt.printfln("skipping GPU router parity test: %v", route_shader_err)
		return
	}
	defer vk.destroy_shader(&route_shader)

	gemv_pipe, gemv_pipe_err := vk.create_compute_pipeline(&ctx, gemv_shader, 3, u32(size_of(Qwen4_Vk_Hybrid_Gemv_Params)))
	if !testing.expect_value(t, gemv_pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &gemv_pipe)
	route_pipe, route_pipe_err := vk.create_compute_pipeline(&ctx, route_shader, 3, u32(size_of(Qwen4_Vk_Hybrid_Route_Params)))
	if !testing.expect_value(t, route_pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &route_pipe)

	EXPERTS :: 256
	WIDTH :: 2048
	TOP_K :: 8

	rng := Qwen4_Vk_Hybrid_Rng{state = 0x5200_7E12_B12B}
	weights := make([]f32, EXPERTS*WIDTH)
	defer delete(weights)
	input := make([]f32, WIDTH)
	defer delete(input)
	for &v in weights {
		v = qwen4_vk_hybrid_rand(&rng, -0.25, 0.25)
	}
	for &v in input {
		v = qwen4_vk_hybrid_rand(&rng, -0.5, 0.5)
	}

	cpu_ids := make([]i32, TOP_K)
	defer delete(cpu_ids)
	cpu_weights := make([]f32, TOP_K)
	defer delete(cpu_weights)
	cpu_logits := make([]f32, EXPERTS)
	defer delete(cpu_logits)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	if !testing.expect(
		t,
		qwen4_router_cpu_route_batch(weights, input, 1, WIDTH, EXPERTS, TOP_K, cpu_ids, cpu_weights, cpu_logits, &pool),
		"CPU router must succeed",
	) {
		return
	}

	b_w, e0 := vk.create_buffer(&ctx, u64(len(weights))*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	b_x, e1 := vk.create_buffer(&ctx, u64(len(input))*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	b_logits, e2 := vk.create_buffer(&ctx, u64(EXPERTS)*size_of(f32), .Device_Local, {.STORAGE_BUFFER})
	b_ids, e3 := vk.create_buffer(&ctx, u64(TOP_K)*size_of(u32), .Host_Visible, {.STORAGE_BUFFER})
	b_wts, e4 := vk.create_buffer(&ctx, u64(TOP_K)*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	defer vk.destroy_buffer(&ctx, &b_w)
	defer vk.destroy_buffer(&ctx, &b_x)
	defer vk.destroy_buffer(&ctx, &b_logits)
	defer vk.destroy_buffer(&ctx, &b_ids)
	defer vk.destroy_buffer(&ctx, &b_wts)
	if !(testing.expect_value(t, e0, vk.Vk_Error.None) &&
		testing.expect_value(t, e1, vk.Vk_Error.None) &&
		testing.expect_value(t, e2, vk.Vk_Error.None) &&
		testing.expect_value(t, e3, vk.Vk_Error.None) &&
		testing.expect_value(t, e4, vk.Vk_Error.None)) {
		return
	}
	mem.copy(b_w.mapped, raw_data(weights), len(weights)*size_of(f32))
	mem.copy(b_x.mapped, raw_data(input), len(input)*size_of(f32))

	arena, arena_err := vk.descriptor_arena_create(&ctx, 2, 6)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	defer vk.descriptor_arena_destroy(&ctx, &arena)

	gemv_bufs := [3]^vk.Buffer{&b_w, &b_x, &b_logits}
	gemv_set, gemv_set_err := vk.descriptor_arena_bind(&ctx, &arena, &gemv_pipe, gemv_bufs[:])
	if !testing.expect_value(t, gemv_set_err, vk.Vk_Error.None) {
		return
	}
	route_bufs := [3]^vk.Buffer{&b_logits, &b_ids, &b_wts}
	route_set, route_set_err := vk.descriptor_arena_bind(&ctx, &arena, &route_pipe, route_bufs[:])
	if !testing.expect_value(t, route_set_err, vk.Vk_Error.None) {
		return
	}

	gemv_params, gemv_plan, gemv_ok := qwen4_vk_hybrid_gemv_plan(.F32, EXPERTS, WIDTH, 0, ctx.caps.max_compute_workgroup_count)
	if !testing.expect(t, gemv_ok, "F32 router GEMV must plan") {
		return
	}
	route_params := Qwen4_Vk_Hybrid_Route_Params{
		experts      = EXPERTS,
		top_k        = TOP_K,
		renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR,
	}

	cmd, cmd_err := vk.cmd_begin(&ctx)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return
	}
	vk.cmd_bind_pipeline(&cmd, &gemv_pipe)
	qwen4_vk_hybrid_bind_set(&cmd, &gemv_pipe, gemv_set)
	vk.cmd_push_constants(&cmd, &gemv_pipe, &gemv_params, u32(size_of(gemv_params)))
	vk.cmd_dispatch_gemv(&cmd, gemv_plan)
	vk.cmd_barrier_compute(&cmd)
	vk.cmd_bind_pipeline(&cmd, &route_pipe)
	qwen4_vk_hybrid_bind_set(&cmd, &route_pipe, route_set)
	vk.cmd_push_constants(&cmd, &route_pipe, &route_params, u32(size_of(route_params)))
	vk.cmd_dispatch(&cmd, 1)
	vk.cmd_barrier_host_read(&cmd)
	if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
		return
	}

	gpu_ids: [TOP_K]u32
	gpu_weights: [TOP_K]f32
	mem.copy(&gpu_ids[0], b_ids.mapped, TOP_K*size_of(u32))
	mem.copy(&gpu_weights[0], b_wts.mapped, TOP_K*size_of(f32))
	for slot in 0 ..< TOP_K {
		testing.expect_value(t, gpu_ids[slot], u32(cpu_ids[slot]))
		delta := math.abs(gpu_weights[slot]-cpu_weights[slot])
		testing.expectf(t, delta <= 1.0e-5, "GPU router slot %d weight delta %g", slot, delta)
	}
}

@(test)
test_qwen4_vk_qsa_dispatch_groups_only_heads_sharing_kv :: proc(t: ^testing.T) {
	cfg := Qwen4_Config{head_count = 16, head_count_kv = 2}
	groups, full, split := qwen4_vk_qsa_dispatch_shape(&cfg, 256)
	when QWEN4_VK_F32_KV {
		testing.expect_value(t, [3]u32{groups, full, split}, [3]u32{16, 4, 5})
	} else {
		testing.expect_value(t, [3]u32{groups, full, split}, [3]u32{2, 12, 13})
		groups, full, split = qwen4_vk_qsa_dispatch_shape(&cfg, 256, decode = false)
		testing.expect_value(t, [3]u32{groups, full, split}, [3]u32{4, 10, 11})
		cfg.head_count_kv = 4
		groups, full, split = qwen4_vk_qsa_dispatch_shape(&cfg, 256)
		testing.expect_value(t, [3]u32{groups, full, split}, [3]u32{4, 10, 11})
		cfg.head_count_kv = 8
		groups, full, split = qwen4_vk_qsa_dispatch_shape(&cfg, 256)
		testing.expect_value(t, [3]u32{groups, full, split}, [3]u32{16, 4, 5})
	}
}

@(test)
test_qwen4_vk_gemv_fused_silu_parity :: proc(t: ^testing.T) {
	testing.expect(t, qwen4_vk_hybrid_gemv_supports_fused_silu(.F32, 16))
	testing.expect(t, qwen4_vk_hybrid_gemv_supports_fused_silu(.BF16, 16))
	testing.expect(t, qwen4_vk_hybrid_gemv_supports_fused_silu(.Q8_0, 16))
	testing.expect(t, !qwen4_vk_hybrid_gemv_supports_fused_silu(.Q4_K, 16))
	testing.expect(t, !qwen4_vk_hybrid_gemv_supports_fused_silu(.F32, 0))

	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("[qwen4-vk-hybrid] skipped fused SiLU GEMV parity: Vulkan unavailable (%v)", err)
		return
	}
	defer vk.vk_destroy(&ctx)

	LOW_RANK :: 12
	STREAMS :: 4
	ROWS :: LOW_RANK + STREAMS
	COLS :: 64

	x: [COLS]f32
	for &value, i in x {
		value = f32((i%11)-5) * 0.125
	}
	w_f32: [ROWS * COLS]f32
	for row in 0 ..< ROWS {
		for col in 0 ..< COLS {
			w_f32[row*COLS+col] = f32(((row*17 + col*7) % 19) - 9) * 0.0625
		}
	}

	Case :: struct {
		kernel: Qwen4_Vk_Hybrid_Gemv,
		shader: string,
		dtype:  tensor.DType,
		tol:    f32,
	}
	cases := [?]Case{
		{.F32, "gemv_f32.spv", .F32, 1e-5},
		{.BF16, "gemv_bf16.spv", .BF16, 2e-2},
		{.Q8_0, "gemv_q8_0.spv", .Q8_0, 2e-2},
	}

	act_buf, act_err := vk.create_buffer(&ctx, size_of(x), .Host_Visible, {.STORAGE_BUFFER})
	if !testing.expect_value(t, act_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &act_buf)
	copy(slice.from_ptr((^f32)(act_buf.mapped), COLS), x[:])

	out_buf, out_err := vk.create_buffer(&ctx, ROWS*size_of(f32), .Readback, {.STORAGE_BUFFER})
	if !testing.expect_value(t, out_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &out_buf)

	arena, arena_err := vk.descriptor_arena_create(&ctx, 4, 12)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	defer vk.descriptor_arena_destroy(&ctx, &arena)

	for tc in cases {
		shader, shader_err := vk.load_shader(tc.shader, ctx = &ctx)
		if shader_err == .Shader_Not_Found {
			fmt.printfln("[qwen4-vk-hybrid] skipped fused SiLU GEMV parity: %s missing", tc.shader)
			return
		}
		if !testing.expect_value(t, shader_err, vk.Vk_Error.None) {
			return
		}
		defer vk.destroy_shader(&shader)

		pipe, pipe_err := vk.create_compute_pipeline(&ctx, shader, 3, u32(size_of(Qwen4_Vk_Hybrid_Gemv_Params)))
		if !testing.expect_value(t, pipe_err, vk.Vk_Error.None) {
			return
		}
		defer vk.destroy_compute_pipeline(&ctx, &pipe)

		row_bytes := tensor.dtype_byte_size(tc.dtype, COLS)
		if tc.dtype == .Q8_0 {
			row_bytes = COLS / quant.QK8_0 * quant.Q8_0_GPU_BLOCK_BYTES
		}
		weight_bytes := make([]u8, row_bytes*ROWS)
		defer delete(weight_bytes)
		#partial switch tc.dtype {
		case .F32:
			copy(weight_bytes, mem.slice_to_bytes(w_f32[:]))
		case .BF16:
			bf := slice.reinterpret([]u16, weight_bytes)
			for v, i in w_f32 {
				bf[i] = u16(transmute(u32)v >> 16)
			}
		case .Q8_0:
			// Each weight is an integer multiple of 1/16, so f16 scale = 1/16 (0x2c00)
			// encodes every entry losslessly into Q8_0.
			blocks_per_row := COLS / quant.QK8_0
			for row in 0 ..< ROWS {
				for blk in 0 ..< blocks_per_row {
					dst := weight_bytes[row*row_bytes + blk*quant.Q8_0_GPU_BLOCK_BYTES:][:quant.Q8_0_GPU_BLOCK_BYTES]
					dst[0] = 0x00
					dst[1] = 0x2c
					// Pad sentinel: the kernel must ignore bytes 2..4.
					dst[2] = 0xee
					dst[3] = 0xee
					for k in 0 ..< quant.QK8_0 {
						q := i8(math.round_f32(w_f32[row*COLS + blk*quant.QK8_0 + k] * 16.0))
						dst[4 + k] = u8(q)
					}
				}
			}
		case:
			unreachable()
		}

		w_buf, w_err := vk.create_buffer(&ctx, u64(len(weight_bytes)), .Host_Visible, {.STORAGE_BUFFER})
		if !testing.expect_value(t, w_err, vk.Vk_Error.None) {
			return
		}
		defer vk.destroy_buffer(&ctx, &w_buf)
		mem.copy(w_buf.mapped, raw_data(weight_bytes), len(weight_bytes))

		set, set_err := vk.descriptor_arena_allocate(&ctx, &arena, &pipe)
		if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
			return
		}
		bufs := [3]^vk.Buffer{&w_buf, &act_buf, &out_buf}
		if !testing.expect_value(t, vk.update_descriptor_buffers(&ctx, set, bufs[:]), vk.Vk_Error.None) {
			return
		}

		params, plan, plan_ok := qwen4_vk_hybrid_gemv_plan(tc.kernel, ROWS, COLS, 0, ctx.caps.max_compute_workgroup_count)
		if !testing.expect(t, plan_ok) {
			return
		}
		if tc.kernel == .F32 {
			params.lanes_per_row_log2 = u32(LOW_RANK)
		} else {
			params.lanes_per_row_log2 |= u32(LOW_RANK) << 8
		}

		cmd, cmd_err := vk.cmd_begin(&ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		vk.cmd_bind_pipeline(&cmd, &pipe)
		dset := set
		vulkan.CmdBindDescriptorSets(cmd.buffer, .COMPUTE, pipe.layout, 0, 1, &dset, 0, nil)
		vk.cmd_push_constants(&cmd, &pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch_gemv(&cmd, plan)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}

		got := slice.from_ptr((^f32)(out_buf.mapped), ROWS)
		for row in 0 ..< ROWS {
			dot: f32
			for col in 0 ..< COLS {
				dot += w_f32[row*COLS+col] * x[col]
			}
			want := dot / (1.0 + math.exp_f32(-dot)) if row < LOW_RANK else dot
			diff := math.abs(got[row] - want)
			testing.expectf(t, diff <= tc.tol, "%v row %d: got %.6f want %.6f (diff %.6f)", tc.kernel, row, got[row], want, diff)
		}
	}
}
