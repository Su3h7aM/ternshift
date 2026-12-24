package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import "core:time"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// Verification and timing for the fast CPU MoE runners.
//
// The parity cases pin the property the runners exist for: streaming the missed
// experts as one fused pass must agree with the sequential per-expert reference
// the decode path uses, for every dispatch shape, every supported expert dtype
// and both the single-token and bucketed entry points. The allocation case pins
// the zero-alloc contract of the runners themselves. The timed case is skipped
// in `-debug` builds, where an unoptimized stream rate would say nothing.

// ---------------------------------------------------------------------------
// Expert tensor fixtures
// ---------------------------------------------------------------------------

// Moe_Cpu_Fixture owns the routed-expert tensors of `layers` blocks. The payload
// bytes are deterministic per expert, so a runner that reads the wrong expert
// slice cannot accidentally match the reference.
@(private)
Moe_Cpu_Fixture :: struct {
	dim:      int,
	ff:       int,
	experts:  int,
	blocks:   []Qwen4_Block_Weights,
	payloads: [][]u8,
	infos:    []^gguf.Tensor,
}

// moe_cpu_fixture_blocks fills `data` with valid, seed-dependent blocks of
// `dtype`. The block scales are chosen so one decoded element is a fraction of
// a unit: the parity cases compare two f32 passes, and a synthetic weight whose
// terms are orders of magnitude larger than their sum would only measure
// cancellation noise. The values still differ per expert, so a runner that
// reads the wrong slice cannot match the reference.
@(private)
moe_cpu_fixture_blocks :: proc(data: []u8, dtype: tensor.DType, salt: int) {
	#partial switch dtype {
	case .Q2_K, .Q3_K, .Q2_0:
		for &value, index in data {
			value = u8((index*37 + index/11*19 + salt*29)%256)
		}
		#partial switch dtype {
		case .Q2_K:
			for &block in slice.reinterpret([]quant.Block_Q2_K, data) {
				block.d = quant.f32_to_f16(0.001)
				block.dmin = quant.f32_to_f16(0.002)
			}
		case .Q3_K:
			for &block in slice.reinterpret([]quant.Block_Q3_K, data) {
				block.d = quant.f32_to_f16(0.0005)
			}
		case .Q2_0:
			for &block in slice.reinterpret([]quant.Block_Q2_0, data) {
				block.d = quant.f32_to_f16(0.01)
			}
		}
	case .Q4_K:
		for &block, index in slice.reinterpret([]quant.Block_Q4_K, data) {
			block.d = quant.f32_to_f16(0.0002)
			block.dmin = quant.f32_to_f16(0.0001)
			for j in 0..<quant.K_SCALE_SIZE {
				block.scales[j] = u8((index*37+j*13+salt*29)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((index*53+j*29+salt*11)%256)
			}
		}
	case .Q5_K:
		for &block, index in slice.reinterpret([]quant.Block_Q5_K, data) {
			block.d = quant.f32_to_f16(0.0001)
			block.dmin = quant.f32_to_f16(0.00005)
			for j in 0..<quant.K_SCALE_SIZE {
				block.scales[j] = u8((index*41+j*19+salt*23)%256)
			}
			for j in 0..<quant.QK_K/8 {
				block.qh[j] = u8((index*61+j*7+salt*17)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((index*59+j*23+salt*13)%256)
			}
		}
	case .IQ4_XS:
		for &block, index in slice.reinterpret([]quant.Block_IQ4_XS, data) {
			block.d = quant.f32_to_f16(0.00006)
			block.scales_h = u16((index*0x1234+salt*0x0456+0x4321)&0xffff)
			for j in 0..<quant.QK_K/64 {
				block.scales_l[j] = u8((index*43+j*17+salt*31)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((index*73+j*41+salt*19)%256)
			}
		}
	case .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M:
		block_bytes := tensor.dtype_block_bytes(dtype)
		n_blocks := len(data) / block_bytes
		for bi in 0..<n_blocks {
			base := bi * block_bytes
			if dtype == .IQ1_M {
				for j in 0..<32 {
					data[base+j] = u8((bi*31 + j*37 + salt*13) & 0xff)
				}
				for j in 0..<16 {
					data[base+32+j] = u8((bi*19 + j*53 + salt*7) & 0xff)
				}
				sc := [4]u16{
					u16((bi*17 + salt*11 + 0x0123) & 0x0fff),
					u16((bi*23 + salt*13 + 0x0456) & 0x0fff),
					u16(0x8000 | ((bi*29 + salt*17 + 0x0789) & 0x0fff)),
					u16(0x1000 | ((bi*31 + salt*19 + 0x0abc) & 0x0fff)),
				}
				for k in 0..<4 {
					data[base+48+2*k+0] = u8(sc[k] & 0xff)
					data[base+48+2*k+1] = u8(sc[k] >> 8)
				}
			} else {
				d := quant.f32_to_f16(0.0005 + 0.0001*f32((bi+salt)%5))
				data[base+0] = u8(d & 0xff)
				data[base+1] = u8(d >> 8)
				for j in 2..<block_bytes {
					data[base+j] = u8((bi*41 + j*37 + salt*19) & 0xff)
				}
			}
		}
	case .F32, .F16, .BF16, .Q8_0, .Q6_K, .Q8_K, .IQ4_NL, .I32, .U32:
		panic("test fixture does not build this expert dtype")
	}
}

// moe_cpu_fixture_expert allocates one rank 3 routed-expert tensor of `experts`
// experts with `per_expert_rows` rows of `cols` values each.
@(private)
moe_cpu_fixture_expert :: proc(
	fx: ^Moe_Cpu_Fixture,
	slot: int,
	rows, cols, per_expert_rows, experts: int,
	dtype: tensor.DType,
	salt: int,
) -> (Tensor_View, bool) {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	if row_bytes <= 0 {
		return {}, false
	}
	payload, payload_err := make([]u8, rows*row_bytes)
	if payload_err != nil {
		return {}, false
	}
	moe_cpu_fixture_blocks(payload, dtype, salt)
	info := new(gguf.Tensor)
	if info == nil {
		delete(payload)
		return {}, false
	}
	info.dims = [gguf.MAX_TENSOR_DIMS]u64{u64(cols), u64(per_expert_rows), u64(experts), 0}
	info.n_dims = 3
	info.type = moe_cpu_fixture_ggml_type(dtype)
	info.nbytes = u64(len(payload))
	if slot < len(fx.payloads) {
		fx.payloads[slot] = payload
	}
	if slot < len(fx.infos) {
		fx.infos[slot] = info
	}
	return Tensor_View {
		info = info,
		data = payload,
		dtype = dtype,
		rows = rows,
		cols = cols,
	}, true
}

// moe_cpu_fixture_ggml_type maps a dtype onto the GGUF tag a loader would read.
// The runners only consult `dtype` and the dims, but the fixture keeps the info
// block self-consistent so `expert_slice` sees a real rank 3 tensor.
@(private)
moe_cpu_fixture_ggml_type :: proc(dtype: tensor.DType) -> gguf.GGML_Type {
	#partial switch dtype {
	case .F32:
		return .F32
	case .F16:
		return .F16
	case .BF16:
		return .BF16
	case .Q8_0:
		return .Q8_0
	case .Q2_K:
		return .Q2_K
	case .Q3_K:
		return .Q3_K
	case .Q2_0:
		return .Q2_0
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
	case .IQ4_NL:
		return .IQ4_NL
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
	case .I32, .U32:
		return .I32
	}
	return .F32
}

// moe_cpu_fixture_init builds `layers` blocks of distinct routed experts.
@(private)
moe_cpu_fixture_init :: proc(
	fx: ^Moe_Cpu_Fixture,
	layers, experts, dim, ff: int,
	dtype: tensor.DType,
	down_dtype: Maybe(tensor.DType) = nil,
) -> bool {
	expert_down_dtype := down_dtype.? or_else dtype
	fx.dim = dim
	fx.ff = ff
	fx.experts = experts
	fx.blocks = make([]Qwen4_Block_Weights, layers)
	fx.payloads = make([][]u8, layers*3)
	fx.infos = make([]^gguf.Tensor, layers*3)
	if fx.blocks == nil || fx.payloads == nil || fx.infos == nil {
		return false
	}
	for layer in 0..<layers {
		salt := layer*experts
		gate, gate_ok := moe_cpu_fixture_expert(
			fx, layer*3+0, ff*experts, dim, ff, experts, dtype, salt,
		)
		if !gate_ok {
			return false
		}
		up, up_ok := moe_cpu_fixture_expert(
			fx, layer*3+1, ff*experts, dim, ff, experts, dtype, salt+1,
		)
		if !up_ok {
			return false
		}
		down, down_ok := moe_cpu_fixture_expert(
			fx, layer*3+2, dim*experts, ff, dim, experts, expert_down_dtype, salt+2,
		)
		if !down_ok {
			return false
		}
		fx.blocks[layer] = Qwen4_Block_Weights {
			ffn_gate_exps = gate,
			ffn_up_exps   = up,
			ffn_down_exps = down,
		}
	}
	return true
}

// moe_cpu_fixture_destroy releases the payloads, the tensor infos and the block
// table. A zero fixture and a second call are no-ops.
@(private)
moe_cpu_fixture_destroy :: proc(fx: ^Moe_Cpu_Fixture) {
	for payload in fx.payloads {
		delete(payload)
	}
	for info in fx.infos {
		if info != nil {
			free(info)
		}
	}
	delete(fx.payloads)
	delete(fx.infos)
	delete(fx.blocks)
	fx^ = {}
}

// ---------------------------------------------------------------------------
// Sequential reference
// ---------------------------------------------------------------------------

// Moe_Cpu_Reference is the sequential per-expert path the hybrid executor and
// `qwen4_moe_layer` use: one projection per call, no expert fusion.
@(private)
Moe_Cpu_Reference :: struct {
	scratch: cpu.Scratch,
	gate:    []f32,
	up:      []f32,
	swiglu:  []f32,
	down:    []f32,
}

@(private)
moe_cpu_reference_init :: proc(reference: ^Moe_Cpu_Reference, dim, ff: int) -> bool {
	reference.gate = make([]f32, ff)
	reference.up = make([]f32, ff)
	reference.swiglu = make([]f32, ff)
	reference.down = make([]f32, dim)
	if reference.gate == nil || reference.up == nil || reference.swiglu == nil || reference.down == nil {
		return false
	}
	return cpu.scratch_init(&reference.scratch, max(dim, ff), 1) == nil
}

@(private)
moe_cpu_reference_destroy :: proc(reference: ^Moe_Cpu_Reference) {
	cpu.scratch_destroy(&reference.scratch)
	delete(reference.gate)
	delete(reference.up)
	delete(reference.swiglu)
	delete(reference.down)
	reference^ = {}
}

// moe_cpu_reference_expert adds `weight` times one expert's SwiGLU output to
// `out`, reading each projection exactly the way the decode path does.
@(private)
moe_cpu_reference_expert :: proc(
	reference: ^Moe_Cpu_Reference,
	block: ^Qwen4_Block_Weights,
	expert: int,
	weight: f32,
	x: []f32,
	out: []f32,
	dim, ff: int,
) {
	gate_data := expert_slice(block.ffn_gate_exps, expert)
	up_data := expert_slice(block.ffn_up_exps, expert)
	down_data := expert_slice(block.ffn_down_exps, expert)
	if gate_data == nil || up_data == nil || down_data == nil {
		return
	}
	gate := cpu.Mat_Weight{data = gate_data, dtype = block.ffn_gate_exps.dtype, rows = ff, cols = dim}
	up := cpu.Mat_Weight{data = up_data, dtype = block.ffn_up_exps.dtype, rows = ff, cols = dim}
	down := cpu.Mat_Weight{data = down_data, dtype = block.ffn_down_exps.dtype, rows = dim, cols = ff}
	cpu.mat_vec(reference.gate, gate, x[:dim], &reference.scratch)
	cpu.mat_vec(reference.up, up, x[:dim], &reference.scratch)
	cpu.swiglu(reference.swiglu, reference.gate, reference.up)
	cpu.mat_vec(reference.down, down, reference.swiglu, &reference.scratch)
	for value, channel in reference.down {
		out[channel] += weight*value
	}
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

@(private)
moe_cpu_fill_input :: proc(values: []f32, seed: u64) {
	state := seed
	for &value in values {
		state += 0x9E3779B97F4A7C15
		z := state
		z = (z~(z >> 30))*0xBF58476D1CE4E5B9
		z = (z~(z >> 27))*0x94D049BB133111EB
		z = z~(z >> 31)
		value = (f32(z >> 40)/f32(u64(1) << 24)-0.5)*1.2
	}
}

@(private)
moe_cpu_make_refs :: proc(ids: []int, weights: []f32, count: int) -> [8]Qwen4_Moe_Cpu_Expert_Ref {
	refs: [8]Qwen4_Moe_Cpu_Expert_Ref
	for index in 0..<min(count, 8) {
		refs[index] = Qwen4_Moe_Cpu_Expert_Ref {
			expert_id = ids[index],
			weight    = weights[index],
		}
	}
	return refs
}

// moe_cpu_error reports the worst absolute and worst scale-relative deviation
// between two accumulations.
@(private)
moe_cpu_error :: proc(got, want: []f32) -> (abs_err, rel_err: f32) {
	for index in 0..<min(len(got), len(want)) {
		difference := abs(got[index]-want[index])
		abs_err = max(abs_err, difference)
		rel_err = max(rel_err, difference/max(1.0, abs(want[index])))
	}
	return
}

// ---------------------------------------------------------------------------
// Decode parity
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_cpu_decode_matches_reference :: proc(t: ^testing.T) {
	dim :: 2048
	ff :: 512
	experts :: 8
	ids := [8]int{3, 6, 0, 7, 5, 1, 4, 2}
	weights := [8]f32{0.21, 0.07, 0.18, 0.03, 0.14, 0.11, 0.16, 0.10}
	for dtype in ([]tensor.DType{.Q4_K, .IQ4_XS, .Q5_K}) {
		qwen4_moe_cpu_check_decode(t, dtype, dim, ff, experts, ids[:], weights[:])
	}
}

@(test)
qwen4_moe_cpu_tiled_decode_uses_active_expert_slots :: proc(t: ^testing.T) {
	ids := []int{7, 5, 3}
	weights := []f32{0.2, 0.3, 0.5}
	qwen4_moe_cpu_check_decode(t, .Q4_K, 256, 256, 8, ids, weights)
}

@(test)
qwen4_moe_cpu_shared_down_encoding_matches_decode :: proc(t: ^testing.T) {
	ids := []int{7, 5, 3, 0, 1}
	weights := []f32{0.2, 0.3, 0.1, 0.15, 0.25}
	for dtype in ([]tensor.DType{.Q4_K, .IQ3_XXS, .IQ4_XS}) {
		for threads in ([]int{1, 2, 4, 8}) {
			qwen4_moe_cpu_check_decode(t, dtype, 512, 512, 8, ids, weights, share_down_encoding = true, threads = threads)
		}
	}
}

@(test)
qwen4_moe_cpu_dispatch_policy :: proc(t: ^testing.T) {
	// Single-threaded runs never benefit from splitting into two dispatches.
	for misses in 1..=8 {
		testing.expect(t, qwen4_moe_cpu_use_single_dispatch(misses, 1, 8))
	}
	// Multi-threaded runs use balanced row-tiled dispatch whenever staging fits.
	for threads in ([]int{2, 4, 8}) {
		for misses in 1..=8 {
			testing.expect(t, !qwen4_moe_cpu_use_single_dispatch(misses, threads, 8))
		}
		testing.expect(t, qwen4_moe_cpu_use_single_dispatch(6, threads, 5))
		testing.expect(t, !qwen4_moe_cpu_use_single_dispatch(5, threads, 5))
	}
}

@(private)
qwen4_moe_cpu_check_decode :: proc(
	t: ^testing.T,
	dtype: tensor.DType,
	dim, ff, experts: int,
	ids: []int,
	weights: []f32,
	share_down_encoding := false,
	threads := 8,
) {
	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, dtype) {
		testing.expectf(t, false, "%v: fixture build failed", tensor.dtype_name(dtype))
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, len(ids), 1, threads) {
		testing.expectf(t, false, "%v: workspace init failed", tensor.dtype_name(dtype))
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)
	testing.expect_value(t, len(workspace.expert_swiglu), len(ids)*ff)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, threads), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	reference: Moe_Cpu_Reference
	if !moe_cpu_reference_init(&reference, dim, ff) {
		testing.expectf(t, false, "%v: reference init failed", tensor.dtype_name(dtype))
		return
	}
	defer moe_cpu_reference_destroy(&reference)

	x := make([]f32, dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0x51CE_0001)

	for count in ([]int{1, 2, 3, 5, 6, 8}) {
		if count > len(ids) {
			break
		}
		refs := moe_cpu_make_refs(ids, weights, count)
		got := make([]f32, dim)
		threaded := make([]f32, dim)
		want := make([]f32, dim)
		moe_cpu_fill_input(want, 0x51CE_0002)
		copy(got, want)
		copy(threaded, want)
		testing.expect(t, qwen4_moe_cpu_decode(
			&workspace, &fixture.blocks[0], 0, x, refs[:count], threaded, &pool, share_down_encoding,
		))
		testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 0, x, refs[:count], got, nil))

		for index in 0..<count {
			moe_cpu_reference_expert(
				&reference,
				&fixture.blocks[0],
				refs[index].expert_id,
				refs[index].weight,
				x,
				want,
				dim,
				ff,
			)
		}

		// The result must not depend on how the pool schedules the work:
		// partials are indexed by work unit and folded in a fixed order.
		for value, index in threaded {
			if transmute(u32)value != transmute(u32)got[index] {
				testing.expectf(t, false, "%v misses=%d: pooled and serial differ at %d (%v vs %v)",
					tensor.dtype_name(dtype), count, index, value, got[index])
				break
			}
		}
		for pooled in 0..<2 {
			source := pooled == 0 ? threaded : got
			abs_err, rel_err := moe_cpu_error(source, want)
			testing.expectf(
				t,
				rel_err <= 2e-4,
				"%v misses=%d pooled=%v: max_abs_err %v max_rel_err %v",
				tensor.dtype_name(dtype),
				count,
				pooled == 0,
				abs_err,
				rel_err,
			)
		}
		delete(want)
		delete(threaded)
		delete(got)
	}
}

// ---------------------------------------------------------------------------
// Bucketed parity
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_cpu_buckets_match_reference :: proc(t: ^testing.T) {
	// The bucket path is geometry independent: the gather, the per-bucket
	// `mat_mul` passes and the scatter take their shapes from the workspace.
	// The reference is the expensive side (one sequential expert pass per token
	// and slot), so this case runs a smaller expert than the decode case and
	// spends its budget on the token counts instead.
	dim :: 1024
	ff :: 256
	experts :: 8
	top_k :: 4
	for dtype in ([]tensor.DType{.Q4_K, .IQ4_XS, .Q5_K}) {
		qwen4_moe_cpu_check_buckets(t, dtype, dim, ff, experts, top_k)
	}
}

@(test)
qwen4_moe_cpu_low_bit_routes :: proc(t: ^testing.T) {
	for dtype in ([]tensor.DType{.Q2_K, .Q3_K, .Q2_0}) {
		qwen4_moe_cpu_check_decode(t, dtype, 256, 256, 4, []int{3, 1}, []f32{0.3, 0.7}, share_down_encoding = true, threads = 4)
		qwen4_moe_cpu_check_buckets(t, dtype, 256, 256, 4, 2)
	}
}

@(test)
qwen4_moe_cpu_iq_lowbit_buckets_match_reference :: proc(t: ^testing.T) {
	dim :: 512
	ff :: 256
	experts :: 4
	top_k :: 2
	for dtype in ([]tensor.DType{.IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M}) {
		qwen4_moe_cpu_check_buckets(t, dtype, dim, ff, experts, top_k)
	}
}

@(private)
qwen4_moe_cpu_check_buckets :: proc(
	t: ^testing.T,
	dtype: tensor.DType,
	dim, ff, experts, top_k: int,
) {
	max_tokens :: 32
	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, dtype) {
		testing.expectf(t, false, "%v: fixture build failed", tensor.dtype_name(dtype))
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, max_tokens, 8) {
		testing.expectf(t, false, "%v: workspace init failed", tensor.dtype_name(dtype))
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	routes: Qwen4_Batch_Routes
	if !qwen4_batch_routes_init(&routes, max_tokens, experts, top_k) {
		testing.expectf(t, false, "%v: routes init failed", tensor.dtype_name(dtype))
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)
	single_pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&single_pool, 1), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&single_pool)
	single_workspace: Qwen4_Moe_Cpu_Scratch
	testing.expect(t, qwen4_moe_cpu_scratch_init(&single_workspace, dim, ff, experts, max_tokens, 1))
	defer qwen4_moe_cpu_scratch_destroy(&single_workspace)

	reference: Moe_Cpu_Reference
	if !moe_cpu_reference_init(&reference, dim, ff) {
		testing.expectf(t, false, "%v: reference init failed", tensor.dtype_name(dtype))
		return
	}
	defer moe_cpu_reference_destroy(&reference)

	ids := make([]i32, max_tokens*top_k)
	defer delete(ids)
	weights := make([]f32, max_tokens*top_k)
	defer delete(weights)

	x := make([]f32, max_tokens*dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0x51CE_0002)
	route_partials := make([]f32, max_tokens*top_k*dim)
	defer delete(route_partials)

	for token in 0..<max_tokens {
		for slot in 0..<top_k {
			index := token*top_k+slot
			ids[index] = i32((token*3+slot*5+1)%experts)
			weights[index] = f32(index%7+1)*0.05
		}
	}

	for tokens in ([]int{1, 4, 5, 32}) {
		testing.expect(t, qwen4_batch_routes_build(&routes, tokens, ids[:tokens*top_k], weights[:tokens*top_k]))
		testing.expect(t, qwen4_batch_routes_split_by_slabs(&routes, nil))

		got := make([]f32, tokens*dim)
		want := make([]f32, tokens*dim)
		for &value in route_partials {
			value = 123
		}
		testing.expect(t, qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, got, &pool, route_partials, all_routes_on_cpu = true,
		))
		single := make([]f32, tokens*dim)
		testing.expect(t, qwen4_moe_cpu_run_buckets(&single_workspace, &fixture.blocks[0], 0, &routes, x, single, &single_pool))
		for value, index in got {
			testing.expectf(t, transmute(u32)value == transmute(u32)single[index],
				"%v tokens=%d index=%d differs across workers", tensor.dtype_name(dtype), tokens, index)
		}
		delete(single)

		for token in 0..<tokens {
			for slot in 0..<top_k {
				index := token*top_k+slot
				moe_cpu_reference_expert(
					&reference,
					&fixture.blocks[0],
					int(ids[index]),
					weights[index],
					x[token*dim:(token+1)*dim],
					want[token*dim:(token+1)*dim],
					dim,
					ff,
				)
			}
		}

		abs_err, rel_err := moe_cpu_error(got, want)
		testing.expectf(
			t,
			rel_err <= 2e-4,
			"%v tokens=%d: max_abs_err %v max_rel_err %v",
			tensor.dtype_name(dtype),
			tokens,
			abs_err,
			rel_err,
		)
		if tokens <= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
			partials := make([]f32, tokens*top_k*dim)
			defer delete(partials)
			mem.zero_slice(got)
			testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, got, &pool, partials))
			abs_err, rel_err = moe_cpu_error(got, want)
			testing.expectf(t, rel_err <= 2e-4, "%v verify tokens=%d: max_abs_err %v max_rel_err %v",
				tensor.dtype_name(dtype), tokens, abs_err, rel_err)
		}
		delete(want)
		delete(got)
	}
}

@(private)
moe_tile_scalar_projection :: proc(weights: Tensor_View, expert: int, input: []f32) -> (output: [quant.QK_K]f64) {
	assert(weights.dtype == .Q4_K && len(input) == quant.QK_K)
	blocks := slice.reinterpret([]quant.Block_Q4_K, expert_slice(weights, expert))
	assert(len(blocks) == len(output))
	activation: [1]quant.Block_Q8_K
	quant.quantize_row_q8_k(input, activation[:])
	values := quant.dequantize_q8_k(activation[0])
	for block, row in blocks {
		decoded := quant.dequantize_q4_k(block)
		for value, channel in decoded {
			output[row] += f64(value)*f64(values[channel])
		}
	}
	return
}

@(private)
moe_tile_scalar_expert :: proc(block: ^Qwen4_Block_Weights, expert: int, weight: f32, input, output: []f32) {
	gate := moe_tile_scalar_projection(block.ffn_gate_exps, expert, input)
	up := moe_tile_scalar_projection(block.ffn_up_exps, expert, input)
	hidden: [quant.QK_K]f32
	for value, channel in gate {
		hidden[channel] = f32(value*up[channel]/(1+math.exp(-value)))
	}
	down := moe_tile_scalar_projection(block.ffn_down_exps, expert, hidden[:])
	for value, channel in down {
		output[channel] = f32(f64(weight)*value)
	}
}

@(test)
qwen4_moe_cpu_buckets_parallel_tiling :: proc(t: ^testing.T) {
	dim :: 256
	ff :: 256
	experts :: 12
	top_k :: 4
	// Large enough for the tile-boundary parity phase below: seven experts'
	// worth of buckets of up to 70 entries each.
	max_tokens :: 560

	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, .Q4_K) {
		testing.expect(t, false, "tiled bucket fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, max_tokens, 8) {
		testing.expect(t, false, "tiled bucket workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	routes: Qwen4_Batch_Routes
	if !qwen4_batch_routes_init(&routes, max_tokens, experts, top_k) {
		testing.expect(t, false, "tiled bucket routes init failed")
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	reference: Moe_Cpu_Reference
	if !moe_cpu_reference_init(&reference, dim, ff) {
		testing.expect(t, false, "tiled bucket reference init failed")
		return
	}
	defer moe_cpu_reference_destroy(&reference)

	x := make([]f32, max_tokens*dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0x51CE_0017)

	ids := make([]i32, max_tokens*top_k)
	defer delete(ids)
	weights := make([]f32, max_tokens*top_k)
	defer delete(weights)

	// Assign K distinct experts per token across all 12 experts so every tc >= 17
	// hits >= 8 active CPU buckets and exercises the parallel 8-token tiled path.
	for tok in 0..<max_tokens {
		for slot in 0..<top_k {
			e := (tok*5+slot)%experts
			ids[tok*top_k+slot] = i32(e)
			weights[tok*top_k+slot] = f32((tok*top_k+slot)%9+1)*0.03
		}
	}
	for tc in ([]int{17, 36, 64}) {
		testing.expect(t, qwen4_batch_routes_build(&routes, tc, ids[:tc*top_k], weights[:tc*top_k]))
		testing.expect(t, qwen4_batch_routes_split_by_slabs(&routes, nil))
		testing.expect(t, len(routes.cpu_buckets) >= 8)
		got := make([]f32, tc*dim)
		want := make([]f32, tc*dim)
		defer delete(got)
		defer delete(want)
		testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, got, &pool))
		for token in 0..<tc {
			for slot in 0..<top_k {
				index := token*top_k+slot
				moe_cpu_reference_expert(
					&reference,
					&fixture.blocks[0],
					int(ids[index]),
					weights[index],
					x[token*dim:(token+1)*dim],
					want[token*dim:(token+1)*dim],
					dim,
					ff,
				)
			}
		}
		_, rel_err := moe_cpu_error(got, want)
		testing.expectf(t, rel_err <= 2e-4, "tiled buckets tc=%d rel_err=%v", tc, rel_err)
	}

	testing.expect_value(t, workspace.worker_tile_cap, QWEN4_MOE_CPU_BUCKET_TILE)

	tile_experts :: 8
	tile_routes: Qwen4_Batch_Routes
	if !qwen4_batch_routes_init(&tile_routes, max_tokens, tile_experts, 1) {
		testing.expect(t, false, "tile-boundary routes init failed")
		return
	}
	defer qwen4_batch_routes_destroy(&tile_routes)

	tile_ids := make([]i32, max_tokens)
	defer delete(tile_ids)
	tile_weights := make([]f32, max_tokens)
	defer delete(tile_weights)

	for count in ([]int{1, 8, 9, 31, 32, 33, 70}) {
		tokens := count*tile_experts
		for token in 0..<tokens {
			tile_ids[token] = i32(token%tile_experts)
			tile_weights[token] = f32(token%5+1)*0.02
		}
		if !testing.expectf(
			t,
			qwen4_batch_routes_build(&tile_routes, tokens, tile_ids[:tokens], tile_weights[:tokens]),
			"count=%d routes build failed",
			count,
		) {
			continue
		}
		testing.expect(t, qwen4_batch_routes_split_by_slabs(&tile_routes, nil))
		if !testing.expectf(
			t,
			len(tile_routes.cpu_buckets) == tile_experts,
			"count=%d active buckets=%d",
			count,
			len(tile_routes.cpu_buckets),
		) {
			continue
		}
		for &bucket in tile_routes.cpu_buckets {
			testing.expectf(
				t,
				int(bucket.count) == count,
				"count=%d expert %d negcount %d",
				count,
				bucket.expert_id,
				bucket.count,
			)
		}

		tile_got := make([]f32, tokens*dim)
		tile_want := make([]f32, tokens*dim)
		if testing.expectf(
			t,
			qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &tile_routes, x, tile_got, &pool),
			"count=%d bucket run failed",
			count,
		) {
			for token in 0..<tokens {
				moe_tile_scalar_expert(
					&fixture.blocks[0],
					int(tile_ids[token]),
					tile_weights[token],
					x[token*dim:(token+1)*dim],
					tile_want[token*dim:(token+1)*dim],
				)
			}
			_, rel_err := moe_cpu_error(tile_got, tile_want)
			testing.expectf(t, rel_err <= 2e-4, "count=%d tile vs scalar rel_err=%v", count, rel_err)
		}
		delete(tile_got)
		delete(tile_want)
	}
}

// ---------------------------------------------------------------------------
// Sparse CPU routes
// ---------------------------------------------------------------------------

@(private)
Moe_Cpu_Test_Miss :: struct {
	token, slot, expert: int,
	weight:              f32,
}

// moe_cpu_test_build_sparse_routes builds only the listed CPU misses, the same
// shape the MTP verify graph hands to the bucket runner after GPU planning.
@(private)
moe_cpu_test_build_sparse_routes :: proc(
	routes: ^Qwen4_Batch_Routes,
	token_count: int,
	misses: []Moe_Cpu_Test_Miss,
) -> bool {
	qwen4_batch_routes_clear(routes)
	for miss in misses {
		if miss.expert < 0 || miss.expert >= routes.n_experts ||
		   miss.token < 0 || miss.token >= token_count ||
		   miss.slot < 0 || miss.slot >= routes.top_k {
			return false
		}
		routes.expert_scratch.count[miss.expert] += 1
	}
	qwen4_batch_routes_prefix(routes, token_count, len(misses))
	for miss in misses {
		position := routes.expert_scratch.cursor[miss.expert]
		routes.entries[position] = Qwen4_Route_Entry{
			token_idx = i32(miss.token),
			slot      = i32(miss.slot),
			weight    = miss.weight,
		}
		routes.expert_scratch.cursor[miss.expert] += 1
	}
	return qwen4_batch_routes_split_by_slabs(routes, nil)
}

@(test)
qwen4_moe_cpu_sparse_routes_match_full_partials :: proc(t: ^testing.T) {
	dim :: 256
	ff :: 256
	experts :: 8
	top_k :: 4
	max_tokens :: 8
	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, .Q4_K) {
		testing.expect(t, false, "sparse bucket fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, max_tokens, 8) {
		testing.expect(t, false, "sparse bucket workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	routes: Qwen4_Batch_Routes
	if !qwen4_batch_routes_init(&routes, max_tokens, experts, top_k) {
		testing.expect(t, false, "sparse bucket routes init failed")
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	x := make([]f32, max_tokens*dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0x51CE_0021)
	partials := make([]f32, max_tokens*top_k*dim)
	defer delete(partials)

	// Different rows have different CPU miss masks, with empty rows, repeated
	// experts across rows/slots, and enough buckets to hit both worker modes.
	misses2 := [?]Moe_Cpu_Test_Miss{
		{token = 0, slot = 0, expert = 2, weight = 0.37},
		{token = 0, slot = 3, expert = 5, weight = -0.23},
		{token = 1, slot = 1, expert = 2, weight = 0.41},
		{token = 1, slot = 2, expert = 6, weight = 0.19},
	}
	misses3 := [?]Moe_Cpu_Test_Miss{
		{token = 0, slot = 0, expert = 0, weight = 0.29},
		{token = 0, slot = 2, expert = 3, weight = 0.13},
		{token = 1, slot = 1, expert = 0, weight = -0.17},
		{token = 1, slot = 3, expert = 7, weight = 0.31},
		{token = 2, slot = 0, expert = 4, weight = 0.23},
	}
	misses4 := [?]Moe_Cpu_Test_Miss{
		{token = 0, slot = 0, expert = 0, weight = 0.11},
		{token = 0, slot = 1, expert = 1, weight = -0.07},
		{token = 0, slot = 2, expert = 2, weight = 0.19},
		{token = 0, slot = 3, expert = 3, weight = 0.05},
		{token = 1, slot = 0, expert = 0, weight = 0.23},
		{token = 1, slot = 2, expert = 4, weight = -0.13},
		{token = 1, slot = 3, expert = 5, weight = 0.17},
		{token = 3, slot = 1, expert = 6, weight = 0.09},
		{token = 3, slot = 2, expert = 7, weight = -0.21},
		{token = 3, slot = 3, expert = 1, weight = 0.27},
	}
	misses5 := [?]Moe_Cpu_Test_Miss{
		{token = 0, slot = 0, expert = 1, weight = 0.31},
		{token = 0, slot = 2, expert = 4, weight = -0.12},
		{token = 1, slot = 3, expert = 1, weight = 0.07},
		{token = 2, slot = 0, expert = 7, weight = 0.15},
		{token = 3, slot = 1, expert = 2, weight = -0.19},
		{token = 3, slot = 3, expert = 5, weight = 0.26},
		{token = 4, slot = 2, expert = 0, weight = 0.33},
	}
	cases := [?]struct {
		token_count: int,
		misses:      []Moe_Cpu_Test_Miss,
	}{
		{2, misses2[:]},
		{3, misses3[:]},
		{4, misses4[:]},
		{5, misses5[:]},
	}
	for test_case in cases {
		if !testing.expectf(
			t,
			moe_cpu_test_build_sparse_routes(&routes, test_case.token_count, test_case.misses),
			"M=%d sparse routes build failed",
			test_case.token_count,
		) {
			continue
		}
		old_out := make([]f32, test_case.token_count*dim)
		new_out := make([]f32, test_case.token_count*dim)
		for &value in partials {
			value = 12345
		}
		for &value in workspace.route_present {
			value = 0xFF
		}
		if !testing.expectf(
			t,
			qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, old_out, &pool, partials),
			"M=%d full partials failed",
			test_case.token_count,
		) {
			delete(old_out)
			delete(new_out)
			continue
		}
		// Stale absent slots and a stale presence table must stay unread.
		for &value in partials {
			value = 12345
		}
		for &value in workspace.route_present {
			value = 0xFF
		}
		if !testing.expectf(
			t,
			qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, new_out, &pool, partials, sparse_routes = true),
			"M=%d sparse partials failed",
			test_case.token_count,
		) {
			delete(old_out)
			delete(new_out)
			continue
		}
		testing.expectf(
			t,
			mem.compare(mem.slice_to_bytes(new_out), mem.slice_to_bytes(old_out)) == 0,
			"M=%d sparse partials differ from full slot-order reduction",
			test_case.token_count,
		)
		delete(old_out)
		delete(new_out)
	}

	// An all-GPU batch has no CPU bucket at all: poison stale partials must not
	// reach the zero output.
	if testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, 5, nil), "empty routes build failed") {
		empty_out := make([]f32, 5*dim)
		defer delete(empty_out)
		for &value in partials {
			value = 12345
		}
		for &value in workspace.route_present {
			value = 0xFF
		}
		if testing.expect(t, qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, empty_out, &pool, partials, sparse_routes = true,
		)) {
			empty := true
			for value in empty_out {
				if value != 0 {
					empty = false
					break
				}
			}
			testing.expect(t, empty, "all-GPU sparse bucket run must leave output zero")
		}
	}

	// Duplicate valid (token,slot) entries across buckets must be rejected
	// serially before workers touch either partials or presence.
	dup_misses := [?]Moe_Cpu_Test_Miss{
		{token = 0, slot = 0, expert = 0, weight = 0.1},
		{token = 0, slot = 0, expert = 7, weight = -0.2},
		{token = 0, slot = 1, expert = 1, weight = 0.3},
		{token = 0, slot = 2, expert = 2, weight = 0.4},
		{token = 0, slot = 3, expert = 3, weight = 0.5},
		{token = 1, slot = 0, expert = 4, weight = 0.6},
		{token = 1, slot = 1, expert = 5, weight = 0.7},
		{token = 1, slot = 2, expert = 6, weight = 0.8},
	}
	if testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, 2, dup_misses[:]), "duplicate routes build failed") {
		dup_sparse := make([]f32, 2*dim)
		dup_full := make([]f32, 2*dim)
		defer delete(dup_sparse)
		defer delete(dup_full)
		for &value in dup_sparse {
			value = 777
		}
		for &value in dup_full {
			value = 777
		}
		for &value in partials {
			value = 12345
		}
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, dup_sparse, &pool, partials, sparse_routes = true,
		))
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, dup_full, &pool, partials,
		))
		poison_intact := true
		for value in dup_sparse {
			if value != 777 {
				poison_intact = false
				break
			}
		}
		for value in dup_full {
			if value != 777 {
				poison_intact = false
				break
			}
		}
		for value in partials {
			if value != 12345 {
				poison_intact = false
				break
			}
		}
		testing.expect(t, poison_intact, "rejected duplicates must not touch output or partials")
	}

	// A sparse call without its presence table is rejected instead of reading
	// stale partials.
	if testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, 2, misses2[:]), "guard routes build failed") {
		guard_out := make([]f32, 2*dim)
		defer delete(guard_out)
		saved_present := workspace.route_present
		workspace.route_present = nil
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, guard_out, &pool, partials, sparse_routes = true,
		))
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, guard_out, &pool, partials,
		))
		workspace.route_present = saved_present
		// A malformed slot fails validation before touching outputs.
		saved_slot := routes.entries[0].slot
		routes.entries[0].slot = i32(top_k)
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, guard_out, &pool, partials, sparse_routes = true,
		))
		testing.expect(t, !qwen4_moe_cpu_run_buckets(
			&workspace, &fixture.blocks[0], 0, &routes, x, guard_out, &pool, partials,
		))
		routes.entries[0].slot = saved_slot
	}

	// An out-of-range token assignment is skipped by both paths and marks no
	// present slot.
	if testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, 2, misses2[:]), "skip routes build failed") {
		routes.entries[0].token_idx = -1
		old_out := make([]f32, 2*dim)
		new_out := make([]f32, 2*dim)
		defer delete(old_out)
		defer delete(new_out)
		if testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, old_out, &pool, partials)) {
			for &value in partials {
				value = 12345
			}
			if testing.expect(t, qwen4_moe_cpu_run_buckets(
				&workspace, &fixture.blocks[0], 0, &routes, x, new_out, &pool, partials, sparse_routes = true,
			)) {
				testing.expect_value(t, mem.compare(mem.slice_to_bytes(new_out), mem.slice_to_bytes(old_out)), 0)
			}
		}
	}
}

@(test)
qwen4_vk_verify_graph_miss_translation_rejects_duplicates :: proc(t: ^testing.T) {
	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, 8, 8, 4)) {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)
	seen := make([]u8, 8*4)
	defer delete(seen)
	duplicate := [?]Qwen4_Vk_Verify_Miss{
		{index = 3, expert = 1, weight = 0.25},
		{index = 3, expert = 6, weight = 0.25},
	}
	testing.expect(t, !qwen4_vk_verify_graph_build_misses(&routes, 5, duplicate[:], seen))
	valid_repeated := [?]Qwen4_Vk_Verify_Miss{
		{index = 0, expert = 1, weight = 0.5},
		{index = 4, expert = 1, weight = 0.5},
	}
	testing.expect(t, qwen4_vk_verify_graph_build_misses(&routes, 5, valid_repeated[:], seen))
	out_of_range := [?]Qwen4_Vk_Verify_Miss{{index = 20, expert = 1, weight = 0.5}}
	testing.expect(t, !qwen4_vk_verify_graph_build_misses(&routes, 5, out_of_range[:], seen))
	short_seen := make([]u8, 4)
	defer delete(short_seen)
	testing.expect(t, !qwen4_vk_verify_graph_build_misses(&routes, 5, valid_repeated[:], short_seen))
}

// ---------------------------------------------------------------------------
// Zero allocation
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_cpu_runners_allocate_nothing :: proc(t: ^testing.T) {
	dim :: 2048
	ff :: 512
	experts :: 8
	ids := [8]int{3, 6, 0, 7, 5, 1, 4, 2}
	weights := [8]f32{0.21, 0.07, 0.18, 0.03, 0.14, 0.11, 0.16, 0.10}

	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, .IQ4_XS) {
		testing.expect(t, false, "fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, 8, 8) {
		testing.expect(t, false, "workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	routes: Qwen4_Batch_Routes
	if !qwen4_batch_routes_init(&routes, 8, experts, 4) {
		testing.expect(t, false, "routes init failed")
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	ids_batch := make([]i32, 8*4)
	defer delete(ids_batch)
	weights_batch := make([]f32, 8*4)
	defer delete(weights_batch)
	for token in 0..<8 {
		for slot in 0..<4 {
			index := token*4+slot
			ids_batch[index] = i32((token*3+slot*5+1)%experts)
			weights_batch[index] = f32(index%7+1)*0.05
		}
	}
	testing.expect(t, qwen4_batch_routes_build(&routes, 8, ids_batch, weights_batch))
	testing.expect(t, qwen4_batch_routes_split_by_slabs(&routes, nil))

	x := make([]f32, 8*dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0x51CE_0003)
	out := make([]f32, 8*dim)
	defer delete(out)
	refs := moe_cpu_make_refs(ids[:], weights[:], 8)

	// Warm the pool handshake, the workspace and the warm bitset before
	// tracking, so the tracked pass measures the steady state.
	testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 0, x, refs[:8], out[:dim], &pool))
	testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 0, x, refs[:2], out[:dim], &pool))
	testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, out, &pool))

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&track)

	testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 0, x, refs[:8], out[:dim], &pool))
	testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 0, x, refs[:2], out[:dim], &pool))
	testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, out, &pool))

	context.allocator = previous_allocator
	testing.expectf(
		t,
		track.total_allocation_count == 0,
		"MoE runners made %d allocations",
		track.total_allocation_count,
	)
}

// ---------------------------------------------------------------------------
// Workspace lifecycle and warm tracking
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_cpu_scratch_rejects_bad_geometry :: proc(t: ^testing.T) {
	workspace: Qwen4_Moe_Cpu_Scratch
	qwen4_moe_cpu_scratch_destroy(&workspace)
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 0, 512, 8, 1, 8))
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 2048, 0, 8, 1, 8))
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 2048, 512, 0, 1, 8))
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 2048, 512, 8, 0, 8))
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 2048, 512, 8, 1, 0))
	testing.expect(t, !qwen4_moe_cpu_scratch_init(&workspace, 2048, 512, 8, 1, 8, 0, 40))
	testing.expect(t, qwen4_moe_cpu_scratch_init(&workspace, 2048, 512, 8, 1, 8))
	testing.expect_value(t, workspace.dim, 2048)
	testing.expect_value(t, workspace.ff, 512)
	testing.expect_value(t, workspace.threads, 8)

	// A batch larger than the token capacity must be refused instead of
	// overrunning the gathered buffers.
	block := Qwen4_Block_Weights{}
	routes: Qwen4_Batch_Routes
	testing.expect(t, qwen4_batch_routes_init(&routes, 4, 8, 2))
	defer qwen4_batch_routes_destroy(&routes)

	workspace.warm_experts = 8

	x := make([]f32, 4*2048)
	defer delete(x)
	out := make([]f32, 4*2048)
	defer delete(out)
	ids := [4]i32{0, 1, 2, 3}
	weights := [4]f32{0.25, 0.25, 0.25, 0.25}
	testing.expect(t, qwen4_batch_routes_build(&routes, 2, ids[:], weights[:]))
	testing.expect(t, !qwen4_moe_cpu_run_buckets(&workspace, &block, 0, &routes, x, out))
	testing.expect(t, !qwen4_moe_cpu_run_decode(&workspace, &block, 0, x, nil, out[:2048]))

	qwen4_moe_cpu_scratch_destroy(&workspace)
	qwen4_moe_cpu_scratch_destroy(&workspace)
	testing.expect_value(t, workspace.dim, 0)
}

@(test)
qwen4_moe_cpu_warm_bitset_tracks_experts :: proc(t: ^testing.T) {
	dim :: 2048
	ff :: 512
	experts :: 8

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, 1, 2, experts, 2) {
		testing.expect(t, false, "workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	// Two layers of eight experts is 16 bits, one word.
	testing.expect_value(t, len(workspace.warm), 1)
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 0, 0))
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 1, 7))

	qwen4_moe_cpu_mark_warm(&workspace, 0, 3)
	testing.expect(t, qwen4_moe_cpu_is_warm(&workspace, 0, 3))
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 1, 3))

	// Out-of-range indices are ignored rather than written past the bitset.
	qwen4_moe_cpu_mark_warm(&workspace, -1, 0)
	qwen4_moe_cpu_mark_warm(&workspace, 0, experts)
	qwen4_moe_cpu_mark_warm(&workspace, 9, 0)
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, -1, 0))
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 9, 0))

	qwen4_moe_cpu_clear_warm(&workspace)
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 0, 3))

	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, .Q4_K) {
		testing.expect(t, false, "fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	ids := [2]int{6, 2}
	weights := [2]f32{0.5, 0.5}
	refs := moe_cpu_make_refs(ids[:], weights[:], 2)
	x := make([]f32, dim)
	defer delete(x)
	out := make([]f32, dim)
	defer delete(out)
	moe_cpu_fill_input(x, 0x51CE_0004)

	testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[0], 1, x, refs[:2], out))
	// Streaming an expert is what makes it warm, on the layer it was read for.
	testing.expect(t, qwen4_moe_cpu_is_warm(&workspace, 1, 6))
	testing.expect(t, qwen4_moe_cpu_is_warm(&workspace, 1, 2))
	testing.expect(t, !qwen4_moe_cpu_is_warm(&workspace, 0, 6))
}

// ---------------------------------------------------------------------------
// Timed case
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_cpu_streaming_throughput :: proc(t: ^testing.T) {
	if ODIN_DEBUG {
		// A stream rate from an unoptimized build says nothing; the same shape
		// runs under `-o:speed -microarch:native -no-bounds-check`.
		return
	}
	dim :: 2048
	ff :: 512
	layers :: 40
	experts :: 8
	misses :: #config(TERNSHIFT_MOE_CPU_BENCH_MISSES, 6)
	iterations :: #config(TERNSHIFT_MOE_CPU_BENCH_ITERATIONS, 15)
	#assert(misses > 0 && misses <= experts && iterations > 0)

	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, layers, experts, dim, ff, .Q4_K, .Q5_K) {
		testing.expect(t, false, "benchmark fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, misses, 1, 8) {
		testing.expect(t, false, "benchmark workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	ids := [experts]int{0, 1, 2, 3, 4, 5, 6, 7}
	weights := [experts]f32{0.24, 0.19, 0.17, 0.15, 0.13, 0.12, 0.08, 0.06}
	refs := moe_cpu_make_refs(ids[:], weights[:], misses)
	x := make([]f32, dim)
	defer delete(x)
	out := make([]f32, dim)
	defer delete(out)
	moe_cpu_fill_input(x, 0x51CE_0005)

	stream_bytes := f64(layers*misses)*f64(2*ff*tensor.dtype_byte_size(.Q4_K, dim)+dim*tensor.dtype_byte_size(.Q5_K, ff))

	// One untimed token warms every layer's experts, which is the steady state
	// the bitset exists for: the timed passes issue no readahead syscall.
	qwen4_moe_cpu_clear(out)
	for layer in 0..<layers {
		testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[layer], layer, x, refs[:misses], out, &pool))
	}
	accumulated := false
	for value in out[:64] {
		if value != 0 {
			accumulated = true
		}
	}
	testing.expectf(t, accumulated, "the warm pass produced an empty accumulation")

	best := time.Duration(max(time.Duration))
	for _ in 0..<iterations {
		// `out` only accumulates, so reset it between passes. This runs outside
		// the timer: it is bookkeeping, not part of the measured stream.
		qwen4_moe_cpu_clear(out)
		start := time.tick_now()
		for layer in 0..<layers {
			testing.expect(t, qwen4_moe_cpu_run_decode(&workspace, &fixture.blocks[layer], layer, x, refs[:misses], out, &pool))
		}
		best = min(best, time.tick_since(start))
	}

	seconds := time.duration_seconds(best)
	fmt.printfln(
		"--- 8 threads, %d layers x %d missed Q4_K/Q5_K experts, %.1f MiB streamed ---",
		layers,
		misses,
		stream_bytes/(1 << 20),
	)
	fmt.printfln(
		"%-10s %6s %8s %9s %10s %9s",
		"dtype",
		"misses",
		"iters",
		"ms/token",
		"GB/s",
		"MiB/token",
	)
	fmt.printfln(
		"%-10s %6d %8d %9.3f %10.2f %9.1f",
		"q4_k/q5_k",
		misses,
		iterations,
		seconds*1e3,
		stream_bytes/seconds/1e9,
		stream_bytes/(1 << 20),
	)
}

@(test)
qwen4_moe_cpu_buckets_dominant_and_three_on_four :: proc(t: ^testing.T) {
	dim :: 256
	ff :: 256
	experts :: 8
	top_k :: 2
	tokens :: 24

	fixture: Moe_Cpu_Fixture
	if !moe_cpu_fixture_init(&fixture, 1, experts, dim, ff, .IQ3_XXS) {
		testing.expect(t, false, "fixture build failed")
		return
	}
	defer moe_cpu_fixture_destroy(&fixture)

	workspace: Qwen4_Moe_Cpu_Scratch
	if !qwen4_moe_cpu_scratch_init(&workspace, dim, ff, experts, tokens, 4, route_slots = top_k) {
		testing.expect(t, false, "workspace init failed")
		return
	}
	defer qwen4_moe_cpu_scratch_destroy(&workspace)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 4), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	x := make([]f32, tokens*dim)
	defer delete(x)
	moe_cpu_fill_input(x, 0xA11CE_404)

	// Case 1: 3 buckets on 4 threads (cooperative path for bucket_count < pool_threads).
	{
		routes: Qwen4_Batch_Routes
		testing.expect(t, qwen4_batch_routes_init(&routes, 4, experts, top_k))
		defer qwen4_batch_routes_destroy(&routes)
		misses := [?]Moe_Cpu_Test_Miss{
			{token = 0, slot = 0, expert = 0, weight = 0.5},
			{token = 1, slot = 0, expert = 1, weight = 0.4},
			{token = 2, slot = 0, expert = 2, weight = 0.6},
			{token = 3, slot = 0, expert = 0, weight = 0.3},
		}
		testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, 4, misses[:]))
		got := make([]f32, 4*dim)
		want := make([]f32, 4*dim)
		defer delete(got)
		defer delete(want)
		testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x[:4*dim], got, &pool, sparse_routes = true))
		testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x[:4*dim], want, nil, sparse_routes = true))
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(got), mem.slice_to_bytes(want)), 0)
	}

	// Case 2: skewed heterogeneous buckets (1 dominant bucket of 20 tokens + 4 buckets of 2 tokens).
	{
		routes: Qwen4_Batch_Routes
		testing.expect(t, qwen4_batch_routes_init(&routes, tokens, experts, top_k))
		defer qwen4_batch_routes_destroy(&routes)
		misses := make([dynamic]Moe_Cpu_Test_Miss)
		defer delete(misses)
		for tok in 0..<20 {
			append(&misses, Moe_Cpu_Test_Miss{token = tok, slot = 0, expert = 5, weight = f32(tok%5+1)*0.1})
		}
		for b in 0..<4 {
			append(&misses, Moe_Cpu_Test_Miss{token = b*2, slot = 1, expert = b, weight = 0.25})
			append(&misses, Moe_Cpu_Test_Miss{token = b*2+1, slot = 1, expert = b, weight = 0.35})
		}
		testing.expect(t, moe_cpu_test_build_sparse_routes(&routes, tokens, misses[:]))
		got := make([]f32, tokens*dim)
		want := make([]f32, tokens*dim)
		defer delete(got)
		defer delete(want)
		testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, got, &pool, sparse_routes = true))
		testing.expect(t, qwen4_moe_cpu_run_buckets(&workspace, &fixture.blocks[0], 0, &routes, x, want, nil, sparse_routes = true))
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(got), mem.slice_to_bytes(want)), 0)
	}
}
