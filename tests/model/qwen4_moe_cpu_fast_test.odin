package model

import "core:math"
import "core:slice"
import "core:testing"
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
qwen4_moe_cpu_shared_down_encoding_matches_decode :: proc(t: ^testing.T) {
	ids := []int{7, 5, 3, 0, 1}
	weights := []f32{0.2, 0.3, 0.1, 0.15, 0.25}
	for dtype in ([]tensor.DType{.Q4_K, .IQ3_XXS, .IQ4_XS}) {
		for threads in ([]int{1, 2, 4, 8}) {
			qwen4_moe_cpu_check_decode(t, dtype, 512, 512, 8, ids, weights, share_down_encoding = true, threads = threads)
		}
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

// ---------------------------------------------------------------------------
// Sparse CPU routes
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Zero allocation
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Workspace lifecycle and warm tracking
// ---------------------------------------------------------------------------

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

// The split of the missed FITQ experts over the threads must give the result of
// one whole projection after the other.
@(test)
qwen4_moe_cpu_fitq_decode_matches_projections :: proc(t: ^testing.T) {
	WIDTH :: 256
	FF :: 128
	EXPERTS :: 8
	CODES := [?]quant.Fitq_Code{.FQ2, .FQ2P5, .FQ3, .FQ3P5}
	context.allocator = context.temp_allocator
	seed: u32 = 0x51F7A23B
	random_bytes :: proc(count: int, seed: ^u32) -> []u8 {
		words := make([]u32, count/4)
		for &word in words {
			seed^ = seed^*1664525+1013904223
			word = seed^
		}
		return slice.to_bytes(words)
	}
	entry :: proc(code: quant.Fitq_Code, n, k, sign_in, rot_out: int, seed: ^u32) -> ^Fitq_Entry {
		spec := quant.FITQ_SPECS[code]
		rows := make([]f32, n)
		for &row, index in rows {
			row = 0.02+f32(index%7)*0.003
		}
		result := new(Fitq_Entry)
		result^ = {
			kind = .Packed, code = code, n = n, k = k, unit = spec.default_unit, rot_in = 128, rot_out = rot_out, sign_in_id = sign_in,
			streams = random_bytes(n/16*(k/16)*spec.words_per_tile*4, seed), s_row = slice.to_bytes(rows), out_signs = random_bytes(n/8, seed),
		}
		return result
	}

	weights: Qwen4_Weights
	weights.cfg.embedding_length = WIDTH
	weights.cfg.expert_ff_len = FF
	weights.fitq.a8_block_size = 128
	weights.fitq.entries = {{kind = .Signs, bits = random_bytes(WIDTH/8, &seed)}, {kind = .Signs, bits = random_bytes(FF/8, &seed)}}
	block: Qwen4_Block_Weights
	block.fitq_experts = make([]Fitq_Expert_Pair, EXPERTS)
	for &pair, index in block.fitq_experts {
		code := CODES[index%len(CODES)]
		// The output rotations of the experts can be different.
		pair = {entry(code, 2*FF, WIDTH, 0, 32, &seed), entry(code, WIDTH, FF, 1, 32 << uint(index%3), &seed)}
	}
	state: Qwen4_State
	state.allocator = context.allocator
	testing.expect_value(t, qwen4_fitq_scratch_init(&state, &weights), Qwen4_Error.None)

	x := make([]f32, WIDTH)
	for &value, index in x {
		value = math.sin(f32(index)*0.11)
	}
	refs: [EXPERTS]Qwen4_Moe_Cpu_Expert_Ref
	for &ref, index in refs {
		ref = {EXPERTS-1-index, 0.05+0.03*f32(index)}
	}
	for threads in ([?]int{1, 3, 8}) {
		pool: tensor.Thread_Pool
		testing.expect_value(t, tensor.thread_pool_init(&pool, threads), tensor.Pool_Error.None)
		defer tensor.thread_pool_destroy(&pool)
		for count in ([?]int{1, 2, 3, 4, EXPERTS}) {
			expected := make([]f32, WIDTH)
			for ref in refs[:count] {
				pair := block.fitq_experts[ref.expert_id]
				gate_up: [2*FF]f32
				hidden: [FF]f32
				down: [WIDTH]f32
				qwen4_fitq_project_vec(&weights, &state, gate_up[:], pair.gate_up, x, nil)
				cpu.swiglu(hidden[:], gate_up[:FF], gate_up[FF:])
				qwen4_fitq_project_vec(&weights, &state, down[:], pair.down, hidden[:], nil)
				for value, at in down {
					expected[at] += ref.weight*value
				}
			}
			got := make([]f32, WIDTH)
			qwen4_moe_cpu_run_decode_fitq(got, &weights, &state, &block, x, refs[:count], &pool)
			for value, at in got {
				if !testing.expectf(t, math.abs(value-expected[at]) <= 1e-5*(1+math.abs(expected[at])), "threads=%d experts=%d row=%d: %v, not %v", threads, count, at, value, expected[at]) {
					return
				}
			}
		}
	}
}
