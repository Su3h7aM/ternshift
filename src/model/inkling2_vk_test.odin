package model

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"
import "../vk"

@(test)
inkling2_vk_expert_slots :: proc(t: ^testing.T) {
	cfg := Inkling2_Config{experts = 128, core_start = 6, core_end = 18, passes = 3}
	caches: [24]Inkling2_Vk_Cache
	slots: [24]int
	budget :: u64(62)*(1<<30)/10
	for stride in ([2]int{2523568, 3061840}) {
		for &cache in caches {
			cache.stride = stride
		}
		ink_vk_expert_slots(&cfg, caches[:], budget, max(int), slots[:])
		total := 0
		outer := (int(budget)/stride-12*cfg.experts)/12
		for count, index in slots {
			if cfg.core_start <= index && index < cfg.core_end {
				testing.expect_value(t, count, cfg.experts)
			} else {
				testing.expect(t, count == outer || count == outer+1)
			}
			total += count
		}
		testing.expect_value(t, total, int(budget)/stride)
	}
	for &cache in caches {
		cache.stride = 16
	}
	ink_vk_expert_slots(&cfg, caches[:], 48*16, max(int), slots[:])
	for count, index in slots {
		testing.expect_value(t, count, (index >= 6 && index < 18) ? 3 : 1)
	}
	ink_vk_expert_slots(&cfg, caches[:], 15, max(int), slots[:])
	for count in slots {
		testing.expect_value(t, count, 0)
	}
	ink_vk_expert_slots(&cfg, caches[:], max(u64), max(int), slots[:])
	for count in slots {
		testing.expect_value(t, count, 128)
	}
	caches[6].stride = 32
	ink_vk_expert_slots(&cfg, caches[:], 24*128*16, 128*16, slots[:])
	testing.expect_value(t, slots[6], 64)
	testing.expect_value(t, slots[7], 128)
	caches[6].stride = 16
	cfg.passes = 1
	ink_vk_expert_slots(&cfg, caches[:], 48*16, max(int), slots[:])
	for count in slots {
		testing.expect_value(t, count, 2)
	}
	caches[0].stride = 32
	ink_vk_expert_slots(&cfg, caches[:], max(u64), 64, slots[:])
	testing.expect_value(t, slots[0], 2)
	testing.expect_value(t, slots[1], 4)
}

@(test)
inkling2_vk_gsq_rco_budgets :: proc(t: ^testing.T) {
	cfg := Inkling2_Config{experts = 128, core_start = 6, core_end = 18, passes = 3}
	iq2 := [24]int{
		1783312, 1783312, 1783312, 1783312, 1783312, 1783312,
		1783312, 2115088, 3027472, 2861584, 3193360, 3027472,
		1907728, 2115088, 2861584, 3027472, 3027472, 3193360,
		2115088, 2446864, 1907728, 1907728, 3027472, 2280976,
	}
	iq3 := [24]int{
		1783312, 1783312, 1783312, 2115088, 2115088, 2115088,
		2861584, 3027472, 3027472, 3773968, 3193360, 3027472,
		3525136, 2861584, 3193360, 3193360, 3525136, 3193360,
		2861584, 3027472, 3027472, 3193360, 3027472, 3193360,
	}
	Case :: struct {
		strides: [24]int,
		mib, core, outer, full: int,
	}
	for regime in ([?]Case{
		{iq2, 5205, 1536, 661, 12},
		{iq2, 4493, 1403, 469, 0},
		{iq3, 5085, 1319, 444, 0},
		{iq3, 4351, 1128, 381, 0},
	}) {
		caches: [24]Inkling2_Vk_Cache
		slots: [24]int
		for &cache, index in caches {
			cache.stride = regime.strides[index]
		}
		ink_vk_expert_slots(&cfg, caches[:], u64(regime.mib)<<20, max(int), slots[:])
		core, outer, full, bytes := 0, 0, 0, 0
		for count, index in slots {
			bytes += count*caches[index].stride
			if cfg.core_start <= index && index < cfg.core_end {
				core += count
				full += int(count == cfg.experts)
			} else {
				outer += count
				testing.expect(t, count == regime.outer/12 || count == regime.outer/12+1)
			}
		}
		testing.expect(t, bytes <= regime.mib<<20)
		testing.expect_value(t, core, regime.core)
		testing.expect_value(t, outer, regime.outer)
		testing.expect_value(t, full, regime.full)
	}
}

@(test)
inkling2_vk_batch_residency :: proc(t: ^testing.T) {
	weights: Inkling2_Weights
	weights.cfg = {width = 2048, experts = 128, core_start = 6, core_end = 18, passes = 3}
	engine := Inkling2_Vk_Engine{weights = &weights, visits = 48}
	layer := Inkling2_Layer{hidden = 512}
	owners: [128]int
	hits: [128]u32
	caches: [24]Inkling2_Vk_Cache
	slots: [24]int
	testing.expect(t, !ink_vk_layer_full_resident(&caches[0]))
	for &cache in caches {
		cache.stride = 3061840
		cache.hits = hits[:]
	}
	ink_vk_expert_slots(&weights.cfg, caches[:], u64(62)*(1<<30)/10, max(int), slots[:])
	for &cache, index in caches {
		cache.owners = owners[:slots[index]]
	}
	for tokens in ([3]int{2, DFLASH_BLOCK, INKLING2_VK_PREFILL_CHUNK}) {
		engine.tokens = tokens
		testing.expect_value(t, ink_vk_grouped_batch(&engine, &layer), tokens > DFLASH_BLOCK)
		resident := 0
		for visit in 0..<48 {
			physical, _ := ink_vk_visit(&weights.cfg, visit)
			if ink_vk_layer_full_resident(&caches[physical]) {
				resident += 1
			}
		}
		testing.expect_value(t, resident, 36)
		testing.expect(t, ink_vk_batch_limit(&engine) >= 1)
		testing.expect(t, ink_vk_batch_limit(&engine) <= INKLING2_VK_PREFILL_CHAIN)
	}
	engine.prefill_budget.work = 1
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
}

@(test)
inkling2_vk_batch_budgets :: proc(t: ^testing.T) {
	engine := Inkling2_Vk_Engine{visits = 48, tokens = 5}
	// First verify submission starts conservative (never full-model 48 visits).
	testing.expect_value(t, ink_vk_batch_limit(&engine), 2)
	vk.submit_budget_observe(ink_vk_batch_budget(&engine), 5, 12,
		{gpu_ns = engine.verify_budget.policy.target_ns*12, submissions = 1})
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
	engine.tokens = 256
	// First 256-token prefill submission starts at 1 visit and never exceeds hard cap.
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
	engine.prefill_budget.work = 8*256
	testing.expect_value(t, ink_vk_batch_limit(&engine), INKLING2_VK_PREFILL_CHAIN)
	engine.tokens = DFLASH_BLOCK
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
	// Reset preserves learned conservative verify timing and clamps grown prefill work.
	ink_vk_reset_batch_budgets(&engine)
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
	engine.tokens = 256
	testing.expect_value(t, ink_vk_batch_limit(&engine), 1)
}

@(test)
inkling2_vk_small_projections :: proc(t: ^testing.T) {
	engine: Inkling2_Vk_Engine
	view := Tensor_View{dtype = .Q8_0, cols = 2048}
	engine.gemv_m[.Q8_0] = VK_GEMV_M_SHADERS[.Q8_0].fixed
	for tokens in 2..=5 {
		engine.tokens = tokens
		testing.expect_value(t, ink_vk_gemv_m(&engine, view), fmt.tprintf("gemv_q8_0_m%d.spv", tokens))
	}
	for tokens in ([4]int{1, 6, 8, 256}) {
		engine.tokens = tokens
		testing.expect_value(t, ink_vk_gemv_m(&engine, view), "")
	}
	engine.tokens = 5
	engine.gemv_m[.F32] = VK_GEMV_M_SHADERS[.F32].fixed
	testing.expect_value(t, ink_vk_gemv_m(&engine, {dtype = .F32, cols = 32}), "")
	testing.expect_value(t, ink_vk_gemv_m(&engine, {dtype = .BF16, cols = 32}), "")
	testing.expect_value(t, ink_vk_gemv_m(&engine, {dtype = .Q8_0, cols = 33}), "")
}

@(test)
inkling2_vk_split_attention :: proc(t: ^testing.T) {
	layer := Inkling2_Layer{dim = 128, heads = 24, kv_heads = 8}
	testing.expect(t, ink_vk_split_attention(&layer, 1, 1))
	for tokens in 2..=DFLASH_BLOCK {
		testing.expect(t, !ink_vk_split_attention(&layer, tokens, 511))
		testing.expect(t, ink_vk_split_attention(&layer, tokens, 512))
	}
	testing.expect(t, !ink_vk_split_attention(&layer, DFLASH_BLOCK+1, 8192))
	layer.kv_heads = 6
	testing.expect(t, !ink_vk_split_attention(&layer, 5, 8192))
}

@(test)
inkling2_vk_decode_chain_follows_submit_budget :: proc(t: ^testing.T) {
	for balanced in ([2]bool{true, false}) {
		engine: Inkling2_Vk_Engine
		engine.ctx.low_priority = balanced
		testing.expect_value(t, ink_vk_decode_chain_limit(&engine), INKLING2_VK_DECODE_CHAIN)
		target := engine.decode_budget.policy.target_ns
		// A full chain that ran four times over the target shrinks to a
		// quarter of it.
		vk.submit_budget_observe(&engine.decode_budget, 1, INKLING2_VK_DECODE_CHAIN,
			{4*target, 1, 4*target})
		testing.expect_value(t, ink_vk_decode_chain_limit(&engine), INKLING2_VK_DECODE_CHAIN/4)
		// Far over the target it stops at the floor rather than one visit.
		vk.submit_budget_observe(&engine.decode_budget, 1, INKLING2_VK_DECODE_CHAIN/4,
			{100*target, 1, 100*target})
		testing.expect_value(t, ink_vk_decode_chain_limit(&engine), INKLING2_VK_DECODE_CHAIN_MIN)
		// Switching profile resets the budget to the full chain.
		engine.ctx.low_priority = !balanced
		testing.expect_value(t, ink_vk_decode_chain_limit(&engine), INKLING2_VK_DECODE_CHAIN)
	}
}

@(test)
inkling2_vk_chunk_rejects_oversized_batches :: proc(t: ^testing.T) {
	engine: Inkling2_Vk_Engine
	tokens: [INKLING2_VK_PREFILL_CHUNK+1]i32
	testing.expect_value(t, ink_vk_chunk(&engine, tokens[:], false), vk.Vk_Error.Invalid_Buffer_Size)
	testing.expect_value(t, ink_vk_chunk(&engine, tokens[:0], false), vk.Vk_Error.Invalid_Buffer_Size)
	testing.expect_value(t, engine.tokens, 0)
}

@(test)
inkling2_vk_weight_layout :: proc(t: ^testing.T) {
	raw: [68]u8
	for &value, index in raw {
		value = u8(index+1)
	}
	view := Tensor_View{dtype = .Q8_0, data = raw[:], cols = 32, rows = 2}
	dense: [72]u8
	testing.expect_value(t, ink_vk_pack(dense[:], view, 1, 0), vk.Vk_Error.None)
	for index in 0..<2 {
		block := dense[index*36:][:36]
		source := raw[index*34:][:34]
		testing.expect(t, slice.equal(block[:2], source[:2]))
		testing.expect(t, block[2] == 0 && block[3] == 0)
		testing.expect(t, slice.equal(block[4:], source[2:]))
		expert: [36]u8
		testing.expect_value(t, ink_vk_pack(expert[:], view, 2, index), vk.Vk_Error.None)
		testing.expect(t, slice.equal(expert[:], block))
	}
	testing.expect_value(t, ink_vk_pack(dense[:68], view, 1, 0), vk.Vk_Error.Buffer_Too_Small)
	testing.expect_value(t, inkling2_vk_cache_type(.Auto), quant.KV_Cache_Type.F16)
	for dtype in ([?]quant.KV_Cache_Type{.F32, .F16, .Q8_0, .Q4_0}) {
		testing.expect_value(t, inkling2_vk_cache_type(dtype), dtype)
	}
	testing.expect_value(t, inkling2_vk_cache_type(.BF16), quant.KV_Cache_Type.Auto)
}

@(private)
inkling2_vk_fixture :: proc(split := false) -> (weights: Inkling2_Weights) {
	view :: proc(cols, rows, seed: int, bias: f32 = 0) -> Tensor_View {
		values := make([]f32, cols*rows, context.temp_allocator)
		for &value, index in values {
			value = bias+f32(((index+seed)*37+index*index*3)%101-50)/512
		}
		return inkling2_test_view(values, cols)
	}
	weights.cfg = {
		context_length = 24, width = 32, experts = 3, block_size = 2, conv = 4, window = 3,
		n_vocab_padded = 8, n_vocab_unpadded = 7, relative = 4, extent = 6, floor = 2,
		core_start = 2, core_end = 6, passes = 2, rank = 8,
		epsilon = 1e-6, qk_clip = 2, rel_clip = 1, alpha = 0.1, beta = 4, linear_beta = 25, scale = 2, cap = 3,
	}
	weights.embedding = view(32, 8, 1)
	weights.embedding_norm = view(32, 1, 2, 1)
	weights.output = view(32, 8, 4)
	weights.output_norm = view(32, 1, 3, 1)
	weights.output_query = view(32, 1, 5)
	weights.layers = make([]Inkling2_Layer, 7, context.temp_allocator)
	if split {
		weights.cfg.context_length = 520
		weights.cfg.core_start, weights.cfg.core_end, weights.cfg.passes = 0, 0, 1
		weights.layers = weights.layers[:1]
	}
	for &layer, index in weights.layers {
		layer = {
			heads = 2, kv_heads = 1, dim = 16, hidden = 32, used = 2, swa = index%2 == 0,
			norm = {view(32, 1, 1, 1), view(32, 1, 2, 1), view(32, 1, 3, 1)},
			qkv = {view(32, 32, index), view(32, 16, 2), view(32, 16, 3)},
			conv = {view(4, 16, 1), view(4, 16, 2), view(4, 32, 3), view(4, 32, 4)},
			conv_proj = {view(32, 4, 1), view(32, 4, 2)},
			gate = view(32, 32, 4), output = view(32, 32, 5), sink = view(32, 2, 6), q_clip = view(16, 2, 7, 1),
			rel = view(32, 8, 8), rel_bias = view(4, index%2 == 0 ? 3 : 6, 9), rel_clip = view(4, 2, 10, 1),
			ffn_query = view(32, 1, 11), ffn_norm = view(32, 1, 12, 1), router = view(32, 3, 13),
			bias = view(3, 1, 14), gate_up = view(32, 192, 15), down = view(32, 96, 16),
			gate_up_scale = view(3, 1, 17, 1), down_scale = view(3, 1, 18, 1), msg_query = view(32, 4, 19),
		}
		if index > 0 {
			layer.attn_query = view(32, layer.swa ? 1 : 3, index)
		}
		if layer.swa {
			layer.norm[1], layer.norm[2] = layer.norm[0], layer.norm[0]
		}
		if split {
			layer.heads, layer.dim = 3, 128
			layer.qkv = {view(32, 384, 1), view(32, 128, 2), view(32, 128, 3)}
			layer.conv[0], layer.conv[1] = view(4, 128, 1), view(4, 128, 2)
			layer.gate, layer.output = view(32, 384, 4), view(384, 32, 5)
			layer.sink, layer.q_clip = view(32, 3, 6), view(128, 3, 7, 1)
			layer.rel, layer.rel_clip = view(32, 12, 8), view(4, 3, 10, 1)
		}
		for &ctrl, branch in layer.ctrl {
			ctrl = {view(64, 8, branch), view(8, 32, 21), view(8, 32, 22)}
		}
	}
	return
}

@(test)
inkling2_vk_schedule :: proc(t: ^testing.T) {
	engine: Inkling2_Vk_Engine
	testing.expect_value(t, ink_vk_drain(&engine), vk.Vk_Error.None)
	cfg := Inkling2_Config{core_start = 2, core_end = 5, passes = 3}
	for expected, visit in ([?]int{0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6}) {
		physical, repeat := ink_vk_visit(&cfg, visit)
		testing.expect_value(t, physical, expected)
		testing.expect_value(t, repeat, visit >= 5 && visit < 11)
	}
	testing.expect_value(t, ink_vk_swa_capacity(24, 1024), 32)
	testing.expect_value(t, ink_vk_swa_capacity(8192, 1024), 2048)
	testing.expect_value(t, ink_vk_swa_capacity(520, 3), 512)
}

@(test)
inkling2_vk_geometry :: proc(t: ^testing.T) {
	weights := inkling2_vk_fixture()
	testing.expect(t, inkling2_backend_select(.Auto, &weights).backend == .Vulkan)
	testing.expect(t, inkling2_backend_select(.Auto, &weights, cache_type_v = .Q4_0).backend == .None)
	testing.expect(t, inkling2_backend_select(.Cpu, &weights, cache_type_k = .F16).backend == .None)
	split := inkling2_vk_fixture(true)
	testing.expect(t, inkling2_backend_select(.Vulkan, &split, nil, .Q8_0, .Q4_0).backend == .Vulkan)
	for limit in ([?]struct {field: ^int, invalid: int}{
		{&weights.cfg.conv, 9}, {&weights.cfg.width, 33}, {&weights.cfg.relative, 258},
		{&weights.cfg.experts, 257}, {&weights.layers[0].dim, 260}, {&weights.layers[0].used, 65},
	}) {
		before := limit.field^
		limit.field^ = limit.invalid
		testing.expect(t, inkling2_backend_select(.Vulkan, &weights).backend == .None)
		testing.expect(t, inkling2_backend_select(.Auto, &weights).backend == .Cpu)
		limit.field^ = before
	}
}

@(test)
inkling2_vk_prefill_decode_rollback :: proc(t: ^testing.T) {
	weights := inkling2_vk_fixture()
	engine: Inkling2_Vk_Engine
	err := inkling2_vk_init(&engine, &weights, 24)
	if err == .Loader_Unavailable || err == .Instance_Create_Failed || err == .No_Physical_Device || err == .Device_Unsupported {
		fmt.printfln("skipping Inkling2 Vulkan parity, device unavailable (%v)", err)
		return
	}
	if !testing.expect(t, err == .None, fmt.tprintf("Inkling2 Vulkan setup failed (%v)", err)) {
		return
	}
	defer inkling2_vk_destroy(&engine)
	testing.expect(t, engine.cache_type_k == .F16 && engine.cache_type_v == .F16)
	testing.expect_value(t, engine.slots[1].capacity, 24)
	testing.expect_value(t, engine.slots[1].values.size, u64(24*16*2))
	reference: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&reference, &weights, 24)) {
		return
	}
	defer inkling2_state_destroy(&reference)
	engine.tap_visits = {1, 4, 8, 11}
	Taps :: [24][12][32]f32
	expected_taps, actual_taps: Taps
	reference.tap = proc(user: rawptr, position, visit: int, input: []f32) {
		copy((^Taps)(user)[position][visit][:], input)
	}
	reference.tap_user = &expected_taps
	engine.host.tap, engine.host.tap_user = reference.tap, &actual_taps
	owners := engine.cache[0].owners
	engine.cache[0].owners = owners[:1]
	slice.fill(slice.from_ptr((^i32)(engine.residency.mapped), weights.cfg.experts)[1:], -1)
	defer engine.cache[0].owners = owners
	tokens := []i32{2, 1, 0, 1, 2, 3, 4, 6, 5, 1, 2, 4, 0, 6, 2, 4}
	expected, actual: [16*7]f32
	_, valid := inkling2_forward(&weights, &reference, tokens, 0, all = expected[:])
	testing.expect(t, valid)
	_, err = inkling2_vk_forward(&engine, tokens, 0, all = actual[:])
	if !testing.expect(t, err == .None) {
		return
	}
	close :: proc(t: ^testing.T, got, want: []f32) {
		testing.expect_value(t, len(got), len(want))
		for value, index in got {
			if !testing.expect(t, math.abs(value-want[index]) < 3e-3, fmt.tprintf("element %d, got %v, want %v", index, value, want[index])) {
				return
			}
		}
	}
	close(t, actual[:], expected[:])
	for _, index in tokens {
		for visit in engine.tap_visits {
			close(t, actual_taps[index][visit][:], expected_taps[index][visit][:])
		}
	}
	testing.expect(t, inkling2_vk_rollback(&engine, 8) == .None)
	for index in 8..<len(tokens) {
		row, failure := inkling2_vk_forward(&engine, tokens[index:][:1], index)
		if !testing.expect(t, failure == .None) {
			return
		}
		close(t, row, expected[index*7:][:7])
	}
	testing.expect_value(t, engine.total_routes, u64(8*engine.visits*2))
	testing.expect(t, engine.resident_hits > 0 && engine.resident_hits < engine.total_routes)
	engine.host.tap = nil
	testing.expect(t, inkling2_vk_reset(&engine) == .None)
	row, failure := inkling2_vk_forward(&engine, tokens[:1], 0)
	testing.expect(t, failure == .None)
	close(t, row, expected[:7])
	winner, greedy_err := inkling2_vk_greedy(&engine, tokens[1], 1)
	testing.expect(t, greedy_err == .None && winner == argmax(expected[7:14]))
	testing.expect(t, inkling2_vk_reset(&engine) == .None)
	identity := make([]f32, 32*32, context.temp_allocator)
	ones := make([]f32, 32, context.temp_allocator)
	for &value, index in ones {
		value = 1
		identity[index*32+index] = 1
	}
	unit := inkling2_test_view(identity, 32)
	norm := inkling2_test_view(ones, 32)
	mix := inkling2_test_view([]f32{0.25, 0.25, 0.25, 0.25}, 4)
	layer := DFlash_Layer{
		mix = mix, ctx_norm = norm, ctx_key = unit, ctx_value = unit, ctx_key_norm = norm,
		norm = norm, query = unit, query_norm = norm, key = unit, key_norm = norm, value = unit, output = unit,
		ffn_norm = norm, gate = unit, up = unit, down = unit,
	}
	bias: [7]f32
	bias[(argmax(expected[7:14])+1)%7] = 100
	draft_weights := DFlash_Weights{
		width = 32, vocab = 7, hidden = 32, heads = 1, kv_heads = 1, dim = 32, rank = 1, window = 3,
		context_length = 24, epsilon = 1e-6, base = 1e6, cap = 30, target_layers = []i32{1, 4, 8, 11},
		layers = slice.from_ptr(&layer, 1), embedding = weights.embedding, output = weights.output, masks = weights.embedding,
		embedding_norm = norm, output_norm = norm, mix = mix, ctx_norm = norm,
		w1 = inkling2_test_view(ones[:7], 1), w2 = inkling2_test_view(ones[:7], 1),
		bias = inkling2_test_view(bias[:], 7), joint = inkling2_test_view(identity[:3*66], 66),
		joint_bias = inkling2_test_view(ones[:3], 3),
	}
	draft: DFlash_State
	if !testing.expect(t, dflash_state_init(&draft, &draft_weights, &engine.host)) {
		return
	}
	defer dflash_state_destroy(&draft)
	_, err = inkling2_vk_forward(&engine, tokens[:1], 0, false)
	testing.expect(t, err == .None)
	output: [DFLASH_BLOCK]i32
	written, verify_err := inkling2_vk_dflash_round(&engine, tokens[1], output[:], nil)
	testing.expect(t, verify_err == .None && written == 1 && output[0] == winner)
	testing.expect(t, draft.drafted == 7 && draft.accepted == 0 && engine.host.position == 2)
	after, after_err := inkling2_vk_forward(&engine, tokens[2:3], 2)
	testing.expect(t, after_err == .None)
	close(t, after, expected[14:21])
}

@(test)
inkling2_vk_split_ring_and_waves :: proc(t: ^testing.T) {
	weights := inkling2_vk_fixture(true)
	engine: Inkling2_Vk_Engine
	err := inkling2_vk_init(&engine, &weights, weights.cfg.context_length)
	if err == .Loader_Unavailable || err == .Instance_Create_Failed || err == .No_Physical_Device || err == .Device_Unsupported {
		fmt.printfln("skipping Inkling2 split parity, device unavailable (%v)", err)
		return
	}
	if !testing.expect_value(t, err, vk.Vk_Error.None) {
		return
	}
	defer inkling2_vk_destroy(&engine)
	testing.expect_value(t, engine.slots[0].capacity, 512)
	testing.expect_value(t, engine.slots[0].keys.size, u64(512*128*2))
	owners := engine.cache[0].owners
	engine.cache[0].owners = owners[:0]
	slice.fill(slice.from_ptr((^i32)(engine.residency.mapped), weights.cfg.experts), -1)
	defer engine.cache[0].owners = owners
	stream := engine.stream^
	stream.size = u64(engine.cache[0].stride)
	engine.stream = &stream
	reference: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&reference, &weights, weights.cfg.context_length)) {
		return
	}
	defer inkling2_state_destroy(&reference)
	tokens: [520]i32
	for &token, index in tokens {
		token = i32(index%7)
	}
	expected, ok := inkling2_forward(&weights, &reference, tokens[:], 0)
	if !testing.expect(t, ok) {
		return
	}
	actual, failure := inkling2_vk_forward(&engine, tokens[:], 0)
	if !testing.expect_value(t, failure, vk.Vk_Error.None) {
		return
	}
	testing.expect(t, engine.logits == engine.gate_up && engine.readback.size == DFLASH_BLOCK*7*4)
	for value, index in actual {
		testing.expect(t, math.abs(value-expected[index]) < 3e-3)
	}
	for index in 512..<len(tokens) {
		actual, failure = inkling2_vk_forward(&engine, tokens[index:][:1], index)
		if !testing.expect_value(t, failure, vk.Vk_Error.None) {
			return
		}
	}
	for value, index in actual {
		testing.expect(t, math.abs(value-expected[index]) < 3e-3)
	}
	testing.expect(t, engine.total_routes == 16 && engine.resident_hits == 0)
}
