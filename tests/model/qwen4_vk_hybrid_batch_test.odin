package model

// Tests for the batched hybrid path (QW4-I3): synthetic trunk-enabled parity
// and rollback run by default; the real 35B parity/benchmark run is gated
// behind TERNSHIFT_TEST_QWEN4_BATCH_FULL=1 and must run once standalone
// under `-o:speed -microarch:native` with ODIN_TEST_THREADS=1.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import gguf "../gguf"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512 :: u64(192) << 20

qwen4_vk_hybrid_batch_reserve_bytes :: proc(tokens: int) -> u64 {
	return QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512 * u64(tokens) / 512
}

@(test)
test_qwen4_batch_device_budget :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens((5 << 30)-1), 512)
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(5 << 30), 2048)
	ratios := [1]i32{16}
	weights := Qwen4_Weights{cfg = {
		embedding_length = 2048, hc_count = 4, hc_low_rank = 64,
		head_count = 16, head_count_kv = 2, key_length = 256,
		indexer_head_count = 16, indexer_key_length = 128,
		ssm_state_size = 128, ssm_time_step_rank = 32, compress_ratios = ratios[:],
		expert_count = 256, expert_used_count = 8, expert_ff_len = 512, shared_ff_len = 512,
		vocab_size = 151936,
	}}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights, slab_stride = 1152 << 10, hadamard_enabled = true}
	for budget in ([?]u64{2560 << 20, 3328 << 20, 8 << 30}) {
		executor.plan_budget_bytes = budget
		executor.kv_initial_rows = qwen4_vk_hybrid_kv_initial_rows(8192, 0, budget)
		tokens := qwen4_vk_hybrid_prefill_chunk(&executor)
		slots := qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride, budget)
		testing.expect_value(t, slots, QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS)
		batch: Qwen4_Vk_Hybrid_Batch
		actual := u64(slots)*executor.slab_stride
		for spec in qwen4_vk_hybrid_batch_specs(&executor, &batch, executor.kv_initial_rows, true, tokens) {
			if spec.kind == .Device_Local || spec.kind == .Device_Mapped {
				actual += u64(spec.elems)*size_of(f32)
			}
		}
		reserve := qwen4_vk_hybrid_batch_device_bytes_at(&executor, tokens)
		testing.expect(t, qwen4_vk_hybrid_batch_device_bytes_at(&executor, tokens/2) < reserve)
		testing.expect_value(t, reserve, actual + (8 << 20))
		testing.expect(t, reserve < qwen4_vk_hybrid_batch_reserve_bytes(tokens))
	}
}

@(test)
test_qwen4_borrow_carve :: proc(t: ^testing.T) {
	chunks := [?]vk.Buffer{{handle = 1, size = 1024}, {handle = 2, size = 768}}
	slabs := [?]Qwen4_Vk_Hybrid_Slab{
		{chunk = 0}, {chunk = 0, offset = 512}, {chunk = 1}, {chunk = 1, offset = 384},
	}
	sizes: [36]u64
	sizes[0], sizes[2], sizes[35] = 200, 512, 500
	windows, head, ok := qwen4_borrow_carve(chunks[:], slabs[:], sizes)
	testing.expect(t, ok && head == 1)
	for window, index in windows.buffers {
		testing.expect_value(t, window.size, sizes[index])
		if window.size == 0 {
			continue
		}
		testing.expect(t, window.base%256 == 0 && window.vram_bytes == 0 && window.memory == 0)
		testing.expect(t, window.base+window.size <= chunks[int(window.handle)-1].size)
		testing.expect(t, window.handle != 1 || window.base >= 512)
		for other in windows.buffers[:index] {
			testing.expect(t, window.handle != other.handle || window.base >= other.base+other.size || other.base >= window.base+window.size)
		}
	}
	sizes = {}
	sizes[0] = 256
	windows, head, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes, 384, 768)
	testing.expect(t, ok && head == 2 && windows.buffers[0].base == 0)
	windows, head, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes, 256, 768)
	testing.expect(t, ok && head == 3 && windows.buffers[0].base == 512)
	sizes[0] = 1025
	_, _, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes)
	testing.expect(t, !ok)
}

@(test)
test_qwen4_borrow_slab_limit :: proc(t: ^testing.T) {
	layout := Residency_Layout{expert_slab_bytes = 1024, total_experts = 4, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+4096}
	manager: Residency_Manager
	if !testing.expect(t, residency_manager_init(&manager, layout, 1, 4) == .None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	manager.promote_cooldown_steps = 0
	for expert in 0 ..< 4 {
		testing.expect_value(t, residency_record_access(&manager, 0, expert, u64(expert)), Residency_Access.Promoted)
	}
	testing.expect_value(t, residency_set_slab_limit(&manager, 2), 2)
	testing.expect(t, manager.used_slabs == 2 && manager.total_slabs == 2)
	testing.expect_value(t, manager.vram_budget_bytes, layout.vram_budget_bytes)
	residency_set_slab_limit(&manager, residency_total_for_budget(&manager, manager.vram_budget_bytes))
	testing.expect(t, manager.total_slabs == 4 && manager.used_slabs == 2)
	executor := Qwen4_Vk_Hybrid_Executor{borrow_active = true, borrow_saved_slabs = 4, borrow_head_slabs = 2}
	executor.residency = manager
	executor.residency.vram_budget_bytes -= 1024
	residency_set_slab_limit(&executor.residency, 2)
	qwen4_vk_hybrid_borrow_restore(&executor)
	testing.expect(t, !executor.borrow_active && executor.residency.total_slabs == 3)
}

@(test)
test_qwen4_shrunk_slab_pool_cannot_regrow_past_released_chunks :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	manager := &executor.residency
	if !testing.expect(t, manager.total_slabs > 0) {
		return
	}
	// A budget that leaves room for zero slabs releases every physical chunk.
	discard_budget := manager.dense_bytes + manager.kv_ssm_bytes + RESIDENCY_HEADROOM_BYTES
	_, shrink_err := qwen4_vk_hybrid_shrink_slab_pool(&executor, discard_budget)
	testing.expect_value(t, shrink_err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, manager.total_slabs, 0)
	testing.expect_value(t, manager.slab_cap, 0)
	testing.expect_value(t, len(executor.slabs), 0)
	testing.expect_value(t, len(executor.slab_pool), 0)

	// If the budget later grows, the manager must not raise total_slabs past
	// the storage that was left allocated.
	residency_shrink_to_budget(manager, discard_budget+u64(4)*executor.slab_stride)
	testing.expect_value(t, manager.total_slabs, 0)
}

// The whole pool fits in one chunk here, as on a card whose storage buffer
// range exceeds the pool. Shrinking must still give memory back, and the pool
// must come back at the size the budget allows, with usable descriptors.
@(test)
test_qwen4_slab_pool_regrows_partial_chunk :: proc(t: ^testing.T) {
	KEEP :: 3
	TOKENS :: 12
	SPLIT :: 6
	expected: [TOKENS][]f32
	defer for row in expected {
		delete(row)
	}
	for shrink in ([2]bool{false, true}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		manager := &executor.residency
		if !testing.expect(t, manager.total_slabs > KEEP && len(executor.slab_pool) == 1) {
			return
		}
		for index in 0 ..< TOKENS {
			if shrink && index == SPLIT {
				testing.expect_value(t, qwen4_vk_hybrid_wait_pending(&executor), Qwen4_Vk_Hybrid_Error.None)
				used := executor.vram_accounted_bytes
				pool_bytes := executor.slab_pool[0].size
				held := manager.used_slabs
				manager.kv_ssm_bytes = executor.plan_budget_bytes - manager.dense_bytes - RESIDENCY_HEADROOM_BYTES - KEEP*executor.slab_stride
				_, err := qwen4_vk_hybrid_shrink_slab_pool(&executor, executor.plan_budget_bytes)
				testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
				testing.expect_value(t, len(executor.slab_pool), 0)
				testing.expect(t, executor.vram_accounted_bytes <= used-pool_bytes)
				qwen4_vk_hybrid_regrow_slab_pool(&executor)
				testing.expect_value(t, manager.total_slabs, KEEP)
				testing.expect_value(t, len(executor.slabs), KEEP)
				if !testing.expect_value(t, len(executor.slab_pool), 1) {
					return
				}
				testing.expect_value(t, executor.slab_pool[0].size, KEEP*executor.slab_stride)
				testing.expect_value(t, manager.borrow_refill_len, held)
				executor.counters.gpu_experts = 0
			}
			logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, i32(index%5+1), index)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			if !shrink {
				expected[index] = slice.clone(logits)
				continue
			}
			scale, worst: f32
			for value, at in logits {
				scale = max(scale, abs(expected[index][at]))
				worst = max(worst, abs(value-expected[index][at]))
			}
			testing.expectf(t, worst <= 1e-2*scale, "token %d differs by %v of %v", index, worst, scale)
		}
		testing.expect(t, executor.counters.gpu_experts > 0)
	}
}

@(test)
test_qwen4_offload_wave_wrap_and_limits :: proc(t: ^testing.T) {
	buckets: [12]Qwen4_Route_Bucket
	for &bucket, index in buckets {
		bucket = {expert_id = i32(index), slab_index = -1, offset = i32(500-index*32), count = 32}
	}
	wave: [4]Qwen4_Vk_Hybrid_Grouped_Entry
	count, rows := qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 7, 900, 8, 512, 512, 2048, 4096)
	testing.expect_value(t, count, 4)
	testing.expect_value(t, rows, 128)
	for entry, index in wave {
		testing.expect_value(t, entry.offset, u64((7+index)%8)*4096)
		testing.expect_value(t, entry.chunk, 0)
		testing.expect_value(t, entry.gpu_offset, 900+32*index)
		testing.expect_value(t, entry.bucket, buckets[7+index])
	}
	for bounds in ([][4]int{{7, 6, 512, 3}, {7, 8, 65, 2}, {11, 8, 512, 1}, {7, 2, 512, 1}, {7, 8, 31, 0}}) {
		count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], bounds[0], 900, bounds[1], bounds[2], 512, 2048, 4096)
		testing.expect_value(t, count, bounds[3])
		testing.expect_value(t, rows, count*32)
	}
	buckets[0].count = 192
	buckets[1].count = 64
	count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 0, 0, 8, 256, 512, 2048, 4096)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, rows, 256)
	buckets[1].count = QWEN4_VK_HYBRID_BATCH_MAX_VERIFY
	count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 0, 0, 8, 512, 512, 2048, 4096)
	testing.expect_value(t, count, 1)
	testing.expect_value(t, rows, 192)
}

// Grouped expert GEMM waves compute each expert row as the per-bucket GEMM
// does (same tile, same K order), so prefill logits must match closely across
// IQ formats, with the down rows landing at each bucket's own output slot.
// Small buckets take GEMV-M instead, whose FMA association differs slightly.
@(test)
test_qwen4_vk_hybrid_grouped_expert_gemm_matches_per_bucket :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	formats := [2][2]tensor.DType{{.IQ3_S, .IQ2_S}, {.IQ2_XXS, .IQ3_XXS}}
	for &block, layer in fx.weights.blocks {
		gate_dtype, down_dtype := formats[layer][0], formats[layer][1]
		rng := Qwen4_Vk_Hybrid_Rng{state = 0x5EED_6E0B+u64(layer)*0x100}
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, down_dtype)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	if !qwen4_vk_hybrid_batch_sdma_active(executor.batch) {
		fmt.println("skipping grouped expert GEMM test: no dedicated transfer queue")
		return
	}
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20}
	want := make([]f32, fx.cfg.vocab_size)
	defer delete(want)
	for grouped in ([2]bool{false, true}) {
		executor.batch.grouped_disabled = !grouped
		qwen4_state_reset(&fx.state)
		before := executor.counters.prefill_grouped_gemm_rows
		logits, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		rows := executor.counters.prefill_grouped_gemm_rows-before
		if grouped {
			testing.expectf(t, rows > 0, "grouped path must run, got %d rows", rows)
			// Small IQ buckets now run through GEMV-M / gemm8 / gemm16, whose
			// per-lane FMA association differs slightly from grouped GEMM.
			testing.expectf(t, qwen4_vk_hybrid_max_error(logits, want) < 5.0e-5, "grouped logits differ by %v", qwen4_vk_hybrid_max_error(logits, want))
		} else {
			testing.expect_value(t, rows, u64(0))
			copy(want, logits)
		}
	}
	executor.batch.grouped_disabled = false
}

@(test)
test_qwen4_vk_hybrid_mixed_iq_prefill_verify_rollback_and_decode :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	formats := [2][2]tensor.DType{{.IQ1_S, .IQ1_M}, {.IQ3_S, .IQ2_S}}
	for &block, layer in fx.weights.blocks {
		gate_dtype, down_dtype := formats[layer][0], formats[layer][1]
		rng := Qwen4_Vk_Hybrid_Rng{state = 0xA92C_53D1+u64(layer)*0x100}
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, down_dtype)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect(t, executor.batched_experts) ||
	   !qwen4_vk_hybrid_test_make_resident(t, &executor) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20}
	drafts := [3]i32{9, 12, 16}
	want_prefill := make([]f32, fx.cfg.vocab_size)
	defer delete(want_prefill)
	want_verify := make([]f32, len(drafts)*fx.cfg.vocab_size)
	defer delete(want_verify)
	got_verify := make([]f32, len(want_verify))
	defer delete(got_verify)
	verify_res := make([]f32, len(drafts)*fx.state.hidden)
	defer delete(verify_res)
	want_decode := make([]f32, fx.cfg.vocab_size)
	defer delete(want_decode)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	for batched in ([2]bool{false, true}) {
		executor.batched_experts = batched
		qwen4_state_reset(&fx.state)
		before := executor.counters
		logits, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
		if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if batched {
			grouped := executor.counters.prefill_grouped_rows-before.prefill_grouped_rows
			gemm := executor.counters.prefill_slab_iq_gemm_rows-before.prefill_slab_iq_gemm_rows
			rows_per_layer := u64(len(prompt)*fx.shape.top_k)
			testing.expect(t, gemm > 0)
			testing.expect_value(t, grouped+gemm, rows_per_layer*u64(fx.cfg.trunk_block_count))
			testing.expect(t, qwen4_vk_hybrid_max_error(logits, want_prefill) < 1.0e-5)
		} else {
			copy(want_prefill, logits)
		}
		verify_out := got_verify if batched else want_verify
		_, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, drafts[:], verify_out, verify_res, &fx.scratch, &fx.pool, &snap)
		if !testing.expect_value(t, verify_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, len(prompt), 1, drafts[:], &fx.scratch, &fx.pool)
		if !testing.expect_value(t, commit_err, Qwen4_Vk_Hybrid_Error.None) ||
		   !testing.expect_value(t, fx.state.pos, len(prompt)+1) {
			return
		}
		executor.residency_phase = .Decode
		next_logits, decode_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 7, len(prompt)+1,
		)
		if !testing.expect_value(t, decode_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if batched {
			testing.expect(t, qwen4_vk_hybrid_max_error(next_logits, want_decode) < 1.0e-5)
			if executor.ctx.caps.timeline_semaphore {
				testing.expect_value(t, executor.batch.verify_graph.ready_value, u64(fx.cfg.trunk_block_count))
				testing.expect_value(t, executor.batch.combine_routes_b.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.batch.row_ids_b.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.decode_graph.residency.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.batch.verify_graph.residency.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.decode_graph.route_readback.kind, vk.Buffer_Kind.Readback)
				testing.expect_value(t, executor.batch.verify_graph.readback.kind, vk.Buffer_Kind.Readback)
				if !executor.decode_graph.predicated {
					testing.expect_value(t, executor.decode_graph.ready_value, u64(fx.cfg.trunk_block_count))
				}
			}
		} else {
			copy(want_decode, next_logits)
		}
	}
	testing.expect(t, qwen4_vk_hybrid_max_error(got_verify, want_verify) < 1.0e-5)
}

@(private)
QWEN4_VK_HYBRID_BATCH_SHAPE :: Qwen4_Vk_Hybrid_Shape {
	width         = 256,
	streams       = 4,
	low_rank      = 128,
	heads         = 2,
	kv_heads      = 1,
	head_dim      = 256,
	rope_dim      = 64,
	experts       = 4,
	top_k         = 2,
	ff            = 256,
	shared_ff     = 256,
	ssm_state     = 128,
	v_heads       = 4,
	indexer_heads = 4,
	indexer_key   = 128,
	vocab         = 64,
	seq           = 32,
}

@(private)
qwen4_vk_hybrid_batch_fixture_init :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE,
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
	hidden := shape.streams*shape.width
	qk_dim := shape.heads*shape.ssm_state
	v_dim := shape.v_heads*shape.ssm_state
	q_dim := shape.heads*shape.head_dim
	kv_dim := shape.kv_heads*shape.head_dim
	fx.weights.token_embd = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 11}, cfg.vocab_size, shape.width, .F32, -0.2, 0.2)
	fx.weights.output = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 12}, cfg.vocab_size, shape.width, .Q8_0, -0.2, 0.2)
	fx.weights.output_hc_norm = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 13}, 1, hidden, .F32, 0.5, 1.5)
	fx.weights.output_hc_down = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 14}, shape.low_rank, hidden, .Q8_0, -0.1, 0.1)
	fx.weights.output_hc_up = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 15}, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)

	rng := Qwen4_Vk_Hybrid_Rng{state = 0xB17C4E33}
	for &block, layer_index in fx.weights.blocks {
		if layer_index == 0 {
			block.kind = .Recurrent
		} else {
			block.kind = .Full_Attention
		}
		block.hc_attn_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, hidden, .F32, 0.5, 1.5)
		block.hc_ffn_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, hidden, .F32, 0.5, 1.5)
		block.hc_attn_down_inject = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.low_rank+shape.streams, hidden, .Q8_0, -0.1, 0.1)
		block.hc_ffn_down_inject = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.low_rank+shape.streams, hidden, .Q8_0, -0.1, 0.1)
		block.hc_attn_up = qwen4_vk_hybrid_fixture_tensor(fx, &rng, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)
		block.hc_ffn_up = qwen4_vk_hybrid_fixture_tensor(fx, &rng, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)
		block.ffn_gate_inp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.experts, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_inp_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_gate_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, .Q8_0, -0.1, 0.1)
		block.ffn_up_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, .Q8_0, -0.1, 0.1)
		block.ffn_down_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, shape.shared_ff, .Q8_0, -0.1, 0.1)
		if block.kind == .Recurrent {
			block.attn_qkv_gate = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*qk_dim+2*v_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.ssm_beta_alpha = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*shape.v_heads, shape.width, .Q8_0, -0.1, 0.1)
			block.ssm_out = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, v_dim, .Q8_0, -0.1, 0.1)
			block.ssm_conv1d = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*inner, cfg.ssm_conv_kernel, .F32, -0.2, 0.2)
			block.ssm_a = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.v_heads, .F32, -1.0, -0.1)
			block.ssm_dt_bias = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.v_heads, .F32, -0.05, 0.05)
			block.ssm_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.ssm_state, .F32, 0.5, 1.5)
		} else {
			block.attn_q = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*q_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_k = qwen4_vk_hybrid_fixture_tensor(fx, &rng, kv_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_v = qwen4_vk_hybrid_fixture_tensor(fx, &rng, kv_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_output = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, q_dim, .Q8_0, -0.1, 0.1)
			block.attn_q_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.head_dim, .F32, 0.5, 1.5)
			block.attn_k_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.head_dim, .F32, 0.5, 1.5)
			block.indexer_q_proj = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.indexer_heads*shape.indexer_key, shape.width, .Q8_0, -0.1, 0.1)
			block.indexer_k_proj = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.indexer_key, shape.width, .Q8_0, -0.1, 0.1)
			block.indexer_q_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.indexer_key, .F32, 0.5, 1.5)
			block.indexer_k_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.indexer_key, .F32, 0.5, 1.5)
		}
	}

	state, state_err := qwen4_state_init(&fx.weights, shape.seq)
	if state_err != .None {
		fmt.printfln("batch fixture state init: %s", qwen4_error_string(state_err))
		return false
	}
	fx.state = state
	if scratch_err := cpu.scratch_init(&fx.scratch, hidden); scratch_err != nil {
		return false
	}
	if pool_err := tensor.thread_pool_init(&fx.pool, 2); pool_err != tensor.Pool_Error.None {
		return false
	}
	return true
}

@(private)
qwen4_vk_hybrid_batch_test_executor :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> bool {
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	if !qwen4_vk_hybrid_test_init(t, executor, fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return false
	}
	if !testing.expectf(t, executor.trunk_enabled, "synthetic batch fixture must enable the GPU trunk") {
		return false
	}
	// Exact-parity fixtures keep every expert row on the GPU; the prefill CPU
	// share is covered by the dedicated split-policy test.
	executor.prefill_cpu_fixed = true
	executor.prefill_cpu_permille = 0
	return true
}

@(private)
qwen4_vk_hybrid_batch_max_diff :: proc(got, want: []f32) -> f32 {
	worst: f32
	for value, index in got {
		worst = max(worst, math.abs(value-want[index]))
	}
	return worst
}

@(test)
test_qwen4_vk_hybrid_rejects_mid_token_retry :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	route := &fx.weights.blocks[0].ffn_gate_inp
	// The GPU router keeps ffn_gate_inp in VRAM, so force the host-read path
	// that the nil-ed weight data below makes fail.
	executor.router_mode = .F32_Host
	route_data := route.data
	tokens := [2]i32{5, 9}
	modes := [2]bool{false, true}
	for batched in modes {
		qwen4_state_reset(&fx.state)
		_, start_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0,
		)
		if !testing.expect_value(t, start_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		count := executor.counters.tokens
		route.data = nil
		failure: Qwen4_Vk_Hybrid_Error
		if batched {
			_, failure = qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], scratch = &fx.scratch, pool = &fx.pool)
		} else {
			_, failure = qwen4_vk_hybrid_forward_token(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, tokens[0], 1,
			)
		}
		route.data = route_data
		testing.expect_value(t, failure, Qwen4_Vk_Hybrid_Error.Unsupported_Weights)
		testing.expect_value(t, executor.counters.tokens, count)
		testing.expect_value(t, fx.state.pos, 1)
		_, retry_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, tokens[0], 1,
		)
		testing.expect_value(t, retry_err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	}
	qwen4_state_reset(&fx.state)
	_, reset_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0,
	)
	testing.expect_value(t, reset_err, Qwen4_Vk_Hybrid_Error.None)
}

@(test)
test_qwen4_vk_hybrid_batch_resident_experts_and_fences :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0xBA7C_4ED0}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34}
	_, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, false)
	if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy(&snap)
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, &snap), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	tokens := [?]i32{4, 8, 11, 19, 23}
	want := make([]f32, len(tokens)*shape.vocab)
	defer delete(want)
	executor.batched_experts = false
	_, want_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], want, scratch = &fx.scratch, pool = &fx.pool)
	if !testing.expect_value(t, want_err, Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_snapshot_restore(&executor, &fx.state, &snap), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	executor.batched_experts = true
	got := make([]f32, len(want))
	defer delete(got)
	if !testing.expect_value(t, vk.submit_guard_begin(&executor.ctx), vk.Vk_Error.None) {
		return
	}
	defer vk.submit_guard_end(&executor.ctx)
	submitted := vk.submission_report(&executor.ctx).samples
	before := executor.counters.batched_blocks
	_, got_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], got, scratch = &fx.scratch, pool = &fx.pool)
	if !testing.expect_value(t, got_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	testing.expect(t, executor.counters.batched_blocks > before)
	report := vk.submission_report(&executor.ctx)
	if executor.ctx.caps.timeline_semaphore {
		testing.expect_value(t, executor.ctx.submit_guard.submits, u64(1))
		testing.expect_value(t, report.samples-submitted, u64(2*fx.cfg.trunk_block_count+1))
	} else {
		testing.expect_value(t, executor.ctx.submit_guard.submits, u64(fx.cfg.trunk_block_count+1))
	}
	testing.expect_value(t, report.unsampled, u64(0))
	for index in 0 ..< len(tokens) {
		row := index*shape.vocab
		check := qwen4_check_logits(got[row:][:shape.vocab], want[row:][:shape.vocab])
		testing.expectf(t, check.cosine >= 0.99999, "row %d cosine %.9f", index, check.cosine)
	}
}

@(test)
test_qwen4_vk_verify_graph_mixed_rows_m2_m5 :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 3}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping verify graph test: timeline semaphores unavailable")
		return
	}
	placements := [?][2]int{{0, 0}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		layer, expert := placement[0], placement[1]
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, layer, expert)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	tokens := [?]i32{5, 9, 3, 12, 4, 8, 11, 19, 23, 29, 31, 2, 7, 3}
	windows := [?]int{2, 3, 4, 5}
	want := make([]f32, len(tokens)*shape.vocab)
	defer delete(want)
	want_res := make([]f32, len(tokens)*fx.state.hidden)
	defer delete(want_res)
	want_tokens: [14]i32
	executor.ctx.caps.timeline_semaphore = false
	pos := 0
	for count in windows {
		result, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count],
			want[pos*shape.vocab:][:count*shape.vocab], want_res[pos*fx.state.hidden:][:count*fx.state.hidden],
			&fx.scratch, &fx.pool,
		)
		if !testing.expectf(t, err == .None, "fallback M=%d: %v (%v)", count, err, executor.last_vk_error) {
			return
		}
		for token in 0 ..< count {
			want_tokens[pos+token] = result.tokens[token]
		}
		pos += count
	}
	qwen4_state_reset(&fx.state)
	executor.ctx.caps.timeline_semaphore = true
	before := executor.counters
	pos = 0
	for count, round in windows {
		got: [5*QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
		got_res: [5*QWEN4_VK_HYBRID_BATCH_SHAPE.width*QWEN4_VK_HYBRID_BATCH_SHAPE.streams]f32
		result, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count], got[:count*shape.vocab], got_res[:count*fx.state.hidden],
			&fx.scratch, &fx.pool,
		)
		if !testing.expectf(t, err == .None, "graph M=%d round %d: %v (%v)", count, round, err, executor.last_vk_error) {
			return
		}
		for token in 0 ..< count {
			testing.expect_value(t, result.tokens[token], want_tokens[pos+token])
			row := got[token*shape.vocab:][:shape.vocab]
			ref := want[(pos+token)*shape.vocab:][:shape.vocab]
			qwen4_verify_expect_logits(t, row, ref, count, token)
			qwen4_verify_expect_close(t,
				got_res[token*fx.state.hidden:][:fx.state.hidden],
				want_res[(pos+token)*fx.state.hidden:][:fx.state.hidden], count, token, "residual")
		}
		pos += count
	}
	graph := &executor.batch.verify_graph
	if !testing.expect_value(t, graph.ready_value, u64(len(windows)*fx.cfg.trunk_block_count)) {
		return
	}
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts, u64(len(tokens)*len(placements)))
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(len(tokens)))

	// Reuse the verify graph and snapshot across partial-accept rollbacks of
	// the M=5 mixed window.
	prefix := tokens[:4]
	verify_tokens := tokens[4:9]
	next_token: i32 = 27
	vocab := shape.vocab
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	// An image in system memory restores the same state.
	host_snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&host_snap, &executor, &fx.state, in_vram = false), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&host_snap, &executor)
	for accepted in ([]int{0, 2, 4}) {
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix, 0, false); !testing.expectf(t, err == .None, "accepted %d prefix: %v", accepted, err) {
			return
		}
		if accepted > 0 {
			if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, verify_tokens[:accepted], 4, false); !testing.expectf(t, err == .None, "accepted %d replay: %v", accepted, err) {
				return
			}
		}
		clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, clean_err == .None, "accepted %d clean next: %v", accepted, clean_err) {
			return
		}
		want_logits := make([]f32, vocab)
		copy(want_logits, clean_logits)
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix, 0, false); !testing.expectf(t, err == .None, "accepted %d rollback prefix: %v", accepted, err) {
			delete(want_logits)
			return
		}
		if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, accepted > 0 ? &snap : &host_snap); !testing.expectf(t, save_err == .None, "accepted %d save: %v", accepted, save_err) {
			delete(want_logits)
			return
		}
		verify_snap: ^Qwen4_Vk_Hybrid_Snapshot = nil
		if accepted > 0 {
			verify_snap = &snap
		}
		result, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify_tokens, nil, nil, &fx.scratch, &fx.pool, verify_snap)
		if !testing.expectf(t, err == .None, "accepted %d verify: %v", accepted, err) || !testing.expect_value(t, result.count, 5) {
			delete(want_logits)
			return
		}
		if commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, accepted > 0 ? &snap : &host_snap, 4, accepted, verify_tokens, &fx.scratch, &fx.pool); !testing.expectf(t, commit_err == .None, "accepted %d commit: %v", accepted, commit_err) {
			delete(want_logits)
			return
		}
		testing.expect_value(t, fx.state.pos, 4+accepted)
		got_logits, got_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, got_err == .None, "accepted %d next: %v", accepted, got_err) {
			delete(want_logits)
			return
		}
		worst := qwen4_vk_hybrid_batch_max_diff(got_logits, want_logits)
		testing.expectf(t, worst <= 1.0e-5, "accepted %d rollback max diff %g", accepted, worst)
		testing.expect_value(t, qwen4_argmax(got_logits), qwen4_argmax(want_logits))
		delete(want_logits)
	}
}

@(private)
qwen4_verify_expect_close :: proc(t: ^testing.T, got, reference: []f32, tokens, position: int, label: string) {
	tolerance: f32 = 1.0e-5
	if tokens > 1 && !QWEN4_VK_F32_KV {
		scale: f32
		for value in reference {
			scale = max(scale, math.abs(value))
		}
		tolerance = max(tolerance, math.F16_EPSILON * scale)
	}
	difference := qwen4_vk_hybrid_batch_max_diff(got, reference)
	testing.expectf(t, difference <= tolerance, "M=%d position %d %s differ from decode by %g (limit %g)",
		tokens, position, label, difference, tolerance)
}

@(private)
qwen4_verify_expect_logits :: proc(t: ^testing.T, got, reference: []f32, tokens, position: int) {
	qwen4_verify_expect_close(t, got, reference, tokens, position, "logits")
	testing.expect_value(t, qwen4_argmax(got), qwen4_argmax(reference))
	got_values := [5]f32{-math.INF_F32, -math.INF_F32, -math.INF_F32, -math.INF_F32, -math.INF_F32}
	reference_values := got_values
	got_top, reference_top: [5]int
	for value, index in got {
		qwen4_insert_top(got_values[:], got_top[:], value, index)
		qwen4_insert_top(reference_values[:], reference_top[:], reference[index], index)
	}
	slice.sort(got_top[:])
	slice.sort(reference_top[:])
	testing.expect_value(t, got_top, reference_top)
}

@(test)
test_qwen4_prefill_expert_group_limits :: proc(t: ^testing.T) {
	buckets: [9]Qwen4_Route_Bucket
	for &bucket in buckets {
		bucket.count = 7
	}
	group_count :: qwen4_vk_hybrid_batch_prefill_expert_group_count
	testing.expect_value(t, group_count(nil, 1, offloaded = false, low_priority = true), 0)
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, low_priority = true), 8)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = false, low_priority = false), 9)

	buckets[0].count = 65
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, low_priority = true), 7)
	buckets[0].count = 512
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, low_priority = true), 1)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = false, low_priority = false), 1)

	buckets[0].count = 32
	buckets[1].count = 32
	buckets[0].promoted = true
	buckets[2].promoted = true
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, low_priority = true), 2)
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = true, low_priority = true), 1)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = true, low_priority = false), 2)
}

@(test)
test_qwen4_vk_hybrid_batch_defers_staging_promoted_experts :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	cfg := &fx.weights.cfg
	executor := Qwen4_Vk_Hybrid_Executor{weights = &fx.weights}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 2, cfg.trunk_block_count, cfg.expert_count)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	slabs: [2]Qwen4_Vk_Hybrid_Slab
	slab_pool: [1]vk.Buffer
	executor.slabs = slabs[:]
	executor.slab_pool = slab_pool[:]
	block := &fx.weights.blocks[0]
	tensors := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	offsets: [3]u64
	capacities: [3]u64
	for weights, index in tensors {
		offsets[index] = executor.slab_stride
		capacities[index] = u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(weights))+4
		executor.slab_stride += capacities[index]
	}
	executor.gate_capacity = capacities[0]
	executor.up_capacity = capacities[1]
	executor.down_capacity = capacities[2]
	executor.up_offset = offsets[1]
	executor.down_offset = offsets[2]
	staging := make([]u8, int(executor.slab_stride)*len(slabs))
	defer delete(staging)
	for &value in staging {
		value = 0xff
	}
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = QWEN4_VK_HYBRID_BATCH_MAX_TOKENS}
	batch.offload_staging.mapped = raw_data(staging)
	if !testing.expect(t, qwen4_batch_routes_init(&batch.routes, 1, cfg.expert_count, cfg.expert_used_count)) {
		return
	}
	defer qwen4_batch_routes_destroy(&batch.routes)
	if !testing.expect(t, qwen4_batch_routes_build(&batch.routes, 1, []i32{1, 3}, []f32{0.25, 0.75})) {
		return
	}
	residency_sketch_add(&executor.residency, 0, 1)
	residency_sketch_add(&executor.residency, 0, 3)
	gpu_entries, cpu_entries, err := qwen4_vk_hybrid_batch_moe_split(&executor, &batch, 0, true)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, gpu_entries, 2)
	testing.expect_value(t, cpu_entries, 0)
	testing.expect_value(t, executor.counters.uploads, u64(0))
	if !testing.expect_value(t, len(batch.routes.gpu_buckets), 2) ||
	   !testing.expect_value(t, executor.pending_upload_count, 0) {
		return
	}
	for bucket, slot in batch.routes.gpu_buckets {
		expert := int(bucket.expert_id)
		slab_base := slot*int(executor.slab_stride)
		testing.expect_value(t, residency_slab_for(&executor.residency, 0, expert), -1)
		testing.expect(t, bucket.promoted)
		testing.expect_value(t, staging[slab_base], 0xff)
		testing.expect_value(t, qwen4_vk_hybrid_batch_stage_expert(&executor, 0, expert, batch.offload_staging.mapped, u64(slab_base)), Qwen4_Vk_Hybrid_Error.None)
		for weights, index in tensors {
			raw := expert_slice(weights, expert)
			want := raw
			want_gpu: []u8
			if weights.dtype == .Q8_0 {
				gpu_len := qwen4_vk_hybrid_gpu_expert_slice_bytes(weights)
				want_gpu = make([]u8, gpu_len)
				defer delete(want_gpu)
				if !testing.expect(t, quant.repack_q8_0_for_gpu_into(want_gpu, raw), "repack fixture Q8_0 expert") {
					return
				}
				want = want_gpu
			}
			start := slab_base+int(offsets[index])
			testing.expect_value(t, mem.compare(staging[start:][:len(want)], want), 0)
			testing.expect_value(t, mem.compare(staging[start+len(want):][:4], []u8{0, 0, 0, 0}), 0)
		}
		qwen4_vk_hybrid_finish_upload(&executor, int(bucket.slab_index), false)
	}
	testing.expect_value(t, executor.residency.used_slabs, 0)
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_op2_grid_respects_caps :: proc(t: ^testing.T) {
	caps := vk.Device_Caps{
		max_compute_shared_memory_size    = 32 * 1024,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size        = {256, 64, 64},
		max_compute_workgroup_count       = {65535, 65535, 65535},
	}
	check_grid :: proc(
		t: ^testing.T,
		caps: ^vk.Device_Caps,
		pool_total, token_count, idx_heads, idx_dim: int,
		expect_tiled: bool,
		min_total_wgs: u32,
	) {
		gx, gy := qwen4_vk_hybrid_batch_qsa_op2_grid(caps, pool_total, token_count, idx_heads, idx_dim)
		testing.expect(t, gx >= 1 && gy >= 1, "grid dimensions must be positive")
		if caps != nil {
			if caps.max_compute_workgroup_count[0] > 0 {
				testing.expect(t, gx <= caps.max_compute_workgroup_count[0], "gx exceeds device cap")
			}
			if caps.max_compute_workgroup_count[1] > 0 {
				testing.expect(t, gy <= caps.max_compute_workgroup_count[1], "gy exceeds device cap")
			}
		}
		pools_per_wg := (pool_total + int(gx) - 1) / int(gx)
		tokens_per_wg := (token_count + int(gy) - 1) / int(gy)
		testing.expect(t, int(gx)*pools_per_wg >= pool_total, "grid must cover every pool")
		testing.expect(t, int(gy)*tokens_per_wg >= token_count, "grid must cover every token")
		testing.expect(t, gx*gy >= min_total_wgs, "grid must expose enough workgroup parallelism")
		if expect_tiled {
			if idx_heads*idx_dim <= QWEN4_VK_HYBRID_QSA_OP2_WIDE_TILE_MAX_Q {
				testing.expect(t, tokens_per_wg <= QWEN4_VK_HYBRID_QSA_OP2_TOKEN_TILE, "wide tile must stay within token tile limit")
			} else {
				testing.expect(t, tokens_per_wg*idx_heads*idx_dim <= QWEN4_VK_HYBRID_QSA_OP2_QUERY_FLOATS, "tile queries must fit shared cache")
			}
			testing.expect(t, pools_per_wg <= QWEN4_VK_HYBRID_QSA_OP2_POOLS_PER_WG, "pools per workgroup must stay bounded")
		} else {
			testing.expect_value(t, pools_per_wg, 1)
			testing.expect_value(t, tokens_per_wg, 1)
		}
	}

	// M=1 and M=2 stay on 1-pool-per-WG for decode/small-M occupancy; M>=4 tile with >=256 WGs.
	check_grid(t, &caps, 16384, 1, 4, 128, false, 16384)
	check_grid(t, &caps, 16384, 2, 4, 128, false, 16384)
	check_grid(t, &caps, 16384, 4, 4, 128, true, 256)
	check_grid(t, &caps, 16384, 16, 4, 128, true, 256)
	check_grid(t, &caps, 16384, 282, 4, 128, true, 256)

	// idx_heads * idx_dim <= 1024 uses token tile 8 to halve pool_keys traffic.
	_, gy_512 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 4, 128)
	testing.expect_value(t, gy_512, u32(8))
	_, gy_1024 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 8, 128)
	testing.expect_value(t, gy_1024, u32(8))
	_, gy_2048 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 16, 128)
	testing.expect_value(t, gy_2048, u32(64))

	low_shared := caps
	low_shared.max_compute_shared_memory_size = 8 * 1024
	check_grid(t, &low_shared, 16384, 282, 4, 128, false, 16384)

	check_grid(t, &caps, 1024, 16, 16, 256, false, 1024)
	check_grid(t, nil, 1024, 16, 4, 128, false, 1024)

	z_x, z_y := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 0, 16, 4, 128)
	testing.expect_value(t, z_x, u32(0))
	testing.expect_value(t, z_y, u32(0))
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_tiled_rank_rows :: proc(t: ^testing.T) {
	// Small pool counts keep single-workgroup op=3.
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(4, 16, 1024, 1 << 20), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 0, 2048, 1 << 20), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 16, 0, 1 << 20), 0)

	// 8 tiles -> row_stride = 8*256 + 2 = 2050 words.
	row_stride := u64(8*QWEN4_VK_HYBRID_QSA_RANK_TILE + 2)
	scores := u64(64 * 2048)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + row_stride - 1), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + row_stride), 1)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride), 10)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride, max_wg_x = 7), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride, max_wg_x = 8, max_wg_y = 4), 4)
}

@(test)
test_qwen4_vk_hybrid_batch_gsq_verify_matches_decode :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.width = 2048
	shape.ff = 512
	shape.shared_ff = 512
	shape.heads = 8
	shape.v_heads = 16
	shape.seq = 32
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x51A2_7C3D}
	qk_dim := shape.heads*shape.ssm_state
	v_dim := shape.v_heads*shape.ssm_state
	q_dim := shape.heads*shape.head_dim
	kv_dim := shape.kv_heads*shape.head_dim

	make_2d := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int, dtype: tensor.DType) -> Tensor_View {
		view := qwen4_vk_hybrid_fixture_random_expert(fx, rng, rows, cols, rows, 1, dtype)
		view.info.dims = {u64(cols), u64(rows), 0, 0}
		view.info.n_dims = 2
		return view
	}
	make_q6_k := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int) -> Tensor_View {
		row_bytes := tensor.dtype_byte_size(.Q6_K, cols)
		payload := make([]u8, rows*row_bytes)
		for &b in payload {
			b = u8(qwen4_vk_hybrid_rand(rng, 0, 256))
		}
		for off := 0; off < len(payload); off += 210 {
			payload[off+208] = 0x00
			payload[off+209] = 0x0c
		}
		append(&fx.payloads, payload)
		info := new(gguf.Tensor)
		info.dims = {u64(cols), u64(rows), 0, 0}
		info.n_dims = 2
		info.type = .Q6_K
		info.nbytes = u64(len(payload))
		append(&fx.infos, info)
		return Tensor_View{info = info, data = payload, dtype = .Q6_K, rows = rows, cols = cols}
	}

	make_bf16 := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int) -> Tensor_View {
		payload := make([]u8, rows*cols*2)
		words := slice.reinterpret([]u16, payload)
		for &w in words {
			v := qwen4_vk_hybrid_rand(rng, -0.1, 0.1)
			w = u16(transmute(u32)v >> 16)
		}
		append(&fx.payloads, payload)
		info := new(gguf.Tensor)
		info.dims = {u64(cols), u64(rows), 0, 0}
		info.n_dims = 2
		info.type = .BF16
		info.nbytes = u64(len(payload))
		append(&fx.infos, info)
		return Tensor_View{info = info, data = payload, dtype = .BF16, rows = rows, cols = cols}
	}

	fx.weights.output = make_q6_k(&fx, &rng, shape.vocab, shape.width)
	b0 := &fx.weights.blocks[0]
	b0.attn_qkv_gate = make_2d(&fx, &rng, 2*qk_dim+2*v_dim, shape.width, .Q4_K)
	b0.ssm_beta_alpha = make_bf16(&fx, &rng, 2*shape.v_heads, shape.width)
	b0.ssm_out = make_q6_k(&fx, &rng, shape.width, v_dim)
	b0.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ3_S)

	b1 := &fx.weights.blocks[1]
	b1.attn_q = make_2d(&fx, &rng, 2*q_dim, shape.width, .IQ4_XS)
	b1.attn_k = make_bf16(&fx, &rng, kv_dim, shape.width)
	b1.attn_v = make_bf16(&fx, &rng, kv_dim, shape.width)
	b1.attn_output = make_2d(&fx, &rng, shape.width, q_dim, .Q5_K)
	b1.indexer_q_proj = make_bf16(&fx, &rng, shape.indexer_heads*shape.indexer_key, shape.width)
	b1.indexer_k_proj = make_bf16(&fx, &rng, shape.indexer_key, shape.width)
	b1.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_S)
	b1.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_S)
	b1.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ2_S)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	placements := [?][2]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, placement[0], placement[1], slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, placement[0], placement[1])
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)

	prompt := make([]i32, 20)
	defer delete(prompt)
	for i in 0 ..< len(prompt) {
		prompt[i] = i32((i*7 + 3) % shape.vocab)
	}
	start := 8
	rows := len(prompt) - start
	vocab := shape.vocab
	ref_logits := make([]f32, rows*vocab)
	defer delete(ref_logits)
	got_logits := make([]f32, 4*vocab)
	defer delete(got_logits)

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:start], 0, false); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	for r in 0 ..< rows {
		logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[start+r], start+r)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		copy(ref_logits[r*vocab:][:vocab], logits)
	}

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:start], 0, false); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	for r := 0; r < rows; r += 4 {
		count := min(4, rows-r)
		inputs := prompt[start+r:][:count]
		_, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, inputs, got_logits[:count*vocab], nil, &fx.scratch, &fx.pool, &snap)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if count > 1 {
			if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, start+r, count, inputs, &fx.scratch, &fx.pool); !testing.expect_value(t, cerr, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
		}
		for k in 0 ..< count {
			diff := qwen4_vk_hybrid_max_error(got_logits[k*vocab:][:vocab], ref_logits[(r+k)*vocab:][:vocab])
			testing.expectf(t, diff < 1.0e-3, "pos=%d max_diff=%g", start+r+k, diff)
		}
	}
}

// qwen4_hybrid_batch_test_sdma_active builds the lazily allocated batch
// workspace of a frozen executor with a short prefill and reports whether the
// executor streams miss experts over a dedicated SDMA transfer queue.
@(private)
qwen4_vk_hybrid_batch_test_sdma_active :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> bool {
	warmup := [4]i32{1, 2, 3, 4}
	_, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, executor, warmup[:], 0, true)
	if !testing.expectf(t, err == .None, "warmup: %s", qwen4_vk_hybrid_error_string(err)) {
		return false
	}
	qwen4_state_reset(&fx.state)
	return qwen4_vk_hybrid_batch_sdma_active(executor.batch)
}

// qwen4_hybrid_batch_expect_offload_policy runs one frozen prefill through a
// cold executor and checks where the offload policy placed the routed experts.
// The fixture must route every token to every expert, so each bucket holds as
// many rows as the prompt. With `sdma`, a dedicated SDMA transfer queue
// streams every miss from `QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES`
// rows on with no per-layer cap. Without one the copies share the compute
// queue, so only buckets of at least `QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES`
// rows are streamed and at most `offload_slots` of them per layer; the rest
// run on the CPU. `want` is the resident reference for the same prompt.
@(private)
qwen4_vk_hybrid_batch_expect_offload_policy :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	prompt: []i32,
	want: []f32,
	sdma: bool,
) {
	experts := fx.cfg.expert_count
	blocks := fx.cfg.trunk_block_count
	streamed := 0
	if sdma {
		streamed = experts
	} else if len(prompt) >= QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES {
		streamed = min(executor.batch.offload_slots, experts)
	}
	label := sdma ? "sdma" : "fallback"
	qwen4_state_reset(&fx.state)
	before := qwen4_vk_hybrid_counters(executor)
	got, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, executor, prompt, 0, true)
	if !testing.expectf(t, err == .None, "%s offload: %s", label, qwen4_vk_hybrid_error_string(err)) {
		return
	}
	after := qwen4_vk_hybrid_counters(executor)
	testing.expectf(t, qwen4_vk_hybrid_batch_sdma_active(executor.batch) == sdma,
		"%s rows=%d: sdma_active must stay %v", label, len(prompt), sdma)
	gpu := int(after.gpu_experts-before.gpu_experts)
	cpu := int(after.cpu_experts-before.cpu_experts)
	testing.expectf(t, gpu == len(prompt)*streamed*blocks,
		"%s rows=%d: %d streamed experts per layer, want %d", label, len(prompt), gpu/max(len(prompt)*blocks, 1), streamed)
	testing.expectf(t, cpu == len(prompt)*(experts-streamed)*blocks,
		"%s rows=%d: %d CPU experts per layer, want %d", label, len(prompt), cpu/max(len(prompt)*blocks, 1), experts-streamed)
	if streamed == experts {
		// Every expert ran the same GPU grouped GEMMs as the resident run.
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(want), mem.slice_to_bytes(got)), 0)
	} else {
		// The CPU tier dequantizes and accumulates in another order, so only
		// the logits of a fully streamed run are byte for byte the reference.
		// A run that kept misses on the CPU must still produce real logits.
		finite, non_zero := true, false
		for value in got {
			finite = finite && !math.is_nan(value) && !math.is_inf(value)
			non_zero = non_zero || value != 0
		}
		testing.expectf(t, finite && non_zero, "%s rows=%d: logits must be finite and non-zero", label, len(prompt))
	}
}

// test_qwen4_vk_hybrid_batch_sdma_offload_and_fallback checks both offload
// policies of `qwen4_vk_hybrid_batch_moe_split` on the same routes. A
// dedicated SDMA transfer queue streams every miss expert from 8 rows on with
// no per-layer cap. The compute-queue fallback (no dedicated transfer queue)
// streams only from 32 rows and at most `offload_slots` experts per layer;
// smaller misses stay on the CPU.
@(test)
test_qwen4_vk_hybrid_batch_sdma_offload_and_fallback :: proc(t: ^testing.T) {
	// 24 experts with top_k=24: every token visits every expert, so each bucket
	// holds as many rows as the prompt. The experts outnumber the staging cap
	// (`offload_slots` is at most 8) and the 16 scratch slots, so both policies wrap
	// their rings within each layer.
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.experts = 24
	shape.top_k = 24
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	experts := fx.cfg.expert_count
	blocks := fx.cfg.trunk_block_count
	vocab := fx.weights.cfg.vocab_size
	// At the SDMA dense cutoff, between the two cutoffs, and at the fallback
	// cutoff.
	lengths := [3]int{
		QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES,
		(QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES + QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES)/2,
		QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES,
	}
	prompt: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES]i32
	for &token, index in prompt {
		token = i32(index%7+1)
	}
	want := make([]f32, vocab*len(lengths))
	defer delete(want)

	// Resident reference: a cold chunk promotes its active experts into slabs
	// and runs every bucket from there.
	resident: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &resident) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&resident)
	resident.residency.promote_min_hits = 1
	for rows, index in lengths {
		qwen4_state_reset(&fx.state)
		ref_out, ref_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &resident, prompt[:rows], 0, true)
		if !testing.expectf(t, ref_err == .None, "resident ref rows=%d: %s", rows, qwen4_vk_hybrid_error_string(ref_err)) {
			return
		}
		copy(want[index*vocab:][:vocab], ref_out)
	}

	// Path A: the policy of the device's own queues. Only a device with a
	// dedicated transfer queue and timeline semaphores streams over SDMA;
	// another device follows the fallback policy here as well.
	device: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &device) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&device)
	qwen4_vk_hybrid_set_freeze_promotions(&device, true)
	sdma := qwen4_vk_hybrid_batch_test_sdma_active(t, &fx, &device)
	for rows, index in lengths {
		qwen4_vk_hybrid_batch_expect_offload_policy(t, &fx, &device, prompt[:rows], want[index*vocab:][:vocab], sdma)
	}
	if sdma {
		testing.expectf(t, device.batch.offload_slots > 0 && device.batch.offload_slots < experts,
			"the fixture must outrun the %d staging slots", device.batch.offload_slots)
		testing.expect(t, device.batch.offload_stream.submitted >= u64(len(lengths)*experts*blocks))

		for layer in 0 ..< blocks {
			slab := residency_next_slab(&device.residency, layer)
			if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&device, layer, 0, slab), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			residency_place_expert(&device.residency, slab, layer, 0)
		}
		device.residency.warm_start = true
		qwen4_vk_hybrid_set_freeze_promotions(&device, false)
		device.ctx.low_priority = false
		stream := &device.batch.offload_stream
		promotions := QWEN4_VK_HYBRID_WARM_PREFILL_UPLOADS_PER_LAYER
		misses := experts-1-promotions
		if !testing.expect(t, misses > max(stream.slot_count, device.batch.offload_scratch_slots),
			"mixed residency must wrap both SDMA rings within a layer") {
			return
		}
		qwen4_state_reset(&fx.state)
		before := qwen4_vk_hybrid_counters(&device)
		transfers, refills := stream.submitted, stream.compute_submitted
		rows := lengths[1]
		got, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &device, prompt[:rows], 0, true)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		after := qwen4_vk_hybrid_counters(&device)
		testing.expect_value(t, after.uploads-before.uploads, u64(promotions*blocks))
		testing.expect_value(t, after.gpu_experts-before.gpu_experts, u64(rows*experts*blocks))
		testing.expect_value(t, after.cpu_experts-before.cpu_experts, u64(0))
		testing.expect_value(t, stream.submitted-transfers, u64((experts-1)*blocks))
		testing.expect(t, stream.compute_submitted-refills >= u64(blocks))
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(want[vocab:][:vocab]), mem.slice_to_bytes(got)), 0)
	}

	// Path B: the fallback on a device that does have a dedicated transfer
	// queue. The flag is cleared before the first forward allocates the batch,
	// so no transfer stream exists, as on a device without one.
	fallback: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &fallback) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&fallback)
	fallback.ctx.has_dedicated_transfer = false
	qwen4_vk_hybrid_set_freeze_promotions(&fallback, true)
	for rows, index in lengths {
		qwen4_vk_hybrid_batch_expect_offload_policy(t, &fx, &fallback, prompt[:rows], want[index*vocab:][:vocab], false)
	}
	testing.expectf(t, fallback.batch.offload_slots > 0 && fallback.batch.offload_slots < experts,
		"the fixture must outrun the %d staging slots", fallback.batch.offload_slots)
}
@(test)
test_qwen4_vk_hybrid_batch_mixed_iq_sdma_parity :: proc(t: ^testing.T) {
	// Exercises mixed IQ expert dtypes (IQ2_XXS, IQ3_S, IQ4_XS, IQ1_M) through
	// both <=16-token and <=32-token tiled GEMM paths and SDMA offload streaming.
	// Every expert fits the staging cap, so the compute-queue fallback can also
	// stream the whole layer once a prompt reaches its 32-row cutoff.
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.width = 256
	shape.ff = 256
	shape.shared_ff = 256
	shape.experts = 6
	shape.top_k = 6
	shape.seq = 64
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "mixed iq fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x9e3779b97f4a7c15}
	b0 := &fx.weights.blocks[0]
	b0.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ3_S)
	b1 := &fx.weights.blocks[1]
	b1.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
	b1.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
	b1.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ1_M)

	resident: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &resident) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&resident)
	resident.residency.promote_min_hits = 1

	offload: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &offload) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&offload)
	qwen4_vk_hybrid_set_freeze_promotions(&offload, true)
	qwen4_vk_hybrid_batch_test_sdma_active(t, &fx, &offload)

	// SDMA covers both small-tile branches in
	// qwen4_gemm_accumulate_128x64.glsl: <=16 tokens (10) and <=32 tokens (24).
	// The fallback only streams from its 32-row cutoff, so it covers the <=32
	// and >32 tiles instead.
	if !testing.expectf(t, offload.batch.offload_slots >= shape.experts, "the fixture must fit the %d staging slots", offload.batch.offload_slots) {
		return
	}
	lengths := [2]int{10, 24}
	if !qwen4_vk_hybrid_batch_sdma_active(offload.batch) {
		lengths = {
			QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES,
			QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES*3/2,
		}
	}
	vocab := fx.weights.cfg.vocab_size
	want := make([]f32, vocab)
	defer delete(want)
	for n_tokens in lengths {
		prompt := make([]i32, n_tokens)
		defer delete(prompt)
		for i in 0 ..< n_tokens {
			prompt[i] = i32((i*5+1)%shape.vocab)
		}
		qwen4_state_reset(&fx.state)
		ref_out, ref_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &resident, prompt, 0, true)
		if !testing.expectf(t, ref_err == .None, "iq resident n=%d: %s", n_tokens, qwen4_vk_hybrid_error_string(ref_err)) {
			return
		}
		copy(want, ref_out)

		qwen4_state_reset(&fx.state)
		got_out, got_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &offload, prompt, 0, true)
		if !testing.expectf(t, got_err == .None, "iq offload n=%d: %s", n_tokens, qwen4_vk_hybrid_error_string(got_err)) {
			return
		}
		// Offload streams per-bucket through gemm8/gemm16 while resident uses
		// grouped GEMM, so FMA reduction order differs slightly in FP32.
		max_err := qwen4_vk_hybrid_max_error(got_out, want)
		testing.expectf(t, max_err < 5.0e-5, "iq offload n=%d differs by %v", n_tokens, max_err)
	}
}

@(test)
test_qwen4_vk_hybrid_batch_sparse_qsa_over_2048 :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.seq = 6800
	shape.heads = 8
	shape.kv_heads = 1
	shape.v_heads = 16
	shape.indexer_heads = 16
	prompt := make([]i32, 6554)
	defer delete(prompt)
	for &tok, i in prompt {
		tok = i32((i*7 + 3) % shape.vocab)
	}
	for all_resident in ([2]bool{true, false}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		all_experts := fx.cfg.trunk_block_count*fx.shape.experts
		slab_limit := all_experts if all_resident else all_experts/2
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {max_seq = shape.seq, vram_total_bytes = 1 << 30, slab_limit = slab_limit}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		if !executor.trunk_enabled {
			fmt.println("skipping sparse QSA >2048 test: GPU trunk unavailable")
			return
		}
		if all_resident && !qwen4_vk_hybrid_test_make_resident(t, &executor) {
			return
		}
		qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

		// Prefill across op=3 (2049..4096) and op=7..9 (>4096 with kpool=4 -> rank_tiles > 4).
		all_stops := [?]int{3196, 4769, 5461, 6554}
		half_stops := [?]int{4769, 6554}
		stops := all_resident ? all_stops[:] : half_stops[:]
		for stop in stops {
			qwen4_state_reset(&fx.state)
			logits, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:stop], 0, true)
			if !testing.expectf(t, prefill_err == .None, "resident=%v prefill to %d failed: %v", all_resident, stop, prefill_err) {
				return
			}
			testing.expectf(t, qwen4_first_nonfinite(logits) < 0, "resident=%v prefill logits must be finite at pos %d", all_resident, stop)
			testing.expectf(t, qwen4_first_nonfinite(fx.state.res_hc) < 0, "resident=%v prefill residual must be finite at pos %d", all_resident, stop)

			snap: Qwen4_Vk_Hybrid_Snapshot
			if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			defer qwen4_vk_hybrid_snapshot_destroy(&snap)
			verify_tokens := [4]i32{5, 11, 17, 23}
			verify_logits := make([]f32, len(verify_tokens)*fx.cfg.vocab_size)
			defer delete(verify_logits)
			res, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify_tokens[:], verify_logits, nil, &fx.scratch, &fx.pool, &snap)
			if !testing.expectf(t, verify_err == .None, "resident=%v verify at %d failed: %v", all_resident, stop, verify_err) {
				return
			}
			testing.expect_value(t, res.count, len(verify_tokens))
			testing.expectf(t, qwen4_first_nonfinite(verify_logits) < 0, "resident=%v verify logits must be finite at pos %d", all_resident, stop)
		}
	}
}
