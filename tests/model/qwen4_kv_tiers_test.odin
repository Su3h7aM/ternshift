package model

import "core:os"
import "core:slice"
import "core:testing"

// A new engine that loads the saved blocks and state of a prompt goes on with the same
// logits as an engine that read the prompt. The state is not on a pool boundary.
@(test)
test_qwen4_kv_tiers_resume_in_a_new_engine :: proc(t: ^testing.T) {
	BLOCK :: 8
	dir := profile_test_dir(t, "kv-qwen4")
	defer os.remove_all(dir)
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20, 9}
	suffix := [?]i32{9, 12, 16, 19, 23, 27, 31}
	want: []f32
	defer delete(want)
	root: u128
	for restore in ([]bool{false, true}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !qwen4_vk_hybrid_batch_fixture_init(&fx) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
			return
		}
		tier: Qwen4_Kv_Tier
		if !testing.expect(t, qwen4_kv_tier_init(&tier, &executor, &fx.state, nil, BLOCK)) {
			return
		}
		defer qwen4_kv_tier_destroy(&tier)
		if restore {
			testing.expect_value(t, qwen4_kv_tier_root(&tier, 1), root)
			testing.expect(t, qwen4_kv_tier_root(&tier, 2) != root)
		}
		root = qwen4_kv_tier_root(&tier, 1)
		tiers: KV_Tiers
		if !testing.expect(t, kv_tiers_open(&tiers, root, 0, 1 << 30, dir, BLOCK)) {
			return
		}
		defer kv_tiers_close(&tiers)

		qwen4_state_reset(&fx.state)
		if restore {
			match := kv_tiers_find(&tiers, slice.concatenate([][]i32{prompt[:], suffix[:]}, context.temp_allocator), context.temp_allocator)
			if !testing.expect_value(t, match.pos, len(prompt)) ||
			   !testing.expect(t, qwen4_kv_tier_reserve(&tier, 0, match.pos)) {
				return
			}
			for key, index in match.blocks {
				testing.expect(t, qwen4_kv_tier_load_block(&tier, index*BLOCK, (index+1)*BLOCK, kv_tiers_acquire(&tiers, key)))
				kv_tiers_release(&tiers, key)
			}
			_, ok := qwen4_kv_tier_load_state(&tier, len(match.blocks)*BLOCK, match.pos, kv_tiers_acquire(&tiers, match.state))
			kv_tiers_release(&tiers, match.state)
			if !testing.expect(t, ok) || !testing.expect_value(t, fx.state.pos, len(prompt)) {
				return
			}
		} else {
			if _, err := qwen4_vk_hybrid_forward_batch(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, false,
			); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			parent := tiers.root
			for first := 0; first+BLOCK < len(prompt); first += BLOCK {
				write, ok := kv_tiers_reserve(
					&tiers, parent, .Rows, first, prompt[first:][:BLOCK], qwen4_kv_tier_block_bytes(&tier, first, first+BLOCK),
				)
				testing.expect(t, ok && qwen4_kv_tier_save_block(&tier, first, first+BLOCK, write.payload))
				parent = write.entry.key
				kv_tiers_commit(&tiers, write)
			}
			first := (len(prompt)-1)/BLOCK*BLOCK
			write, ok := kv_tiers_reserve(
				&tiers, parent, .State, first, prompt[first:], qwen4_kv_tier_state_bytes(&tier, first, len(prompt), 0),
			)
			testing.expect(t, ok && qwen4_kv_tier_save_state(&tier, nil, first, fx.state.res_hc, nil, write.payload))
			kv_tiers_commit(&tiers, write)
		}
		logits, err := qwen4_vk_hybrid_forward_batch(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, suffix[:], len(prompt), true,
		)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if restore {
			testing.expect(t, slice.equal(logits, want), "a restored state must give the same bits")
		} else {
			want = slice.clone(logits)
		}
	}
}
