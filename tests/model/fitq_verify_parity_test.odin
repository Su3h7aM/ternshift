package model

import "core:fmt"
import "core:hash"
import "core:os"
import "core:slice"
import "core:testing"
import gguf "../gguf"
import "../tensor"
import tokenizer "../tokenizer"

@(test)
test_fitq_verify_graph_windows :: proc(t: ^testing.T) {
	weights: Qwen4_Weights
	weights.cfg.expert_used_count = 8
	fitq: Qwen4_Vk_Fitq
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights, fitq_vk = &fitq, router_mode = .Q8_0_GPU}
	executor.ctx.caps.timeline_semaphore = true
	for tokens in 1 ..= 9 {
		testing.expect(t, qwen4_vk_verify_graph_supported(&executor, tokens))
		testing.expect_value(t, qwen4_vk_fitq_window(&executor, tokens), tokens <= 5)
	}
	testing.expect(t, !qwen4_vk_verify_graph_supported(&executor, 10))
	weights.cfg.expert_used_count = 9
	testing.expect(t, !qwen4_vk_verify_graph_supported(&executor, 9))
}

// Verify windows of FITQ 2.0 must give each row the hidden state and the logits of plain
// decode, and a decode after a partial accept must continue from the exact prefix:
// the rejected tokens must not change one bit of what comes later.
// TERNSHIFT_TEST_FITQ_BATCH_PARITY=1 runs it with the real model.
@(test)
test_fitq_verify_matches_decode_real_model :: proc(t: ^testing.T) {
	if os.get_env("TERNSHIFT_TEST_FITQ_BATCH_PARITY", context.temp_allocator) != "1" {
		return
	}
	home := os.get_env("HOME", context.temp_allocator)
	model_path := fmt.tprintf("%s/Models/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw.gguf", home)
	ngram_path := fmt.tprintf("%s/Models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-BF16.gguf", home)
	if !os.exists(model_path) || !os.exists(ngram_path) {
		fmt.println("SKIP: model missing:", model_path)
		return
	}
	file, g_err := gguf.open_split_with_companion(model_path, ngram_path, QWEN4_PLE_TABLE_NAME, .Auto)
	if !testing.expect_value(t, g_err, nil) { return }
	defer gguf.close(file)
	weights, w_err := qwen4_weights_load(file)
	if !testing.expect_value(t, w_err, nil) { return }
	defer qwen4_weights_destroy(&weights)
	// The missed experts run on the CPU: with one thread they are almost all the time of the test.
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) { return }
	defer tensor.thread_pool_destroy(&pool)
	executor: Qwen4_Vk_Hybrid_Executor
	if !testing.expect_value(t, qwen4_vk_hybrid_init(&executor, &weights, {max_seq = 320}), Qwen4_Vk_Hybrid_Error.None) { return }
	defer qwen4_vk_hybrid_destroy(&executor)

	tok, tok_err := load_tokenizer(file)
	if !testing.expect_value(t, tok_err, nil) { return }
	defer tokenizer.destroy(&tok)
	corpus, read_err := os.read_entire_file("testdata/baselines/ppl_corpus.txt", context.allocator)
	if !testing.expect(t, read_err == nil) { return }
	defer delete(corpus)
	ids, enc_err := tokenizer.encode(&tok, string(corpus[:4096]), false)
	TOTAL :: 128
	if !testing.expect(t, enc_err == .None && len(ids) >= TOTAL) { return }
	defer delete(ids)

	cfg := &weights.cfg
	hidden, vocab := cfg.hc_count*cfg.embedding_length, cfg.vocab_size
	want_hidden, want_logits := make([]f32, TOTAL*hidden), make([]f32, TOTAL*vocab)
	defer delete(want_hidden)
	defer delete(want_logits)
	WINDOW :: QWEN4_VK_FITQ_PLAN_TOKENS
	testing.expect_value(t, qwen4_vk_hybrid_batch_resize(&executor, WINDOW), Qwen4_Vk_Hybrid_Error.None)
	decode :: proc(t: ^testing.T, executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, pool: ^tensor.Thread_Pool, token: i32, pos: int) -> []f32 {
		logits, err := qwen4_vk_hybrid_forward_token(executor.weights, state, &executor.batch.scratch, pool, executor, token, pos, true)
		testing.expectf(t, err == .None, "decode at %d: %v", pos, err)
		return logits
	}
	Spread :: struct {
		hidden, kld, worst: f64,
		rows, top1:         int,
	}
	compare :: proc(s: ^Spread, hidden, want_hidden, logits, want_logits: []f32) {
		h, _ := fitq_parity_cos_err(want_hidden, hidden)
		_, kld, want_top, top := fitq_parity_kld_cos(want_logits, logits)
		s.hidden += 1 - h
		s.worst = max(s.worst, 1 - h)
		s.kld += kld
		s.rows += 1
		s.top1 += int(want_top == top)
	}
	// Two plain decodes differ also: a missed expert runs on the CPU, and the misses
	// depend on the uploads. This spread is the measure for the windows.
	plain, verify, after: Spread
	by_row: [WINDOW]Spread
	plain_at: [TOTAL]f64
	same_text: f64 // the spread of plain decode at the positions of the verified rows
	for pass in 0 ..< 2 {
		state, _ := qwen4_state_init(&weights, 320)
		defer qwen4_state_destroy(&state)
		if !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &state, true), Qwen4_Vk_Hybrid_Error.None) { return }
		if !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &state), Qwen4_Vk_Hybrid_Error.None) { return }
		for token, pos in ids[:TOTAL] {
			logits := decode(t, &executor, &state, &pool, token, pos)
			if pass == 0 {
				copy(want_logits[pos*vocab:][:vocab], logits)
				copy(want_hidden[pos*hidden:][:hidden], state.res_hc[:hidden])
			} else {
				before := plain.hidden
				defer plain_at[pos] = plain.hidden - before
				compare(&plain, state.res_hc[:hidden], want_hidden[pos*hidden:][:hidden], logits, want_logits[pos*vocab:][:vocab])
			}
		}
	}

	record :: proc(prints: ^[TOTAL]u64, pos: int, hidden, logits: []f32) {
		prints[pos] = hash.fnv64a(slice.to_bytes(hidden)) ~ hash.fnv64a(slice.to_bytes(logits))*3
	}
	// No uploads: the same experts miss in each pass, thus the results are deterministic.
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	first: [TOTAL]u64
	for rejected, pass in ([2]i32{ids[TOTAL-1], ids[3]}) {
		prints: [TOTAL]u64
		state, _ := qwen4_state_init(&weights, 320)
		defer qwen4_state_destroy(&state)
		pos := 0
		for ; pos < 8; pos += 1 {
			_ = decode(t, &executor, &state, &pool, ids[pos], pos)
		}
		snap: Qwen4_Vk_Hybrid_Snapshot
		if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &state), Qwen4_Vk_Hybrid_Error.None) { return }
		defer qwen4_vk_hybrid_snapshot_destroy(&snap)
		rows, row_logits := make([]f32, WINDOW*hidden), make([]f32, WINDOW*vocab)
		defer delete(rows)
		defer delete(row_logits)
		// Window size and accepted tokens: complete and partial accepts, each with plain decode after it.
		windows := [?][2]int{{2, 2}, {2, 1}, {3, 1}, {3, 3}, {4, 2}, {5, 4}, {5, 5}, {4, 1}, {6, 5}, {7, 6}, {8, 7}, {9, 9}, {9, 4}}
		for round := 0; pos + WINDOW + 2 <= TOTAL; round += 1 {
			window := windows[round % len(windows)]
			count, accepted := window[0], window[1]
			testing.expect(t, qwen4_vk_verify_graph_supported(&executor, count))
			inputs := slice.clone(ids[pos:][:count])
			defer delete(inputs)
			// The rejected tokens are wrong ones, thus a leak of their state shows later.
			for &token in inputs[accepted:] {
				token = rejected
			}
			_, err := qwen4_vk_hybrid_verify_batch(&executor, &state, inputs, row_logits, rows, nil, &pool, &snap)
			if !testing.expectf(t, err == .None, "verify %v: %v", window, err) { return }
			for row in 0 ..< accepted {
				at := pos + row
				record(&prints, at, rows[row*hidden:][:hidden], row_logits[row*vocab:][:vocab])
				if pass > 0 {
					continue
				}
				compare(&by_row[row], rows[row*hidden:][:hidden], want_hidden[at*hidden:][:hidden],
					row_logits[row*vocab:][:vocab], want_logits[at*vocab:][:vocab])
				same_text += plain_at[at]
			}
			commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, pos, accepted, inputs[:accepted], nil, &pool)
			if !testing.expectf(t, commit_err == .None, "commit %v: %v", window, commit_err) { return }
			pos += accepted
			for _ in 0 ..< 2 {
				logits := decode(t, &executor, &state, &pool, ids[pos], pos)
				record(&prints, pos, state.res_hc[:hidden], logits)
				if pass == 0 {
					compare(&after, state.res_hc[:hidden], want_hidden[pos*hidden:][:hidden], logits, want_logits[pos*vocab:][:vocab])
				}
				pos += 1
			}
		}
		if pass == 0 {
			first = prints
			continue
		}
		differ, at := 0, -1
		for value, index in prints {
			if value != first[index] {
				differ += 1
				at = index if at < 0 else at
			}
		}
		testing.expectf(t, differ == 0, "rejected token %d: %d positions differ, the first is %d", rejected, differ, at)
	}
	for row, index in by_row {
		fmt.printfln("verify row %d: rows=%d hidden 1-cos mean=%.5f kld=%.5f top1=%d", index, row.rows, row.hidden/f64(row.rows), row.kld/f64(row.rows), row.top1)
		verify.hidden += row.hidden
		verify.worst = max(verify.worst, row.worst)
		verify.kld += row.kld
		verify.rows += row.rows
		verify.top1 += row.top1
	}
	fmt.printfln("plain decode at the verified positions: hidden 1-cos mean=%.5f", same_text/f64(verify.rows))
	names := [3]string{"plain decode", "verify rows", "decode after a window"}
	for spread, index in ([3]Spread{plain, verify, after}) {
		rows := f64(spread.rows)
		what := names[index]
		fmt.printfln("%s: rows=%d hidden 1-cos mean=%.5f worst=%.5f kld=%.5f top1=%d", what, spread.rows, spread.hidden/rows, spread.worst, spread.kld/rows, spread.top1)
		limit := 2*plain.hidden/f64(plain.rows) + 0.001
		testing.expectf(t, spread.hidden/rows <= limit && spread.worst <= 0.1 && spread.top1*100 >= 85*spread.rows,
			"%s: hidden 1-cos mean=%.5f (limit %.5f) worst=%.5f top1=%d/%d", what, spread.hidden/rows, limit, spread.worst, spread.top1, spread.rows)
	}
}
