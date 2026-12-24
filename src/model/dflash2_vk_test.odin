package model

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"
import gguf "../gguf"
import modeldir "../modeldir"
import tokenizer "../tokenizer"
import vk "../vk"

@(test)
test_dflash2_vk_draft_slice_layers_bounds :: proc(t: ^testing.T) {
	testing.expect_value(t, dflash2_vk_draft_slice_layers(0), 1)
	testing.expect_value(t, dflash2_vk_draft_slice_layers(1), vk.MAX_LAYERS_PER_SUBMIT)
	testing.expect_value(t, dflash2_vk_draft_slice_layers(4), vk.MAX_LAYERS_PER_SUBMIT)
	testing.expect_value(t, dflash2_vk_draft_slice_layers(5), vk.MAX_LAYERS_PER_SUBMIT)
	testing.expect_value(t, dflash2_vk_draft_slice_layers(8), vk.MAX_LAYERS_PER_SUBMIT)
	testing.expect_value(t, dflash2_vk_draft_slice_layers(16), vk.MAX_LAYERS_PER_SUBMIT)
}

@(test)
test_lfm3_dflash2_governor_starts_small_and_adapts :: proc(t: ^testing.T) {
	g: LFM3_DFlash2_Governor
	lfm3_dflash2_gov_reset(&g)

	// Starts at 4 nodes (M=5, LDS GEMV-M) even when max_nodes=15.
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 4)
	lfm3_dflash2_gov_record_tree(&g, 4, 2, 3, 15.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 4)
	lfm3_dflash2_gov_record_tree(&g, 4, 2, 3, 15.0e6)

	// Modest acceptance (~2.0) probes 2 and 3, never widens to 7 or 15.
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 2)
	lfm3_dflash2_gov_record_tree(&g, 2, 1, 2, 12.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 3)
	lfm3_dflash2_gov_record_tree(&g, 3, 1, 2, 13.5e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 4)

	// High acceptance saturating 4 unlocks 7, and saturating 7 faster unlocks 15.
	lfm3_dflash2_gov_reset(&g)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 4)
	lfm3_dflash2_gov_record_tree(&g, 4, 3, 4, 16.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 4)
	lfm3_dflash2_gov_record_tree(&g, 4, 3, 4, 16.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 7)
	lfm3_dflash2_gov_record_tree(&g, 7, 5, 6, 21.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 15)
	lfm3_dflash2_gov_record_tree(&g, 15, 5, 6, 31.5e6)
	// 15 loses in tok/s, so governor stays on 7.
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 7)

	// Respects small max_nodes caps.
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 1), 1)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 0), 0)
}

@(test)
test_lfm3_dflash2_governor_backs_off_when_losing :: proc(t: ^testing.T) {
	g: LFM3_DFlash2_Governor
	lfm3_dflash2_gov_reset(&g)

	for _ in 0 ..< DFLASH2_GOV_WARM_SAMPLES {
		n := lfm3_dflash2_gov_choose(&g, 15)
		testing.expect_value(t, n, 4)
		lfm3_dflash2_gov_record_tree(&g, n, 0, 1, 16.0e6)
	}
	// Probes 2 and 3.
	n := lfm3_dflash2_gov_choose(&g, 15)
	testing.expect_value(t, n, 2)
	lfm3_dflash2_gov_record_tree(&g, n, 0, 1, 12.0e6)
	n = lfm3_dflash2_gov_choose(&g, 15)
	testing.expect_value(t, n, 3)
	lfm3_dflash2_gov_record_tree(&g, n, 0, 1, 14.0e6)

	// Picks cheapest (2) until enough samples trigger plain baseline measurement.
	for _ in 0 ..< 2 {
		n = lfm3_dflash2_gov_choose(&g, 15)
		testing.expect_value(t, n, 2)
		lfm3_dflash2_gov_record_tree(&g, n, 0, 1, 12.0e6)
	}
	for _ in 0 ..< DFLASH2_GOV_WARM_SAMPLES {
		testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 0)
		lfm3_dflash2_gov_record_plain(&g, 6.8e6)
	}
	// Pause 1, probe 2, pause 2, probe 2.
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 0)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 2)
	lfm3_dflash2_gov_record_tree(&g, 2, 0, 1, 12.0e6)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 0)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 0)
	testing.expect_value(t, lfm3_dflash2_gov_choose(&g, 15), 2)
}

@(private)
dflash2_find_draft_model :: proc() -> string {
	if !modeldir.ENABLED {
		fmt.println("SKIPPED: LFM3-1.7B-DFlash2*.gguf: model tests are off; run `mise run test --models`")
		return ""
	}
	root := os.get_env(modeldir.ENV, context.temp_allocator)
	if root == "" {
		fmt.printfln("SKIPPED: LFM3-1.7B-DFlash2*.gguf: set %s to the directory holding the model trees", modeldir.ENV)
		return ""
	}
	if found := dflash2_scan_dir_for_gguf(root, 2); found != "" {
		return found
	}
	fmt.printfln("SKIPPED: LFM3-1.7B-DFlash2*.gguf: not found under %s", modeldir.ENV)
	return ""
}

@(private)
dflash2_scan_dir_for_gguf :: proc(dir: string, depth: int) -> string {
	entries, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil {
		return ""
	}
	for entry in entries {
		if entry.type == .Regular &&
		   strings.has_prefix(entry.name, "LFM3-1.7B-DFlash2") &&
		   strings.has_suffix(entry.name, ".gguf") {
			return fmt.aprintf("%s/%s", dir, entry.name, allocator = context.temp_allocator)
		}
	}
	if depth > 0 {
		for entry in entries {
			if entry.type == .Directory {
				if found := dflash2_scan_dir_for_gguf(entry.fullpath, depth - 1); found != "" {
					return found
				}
			}
		}
	}
	return ""
}

@(test)
test_lfm3_vk_dflash2_parity_and_sampling :: proc(t: ^testing.T) {
	target_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if target_path == "" {
		return
	}
	draft_path := dflash2_find_draft_model()
	if draft_path == "" {
		return
	}

	target_file, target_open_err := gguf.open(target_path, .Auto)
	if !testing.expectf(t, target_open_err == .None, "open target: %v", target_open_err) {
		return
	}
	defer gguf.close(target_file)

	draft_file, draft_open_err := gguf.open(draft_path, .Auto)
	if !testing.expectf(t, draft_open_err == .None, "open draft: %v", draft_open_err) {
		return
	}
	defer gguf.close(draft_file)

	weights, weights_err := lfm3_weights_load(target_file)
	if !testing.expectf(t, weights_err == .None, "load target weights: %s", lfm3_error_string(weights_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	tok, tok_err := load_tokenizer(target_file)
	if !testing.expectf(t, tok_err == .None, "load tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	prompt_i32, enc_err := tokenizer.encode(&tok, "The quick brown fox jumps over the lazy dog and then", true)
	if !testing.expectf(t, enc_err == .None && len(prompt_i32) > 0, "encode prompt: %v", enc_err) {
		return
	}
	defer delete(prompt_i32)

	prompt := make([]u32, len(prompt_i32))
	defer delete(prompt)
	for id, i in prompt_i32 {
		prompt[i] = u32(id)
	}

	N_GEN :: 32
	max_seq := len(prompt) + N_GEN + DFLASH2_MAX_BLOCK + 16
	ex: LFM3_Vk_Executor
	if err := lfm3_vk_init(&ex, &weights, LFM3_Vk_Options{max_seq = max_seq, max_batch = 512}); err != .None {
		fmt.printfln("SKIPPED: Vulkan unavailable: %s", lfm3_vk_error_string(err))
		return
	}
	defer lfm3_vk_destroy(&ex)

	df: LFM3_Vk_DFlash2_State
	df_failure := lfm3_vk_dflash2_init(&df, &ex, &weights, draft_file, max_seq, DFLASH2_DEFAULT_TREE_NODES)
	if !testing.expectf(t, df_failure == "", "dflash2 init: %s", df_failure) {
		return
	}
	defer lfm3_vk_dflash2_destroy(&df)

	// (a) Exact greedy token parity over 32 tokens.
	plain_tokens: [N_GEN]i32
	if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
		return
	}
	plain_logits, p_err := lfm3_vk_forward_batch(&ex, prompt, 0, true)
	if !testing.expectf(t, p_err == .None, "plain prefill: %s", lfm3_vk_error_string(p_err)) {
		return
	}
	plain_tokens[0] = i32(argmax(plain_logits))
	for i in 1 ..< N_GEN {
		next, step_err := lfm3_vk_forward_token_argmax(&ex, u32(plain_tokens[i - 1]), len(prompt) + i - 1)
		if !testing.expectf(t, step_err == .None, "plain step %d: %s", i, lfm3_vk_error_string(step_err)) {
			return
		}
		plain_tokens[i] = i32(next)
	}

	df_tokens: [N_GEN]i32
	df_logits := make([]f32, weights.cfg.vocab_size)
	defer delete(df_logits)
	if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
		return
	}
	if !testing.expectf(t, lfm3_vk_dflash2_prefill(&ex, &df, prompt, df_logits) == .None, "dflash2 greedy prefill failed") {
		return
	}
	df_tokens[0] = i32(argmax(df_logits))
	gen := 1
	for gen < N_GEN {
		written, _, r_err := lfm3_vk_dflash2_round(&ex, &df, df_tokens[gen - 1], len(prompt) + gen - 1, df_tokens[gen:], nil)
		if !testing.expectf(t, r_err == .None && written > 0, "dflash2 greedy round at %d: %s", gen, lfm3_vk_error_string(r_err)) {
			return
		}
		gen += written
	}
	for i in 0 ..< N_GEN {
		testing.expectf(t, df_tokens[i] == plain_tokens[i], "greedy token %d mismatch: got %d, want %d", i, df_tokens[i], plain_tokens[i])
	}

	// (b) Sampled tree verification over 32 tokens with accepted > 0.
	sampler, s_err := sampler_init(
		Sampler_Params{temp = 0.1, top_k = 50, top_p = 1.0, repeat_penalty = 1.1, repeat_last_n = 64, seed = 42},
		weights.cfg.vocab_size,
	)
	if !testing.expectf(t, s_err == .None, "sampler init: %v", s_err) {
		return
	}
	defer sampler_destroy(&sampler)

	history := make([dynamic]i32, 0, len(prompt_i32) + N_GEN)
	defer delete(history)
	append(&history, ..prompt_i32)

	if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
		return
	}
	if !testing.expectf(t, lfm3_vk_dflash2_prefill(&ex, &df, prompt, df_logits) == .None, "dflash2 sampled prefill failed") {
		return
	}
	sampled_tokens: [N_GEN]i32
	sampled_tokens[0] = sample(&sampler, df_logits, history[:])
	append(&history, sampled_tokens[0])
	gen = 1
	for gen < N_GEN {
		written, _, r_err := lfm3_vk_dflash2_round(
			&ex, &df, sampled_tokens[gen - 1], len(prompt) + gen - 1, sampled_tokens[gen:], nil, &sampler, history[:],
		)
		if !testing.expectf(t, r_err == .None && written > 0, "dflash2 sampled round at %d: %s", gen, lfm3_vk_error_string(r_err)) {
			return
		}
		for j in 0 ..< written {
			append(&history, sampled_tokens[gen + j])
		}
		gen += written
	}
	testing.expectf(t, df.stats.accepted > 0, "expected sampled DFlash2 accepted > 0, got %d (%d rounds)", df.stats.accepted, df.stats.steps)
}
